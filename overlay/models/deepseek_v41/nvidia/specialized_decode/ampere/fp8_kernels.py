"""FP8 indexer key store in one Triton kernel (SM80: no native e4m3, so the
code is built with integer arithmetic, matching `codecs.to_e4m3`).

One program per token: RMSNorm -> RoPE of dims 64..127 at the group's first
position -> per-token UE8M0 scale -> E4M3 bytes into the paged cache
(segregated layout: `block_size * 128` value bytes, then `block_size * 4` FP32
scale bytes).

The Torch implementation in `indexer.py` stays as the reference: this kernel
is validated against it bit for bit.
"""

import torch
from vllm.triton_utils import tl, triton

FP8_MAX = 448.0
FP8_MIN_AMAX = 448.0 * 2.0**-126
DIM = 128
ROPE_FIRST = 64


@triton.jit
def _e4m3_byte(v, inv_scale):
    """|v| * inv_scale as an E4M3 byte (sign from `v`), rounding as to_e4m3."""
    a = tl.abs(v) * inv_scale
    bits = a.to(tl.int32, bitcast=True)
    # Normals round the exponent-and-mantissa field to three mantissa bits;
    # below 2^-6 the code is a multiple of 2^-9, rounded by the magic number.
    normal = ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20) - ((127 - 7) << 3)
    magic = (a * 512.0 + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000
    code = tl.where(a >= 0.015625, normal, magic)
    code = tl.minimum(code, 0x7E)  # 448
    sign = (v.to(tl.int32, bitcast=True) >> 24) & 0x80
    return (code | sign).to(tl.uint8)


@triton.jit
def _ceil_log2(x):
    """`ceil(log2(x))` for positive x, by the FP32 exponent rule."""
    bits = x.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) - 127
    return exp + tl.where((bits & 0x7FFFFF) != 0, 1, 0)


@triton.jit
def indexer_k_store_fp8_kernel(
    k_ptr, pos_ptr, slot_ptr, w_ptr, tab_ptr, cache_ptr,
    row_stride, cs_stride, block_size, block_stride, compress_ratio, eps,
):
    t = tl.program_id(0)
    pos = tl.load(pos_ptr + t)
    slot = tl.load(slot_ptr + t)
    if slot >= 0 and (pos + 1) % compress_ratio == 0:
        i64 = tl.arange(0, 64)
        i32 = tl.arange(0, 32)
        kbase = k_ptr + t * row_stride
        nope = tl.load(kbase + i64).to(tl.float32)
        even = tl.load(kbase + 64 + 2 * i32).to(tl.float32)
        odd = tl.load(kbase + 64 + 2 * i32 + 1).to(tl.float32)

        squares = tl.sum(nope * nope) + tl.sum(even * even) + tl.sum(odd * odd)
        inv_rms = tl.rsqrt(squares / 128.0 + eps)

        w64 = tl.load(w_ptr + i64).to(tl.float32)
        w_even = tl.load(w_ptr + 64 + 2 * i32).to(tl.float32)
        w_odd = tl.load(w_ptr + 64 + 2 * i32 + 1).to(tl.float32)
        nope = (nope * inv_rms * w64).to(tl.bfloat16).to(tl.float32)
        even = (even * inv_rms * w_even).to(tl.bfloat16).to(tl.float32)
        odd = (odd * inv_rms * w_odd).to(tl.bfloat16).to(tl.float32)

        first = (pos // compress_ratio) * compress_ratio
        cos = tl.load(tab_ptr + first * cs_stride + i32)
        sin = tl.load(tab_ptr + first * cs_stride + 32 + i32)
        r_even = (even * cos - odd * sin).to(tl.bfloat16).to(tl.float32)
        r_odd = (odd * cos + even * sin).to(tl.bfloat16).to(tl.float32)

        amax = tl.maximum(
            tl.max(tl.abs(nope)),
            tl.maximum(tl.max(tl.abs(r_even)), tl.max(tl.abs(r_odd))),
        )
        amax = tl.maximum(amax, 5.266214691683848e-36)
        exponent = _ceil_log2(amax * (1.0 / 448.0))
        inv_scale = tl.exp2(-exponent.to(tl.float32))
        scale = tl.exp2(exponent.to(tl.float32))

        block = slot // block_size
        row = slot % block_size
        addr = cache_ptr + block * block_stride + row * 128
        tl.store(addr + i64, _e4m3_byte(nope, inv_scale))
        tl.store(addr + 64 + 2 * i32, _e4m3_byte(r_even, inv_scale))
        tl.store(addr + 64 + 2 * i32 + 1, _e4m3_byte(r_odd, inv_scale))

        sbits = scale.to(tl.int32, bitcast=True)
        saddr = (
            cache_ptr
            + block * block_stride
            + block_size * 128
            + row * 4
        )
        j = tl.arange(0, 4)
        tl.store(saddr + j, ((sbits >> (8 * j)) & 0xFF).to(tl.uint8))


def indexer_k_store_fp8(
    k_pre: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    cos_sin: torch.Tensor,
    compress_ratio: int,
    cache: torch.Tensor,
) -> None:
    """Write this step's index keys as FP8 records into `cache`."""
    tokens = k_pre.shape[0]
    if tokens == 0:
        return
    indexer_k_store_fp8_kernel[(tokens,)](
        k_pre,
        positions,
        slot_mapping,
        norm_weight,
        cos_sin,
        cache,
        k_pre.stride(0),
        cos_sin.stride(0),
        cache.shape[1],
        cache.stride(0),
        compress_ratio,
        eps,
    )


@triton.jit
def indexer_q_rope_quant_fp8_kernel(
    q_ptr, pos_ptr, tab_ptr, w_ptr, out_ptr, wout_ptr,
    row_stride, tab_stride, weights_scale, heads,
):
    """One program per (token, head): RoPE on dims 64..127 (GPT-J pairs), one
    UE8M0 scale per head, E4M3 bytes, and the head weight times that scale."""
    item = tl.program_id(0)
    token = item // heads
    head = item % heads

    i64 = tl.arange(0, 64)
    i32 = tl.arange(0, 32)
    qb = q_ptr + token * row_stride + head * 128

    nope = tl.load(qb + i64).to(tl.float32)
    even = tl.load(qb + 64 + 2 * i32).to(tl.float32)
    odd = tl.load(qb + 64 + 2 * i32 + 1).to(tl.float32)

    pos = tl.load(pos_ptr + token)
    cos = tl.load(tab_ptr + pos * tab_stride + i32)
    sin = tl.load(tab_ptr + pos * tab_stride + 32 + i32)
    r_even = (even * cos - odd * sin).to(tl.bfloat16).to(tl.float32)
    r_odd = (odd * cos + even * sin).to(tl.bfloat16).to(tl.float32)

    amax = tl.maximum(
        tl.max(tl.abs(nope)),
        tl.maximum(tl.max(tl.abs(r_even)), tl.max(tl.abs(r_odd))),
    )
    amax = tl.maximum(amax, 5.266214691683848e-36)
    exponent = _ceil_log2(amax * (1.0 / 448.0))
    inv_scale = tl.exp2(-exponent.to(tl.float32))
    scale = tl.exp2(exponent.to(tl.float32))

    out = out_ptr + item * 128
    tl.store(out + i64, _e4m3_byte(nope, inv_scale))
    tl.store(out + 64 + 2 * i32, _e4m3_byte(r_even, inv_scale))
    tl.store(out + 64 + 2 * i32 + 1, _e4m3_byte(r_odd, inv_scale))

    weight = tl.load(w_ptr + item).to(tl.float32)
    tl.store(wout_ptr + item, weight * weights_scale * scale)


def indexer_q_rope_quant_fp8(
    q: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    weights: torch.Tensor,
    weights_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 indexer queries `[T, H, 128]` and their scaled head weights."""
    tokens, heads, _ = q.shape
    out = torch.empty((tokens, heads, 128), dtype=torch.uint8, device=q.device)
    wout = torch.empty((tokens, heads), dtype=torch.float32, device=q.device)
    if tokens and heads:
        indexer_q_rope_quant_fp8_kernel[(tokens * heads,)](
            q,
            positions,
            cos_sin,
            weights,
            out,
            wout,
            q.stride(0),
            cos_sin.stride(0),
            weights_scale,
            heads,
        )
    return out.view(torch.float8_e4m3fn), wout
