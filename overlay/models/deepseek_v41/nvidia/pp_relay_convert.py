# SPDX-License-Identifier: Apache-2.0
"""PP relay record converters for a mixed SM120 + SM80 pipeline.

Both stages of a DeepSeek-V4.1 pipeline write *different* packed KV records:

    SM120 (this stage)   V4 record   584 B = 448 fp8 e4m3 NoPE + 64 bf16 RoPE
                                            + 7 UE8M0 scales (64 dims each) + pad
    SM80  (peer stage)   NVFP4       288 B = 512 e2m1 (2 per byte, even element
                                            in the low nibble) + 32 e4m3 scales

    SM120 indexer K      132 B = 128 fp8 e4m3 + 4 UE8M0 (32 dims each)
    SM80  indexer K       68 B = 128 e2m1 packed + 4 UE8M0 (32 dims each)

`PipelineRelay` copies raw rows across the PP boundary, so a mixed pair needs the
row converted on the way out.  These helpers do that on the GPU with plain torch
ops; the volume is one row per `compress_ratio` tokens, i.e. a handful per decode
step.

The V4 record is stored *segregated inside a page* (all rows' 576 value bytes,
then all rows' 8 scale bytes), so callers pass values and scales separately -- see
``_PIPELINE_CACHE_VALUE_BYTES`` in ``fused_compress_quant_cache``.
"""

from __future__ import annotations

import torch

V4_VALUE_BYTES = 576          # 448 fp8 + 64 bf16
V4_SCALE_BYTES = 8            # 7 UE8M0 + 1 pad
V4_DIM = 512
V4_NOPE_DIM = 448
V4_BLOCK = 64
V4_NUM_SCALES = 7

NVFP4_BYTES = 288
NVFP4_VALUE_BYTES = 256
NVFP4_BLOCK = 16
NVFP4_NUM_SCALES = 32
NVFP4_SCALE_MIN = 2.0**-9
NVFP4_SCALE_MAX = 448.0

INDEX_FP8_BYTES = 132
INDEX_FP8_VALUE_BYTES = 128
INDEX_NUM_SCALES = 4
INDEX_BLOCK = 32
INDEX_FP4_BYTES = 68
INDEX_FP4_VALUE_BYTES = 64

# e2m1 magnitudes: code 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6
_E2M1_BOUNDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]


def _quantize_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Nearest e2m1 code (0..7 magnitude, 8 is the sign bit).

    Written as a sum of comparisons: `torch.bucketize` needs a host tensor for
    its boundaries, and that H2D copy is illegal inside CUDA graph capture
    (the relay runs there).
    """
    a = x.abs()
    mag = torch.zeros_like(a, dtype=torch.int16)
    for bound in _E2M1_BOUNDS:
        mag = mag + (a >= bound).to(torch.int16)
    sign = (x < 0).to(torch.int16) << 3
    return mag | sign


def _pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """(..., 2k) codes -> (..., k) bytes, even element in the low nibble."""
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    return (lo | (hi << 4)).to(torch.uint8)


def convert_v4_to_nvfp4(
    values: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Convert V4 (584 B, segregated) rows to NVFP4 288 B rows.

    Args:
        values: uint8 ``(N, 576)`` -- 448 fp8 e4m3 then 64 bf16 (RoPE applied).
        scales: uint8 ``(N, 8)`` -- 7 UE8M0 exponents, last byte unused.

    Returns:
        uint8 ``(N, 288)`` NVFP4 records.
    """
    n = values.shape[0]
    dev = values.device
    fp8 = values[:, :V4_NOPE_DIM].contiguous().view(torch.float8_e4m3fn)
    x_nope = fp8.to(torch.float32)
    exp = scales[:, :V4_NUM_SCALES].to(torch.int32)
    # UE8M0: value * 2^(code - 127)
    mult = torch.pow(2.0, (exp - 127).to(torch.float32)).repeat_interleave(V4_BLOCK, dim=1)
    x_nope = x_nope * mult
    rope = (
        values[:, V4_NOPE_DIM:V4_VALUE_BYTES]
        .contiguous()
        .view(torch.bfloat16)
        .to(torch.float32)
    )
    x = torch.cat((x_nope, rope), dim=1)  # (N, 512)

    tiles = x.view(n, NVFP4_NUM_SCALES, NVFP4_BLOCK)
    amax = tiles.abs().amax(dim=-1)  # (N, 32)
    scale = (amax / 6.0).clamp(NVFP4_SCALE_MIN, NVFP4_SCALE_MAX)
    scale_code = scale.to(torch.float8_e4m3fn)
    scale_f = scale_code.to(torch.float32)
    q = _quantize_e2m1(tiles / scale_f.unsqueeze(-1))
    packed = _pack_nibbles(q.reshape(n, V4_DIM)).view(n, NVFP4_VALUE_BYTES)
    out = torch.empty((n, NVFP4_BYTES), dtype=torch.uint8, device=dev)
    out[:, :NVFP4_VALUE_BYTES] = packed
    out[:, NVFP4_VALUE_BYTES:] = scale_code.view(torch.uint8)
    return out


def convert_index_fp8_to_mxfp4(
    values: torch.Tensor, mx_scale: bool = False
) -> torch.Tensor:
    """Convert SM120 indexer K rows (132 B) to SM80 MXFP4 rows (68 B).

    The 4 scale bytes of the FP8 record are **one fp32 scale per token** unless
    the MQA logits kernels require MX-scaled inputs (SM100 only), in which case
    they are four packed UE8M0 bytes of the same power-of-two scale.

    Args:
        values: uint8 ``(N, 132)`` -- 128 fp8 e4m3 then 4 scale bytes.
        mx_scale: read the scale bytes as 4 UE8M0 exponents instead of fp32.

    Returns:
        uint8 ``(N, 68)`` MXFP4 records.
    """
    n = values.shape[0]
    dev = values.device
    dim = INDEX_FP8_VALUE_BYTES
    x = values[:, :dim].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    if mx_scale:
        exp_in = values[:, dim:].to(torch.int32)
        mult = torch.pow(2.0, (exp_in - 127).to(torch.float32)).repeat_interleave(
            INDEX_BLOCK, dim=1
        )
        x = x * mult
    else:
        scale = values[:, dim:].contiguous().view(torch.float32).reshape(n, 1)
        x = x * scale

    tiles = x.view(n, INDEX_NUM_SCALES, INDEX_BLOCK)
    amax = tiles.abs().amax(dim=-1).clamp_min(6.0 * 2.0**-126)
    # ceil(log2(amax / 6)), clamped to the UE8M0 range
    exp = torch.ceil(torch.log2(amax / 6.0)).to(torch.int32).clamp(-127, 127)
    scale = torch.pow(2.0, exp.to(torch.float32))
    q = _quantize_e2m1(tiles / scale.unsqueeze(-1))
    packed = _pack_nibbles(q.reshape(n, dim)).view(n, INDEX_FP4_VALUE_BYTES)
    out = torch.empty((n, INDEX_FP4_BYTES), dtype=torch.uint8, device=dev)
    out[:, :INDEX_FP4_VALUE_BYTES] = packed
    out[:, INDEX_FP4_VALUE_BYTES:] = (exp + 127).to(torch.uint8)
    return out


# ---------------------------------------------------------------- reverse (SM80 -> SM120)

def convert_nvfp4_to_v4(records: torch.Tensor) -> torch.Tensor:
    """Convert NVFP4 288 B rows (SM80 writer) back to V4 584 B rows (SM120 reader).

    Lossy by construction: the forward pass already folded all 512 dims (including
    the 64 RoPE dims) into 4-bit, so only 4-bit precision can be reconstructed.
    The 448 NoPE dims are re-quantised to fp8 e4m3 with one power-of-two scale per
    64 dims; the trailing 64 dims are written as bf16.

    Args:
        records: uint8 ``(N, 288)`` NVFP4 rows.

    Returns:
        uint8 ``(N, 584)`` -- 576 value bytes (448 fp8 then 64 bf16) + 8 scale bytes.
    """
    n = records.shape[0]
    dev = records.device
    x = decode_nvfp4(records).view(n, V4_DIM)

    nope = x[:, :V4_NOPE_DIM]
    tiles = nope.view(n, V4_NUM_SCALES, V4_BLOCK)
    amax = tiles.abs().amax(dim=-1).clamp_min(2.0**-126)
    # power-of-two scale so that |x / scale| <= 448 (fp8 e4m3 max)
    exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32).clamp(-127, 127)
    scale = torch.pow(2.0, exp.to(torch.float32))
    q = (tiles / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)

    out = torch.empty((n, V4_VALUE_BYTES + V4_SCALE_BYTES), dtype=torch.uint8, device=dev)
    out[:, :V4_NOPE_DIM] = q.reshape(n, V4_NOPE_DIM).view(torch.uint8)
    rope = x[:, V4_NOPE_DIM:].to(torch.bfloat16).contiguous()
    out[:, V4_NOPE_DIM:V4_VALUE_BYTES] = rope.view(torch.uint8)
    out[:, V4_VALUE_BYTES:] = 0
    out[:, V4_VALUE_BYTES:V4_VALUE_BYTES + V4_NUM_SCALES] = (exp + 127).to(torch.uint8)
    return out


def convert_index_mxfp4_to_fp8(
    records: torch.Tensor, mx_scale: bool = False
) -> torch.Tensor:
    """Convert SM80 MXFP4 indexer K rows (68 B) back to SM120 FP8 rows (132 B).

    Args:
        records: uint8 ``(N, 68)`` -- 64 packed e2m1 bytes then 4 UE8M0 exponents.
        mx_scale: write the 4 scale bytes as packed UE8M0 instead of one fp32.

    Returns:
        uint8 ``(N, 132)`` -- 128 fp8 e4m3 bytes then 4 scale bytes.
    """
    n = records.shape[0]
    dev = records.device
    dim = INDEX_FP8_VALUE_BYTES
    packed = records[:, :INDEX_FP4_VALUE_BYTES]
    lo = (packed & 0x0F).to(torch.int16)
    hi = (packed >> 4).to(torch.int16)
    codes = torch.empty((n, dim), dtype=torch.int16, device=dev)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    mag_table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=dev,
    )
    vals = mag_table[(codes & 0x7).long()] * torch.where(codes & 0x8 != 0, -1.0, 1.0)
    exp_in = records[:, INDEX_FP4_VALUE_BYTES:].to(torch.int32)
    mult = torch.pow(2.0, (exp_in - 127).to(torch.float32)).repeat_interleave(
        INDEX_BLOCK, dim=1
    )
    x = vals * mult

    out = torch.empty((n, INDEX_FP8_BYTES), dtype=torch.uint8, device=dev)
    if mx_scale:
        tiles = x.view(n, INDEX_NUM_SCALES, INDEX_BLOCK)
        amax = tiles.abs().amax(dim=-1).clamp_min(6.0 * 2.0**-126)
        exp = torch.ceil(torch.log2(amax / 6.0)).to(torch.int32).clamp(-127, 127)
        scale = torch.pow(2.0, exp.to(torch.float32))
        q = (tiles / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        out[:, :dim] = q.reshape(n, dim).view(torch.uint8)
        out[:, dim:] = (exp + 127).to(torch.uint8)
    else:
        amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(2.0**-126)
        scale = amax / 448.0
        q = (x / scale).to(torch.float8_e4m3fn)
        out[:, :dim] = q.view(torch.uint8)
        out[:, dim:] = scale.contiguous().view(torch.uint8)
    return out


# ---------------------------------------------------------------- decode (tests)

def decode_nvfp4(records: torch.Tensor) -> torch.Tensor:
    """Decode NVFP4 rows back to fp32 (test helper)."""
    n = records.shape[0]
    packed = records[:, :NVFP4_VALUE_BYTES]
    lo = (packed & 0x0F).to(torch.int16)
    hi = (packed >> 4).to(torch.int16)
    codes = torch.empty((n, V4_DIM), dtype=torch.int16, device=records.device)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    mag_table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=records.device,
    )
    vals = mag_table[(codes & 0x7).long()] * torch.where(codes & 0x8 != 0, -1.0, 1.0)
    scale = (
        records[:, NVFP4_VALUE_BYTES:]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    return vals.view(n, NVFP4_NUM_SCALES, NVFP4_BLOCK) * scale.unsqueeze(-1)


def decode_v4(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode V4 rows back to fp32 (test helper)."""
    n = values.shape[0]
    x_nope = (
        values[:, :V4_NOPE_DIM].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    )
    exp = scales[:, :V4_NUM_SCALES].to(torch.int32)
    mult = torch.pow(2.0, (exp - 127).to(torch.float32)).repeat_interleave(V4_BLOCK, dim=1)
    rope = (
        values[:, V4_NOPE_DIM:V4_VALUE_BYTES]
        .contiguous()
        .view(torch.bfloat16)
        .to(torch.float32)
    )
    return torch.cat((x_nope * mult, rope), dim=1)
