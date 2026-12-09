# DeepSeek-V4.1-Flash on a mixed SM120 + SM80 pipeline

![GPUs](https://img.shields.io/badge/GPUs-2%C3%97PRO%206000%20%2B%202%C3%97A100-blue)
![KV pool](https://img.shields.io/badge/KV%20pool-3.70M%20tokens-green)
![prefill](https://img.shields.io/badge/prefill-9%2C570%20tok%2Fs-orange)
![decode](https://img.shields.io/badge/decode-113%20tok%2Fs%20%40C%3D1-yellow)
![build](https://img.shields.io/badge/no%20CUDA%20recompilation-33%20modules-lightgrey)

**A 763 B-parameter model with a 1M context and 3.53× concurrency — on four GPUs, two of
which are Ampere.** The stage that carries 23 of the 40 layers runs on RTX PRO 6000
(SM120), the stage that carries the last 17 layers plus the DSpark head runs on A100
(SM80), and they exchange packed compressed-KV records across the architecture boundary
every step.

| | |
|---|---|
| KV pool | **3,699,831 tokens** = 3.53× at 1M context |
| Cold prefill | **9,570 tok/s** peak (2,393 tok/s per GPU), flat to ~100K |
| Decode | 113 tok/s at C=1 (greedy + DSpark K=4), 583 tok/s at C=16 |
| Quality | GSM8K 96.5%, 18-prompt battery 17/18, 400K needle all depths |



Everything ships as **Python overlay files** on top of the official vLLM nightly image —
no local CUDA compilation, no custom torch build.

```
                 ┌──────────────────────┐        ┌──────────────────────┐
   request ──►   │  PP0  (SM120)        │ ─────► │  PP1  (SM80)         │  ──► tokens
                 │  2× RTX PRO 6000 96G │ relay  │  2× A100 80G         │
                 │  TP2 · layers 0–22   │  KV +  │  TP2 · layers 23–39  │
                 │  23 layers           │ hidden │  17 layers + DSpark  │
                 └──────────────────────┘        └──────────────────────┘
```

The two stages run different kernels, different KV layouts and different quantisation
paths, and exchange hidden states plus compressed-KV relay buffers every step.

---

## Why this configuration is worth looking at

**1. A 763 B-parameter model, a 1M context and 3.53× concurrency on four GPUs.**
Two 96 GiB cards and two 80 GiB cards hold the whole checkpoint plus
3,699,831 tokens of KV. Published V4.1-Flash deployments with a comparable pool use
8 GPUs, i.e. twice the silicon for the same model.

**2. The highest prefill throughput per GPU we could find in any published setup.**
Peak **9,570 tok/s** (flat to ~100K context) on four cards = **2,393 tok/s per GPU**,
against 1,269 for an 8× CMP 170HX deployment and ~342 for an 8× A100 one. The SM120
stage carries 23 of the 40 layers at ~4.2 ms per layer-step versus ~21.8 ms on the
Ampere stage, which is where the headroom comes from.

**3. Capacity was bought with layer placement, not with precision.**
Moving one layer from the 80 GiB stage to the 96 GiB stage (22/18 → 23/17) took the KV
pool from 1.71M to **3.70M tokens**. The KV record stayed at FP8 (584 B/token) and the
indexer at FP8 (132 B/token); GSM8K is 96.5% and the 18-prompt battery 17/18. No
quality lever was traded away for the capacity gain.

**4. Cross-architecture pipeline parallelism, which has no public precedent.**
The SM120 stage and the SM80 stage use different kernels, different KV layouts and
different quantisation paths, and exchange hidden states plus packed compressed-KV
records across the boundary every step (`pp_relay_convert.py`, with the `.relay_in`
replica layer that keeps both stages in the same scheduler cache group). Every other
V4.1-Flash deployment we found is homogeneous.

**5. An FP8 sparse indexer cache on SM80 — 132 B/token instead of 68 B MXFP4.**
SM80 has no native `e4m3`, so the store kernel is built from integer arithmetic in
Triton; it is bit-exact against the torch reference and 69× faster than it. Top-8 key
overlap with the unquantised reference is **95.31%**, versus 79.30% for the 4-bit path.

**6. Reproducible without a custom build.**
33 Python modules on top of the official nightly image; no CUDA recompilation, no
custom torch. `patches/` + `overlay/` applied to the pinned third-party commit
reproduces all 33 files byte for byte.

## Results (2× PRO 6000 + 2× A100, TP2×PP2, 23/17 split, 1M context)

| Metric | Value |
|---|---|
| KV cache pool | **3,699,831 tokens** = **3.53×** concurrency at 1M |
| Cold prefill, 49K (peak) | **5.12 s** → **9,570 tok/s** |
| Cold prefill, 255K | **35.1 s** → 7,250 tok/s |
| Cold prefill, 1M | **287.7 s** → 3,534 tok/s |
| Decode, C=1, greedy + DSpark K=4 | **113–114 tok/s** |
| Decode, C=16 | **571–583 tok/s** |
| 1 h mixed soak, C=4 @ 1M | 559 requests, **0 errors** |
| GSM8K (5-shot) | 96.5% |
| Long-context needle, 400K | PASS (all depths) |

**Prefill throughput per GPU is the highest among published V4.1-Flash deployments we
could find** (see `BENCHMARKS.md` §4) — the SM120 cards absorb the layer-heavy stage while
the A100s keep the MTP/DSpark head.

---

## Requirements

- **GPUs:** 2× RTX PRO 6000 (96 GiB, SM120) + 2× A100 80 GiB (SM80).
  All four must be visible in one container (`--network host`, `NVIDIA_VISIBLE_DEVICES`).
- **Host RAM:** ≥ 251 GiB. The Engram tables are 188.8 GB and live in host memory,
  mapped read-only into both ranks through `/dev/shm` (see §Engram).
- **Weights:** unmodified `DeepSeek-V4.1-Flash-1017` checkpoint (official FP8 release).
- **Base image:** `vllm/vllm-openai:nightly-87d2ad0e7e80d84105cc927efe0e1af77fd1c70c`
  (vLLM `0.34.1rc1.dev337+g87d2ad0e7`), which contains upstream PR #66497
  (native SM80 CuTe DSL backend).

---

## Build

The published recipe is layered, so that third-party work keeps its own provenance:

```bash
# 1. official vLLM nightly  (upstream PR #66497)
# 2. Zanooda's SM80 patch set, pinned to 2553c3c5beff87064e97ce0c2767f8d09db6cb3c
# 3. our deltas: patches/ (3 diffs) + overlay/ (15 modules)
docker build -f Dockerfile -t dsv41-mixed:2317-1m .
```

The result bakes 33 patched Python modules into the vLLM package. Nothing else changes:
same wheel, same CUDA kernels, same compiled extensions.

The recipe is byte-exact: applying `patches/` to the pinned third-party overlay and adding
`overlay/` reproduces all 33 files identically (verified by sha256 over the full tree).


## Run

```bash
docker run -d --name dsv41 --network host --gpus all --ipc=host --shm-size=200g \
  -v /path/to/DeepSeek-V4.1-Flash-1017:/model:ro \
  -v /dev/shm:/dev/shm \
  -e VLLM_DSV41_ENGRAM='{"cpu_offload":true,"use_thp":false}' \
  dsv41-mixed:2317-1m \
  vllm serve /model \
    --served-model-name dsv41 \
    --tensor-parallel-size 2 --pipeline-parallel-size 2 \
    --pipeline-parallel-size-per-node 2 \
    --enable-expert-parallel \
    --max-model-len 1048576 \
    --kv-cache-memory-bytes 7247757312 \
    --block-size 64 \
    ...
```

See `launch/run.sh` for the exact, tested argument set (it also selects which two cards
form the SM120 stage and sets the per-stage kernel config and the DSpark/KV env).

---

## What is in the overlay

### Ours

| File | Purpose |
|---|---|
| `models/deepseek_v41/nvidia/pp_relay_convert.py` | Converts compressed-KV relay buffers between the SM120 and SM80 layouts (fp8 re-quantisation, scale rebasing) |
| `models/deepseek_v41/nvidia/specialized_decode/ampere/fp8_kernels.py` | Fused Triton kernel for the SM80 indexer key store: RMSNorm → RoPE(dims 64..127) → UE8M0 scale → E4M3, built from integer arithmetic because SM80 has no native `e4m3` |
| `models/deepseek_v41/nvidia/specialized_decode/ampere/indexer.py` | FP8 indexer cache on SM80 (132 B/token instead of 68 B MXFP4 path), bit-exact against the torch reference |
| `models/deepseek_v41/nvidia/specialized_decode/ampere/{mqa_logits,quantize,sparse_mla,attention}.py` | Paged FP8 logits, quantisation and sparse-MLA paths for the SM80 stage |
| `models/deepseek_v41/common/ops/fused_compress_quant_cache.py` | Compression + quantisation fused into the cache write |
| `v1/attention/backends/mla/indexer.py`, `v1/core/kv_cache_planning.py`, `platforms/*` | Backend registration, KV planning and platform probing fixes for the mixed pair |
| `models/deepseek_v41/nvidia/model.py`, `nvidia/pipeline.py`, `common/engram.py` | Relay wiring, mixed-arch pipeline schedule, Engram shared-memory mapping |

### Third-party (unchanged, vendored)

The remaining 18 files come from **[Zanooda/deepseek-v4.1-flash-cmp170hx](https://github.com/Zanooda/deepseek-v4.1-flash-cmp170hx)**
(SM80 patch set for 8× CMP 170HX, 7 patches) and from upstream vLLM PR #66497.
They are redistributed here **unmodified**; please refer to their repository for
licence terms.

---

## Engram on a 251 GiB host

The checkpoint keeps its two Engram tables (188.8 GB) in host memory. Two PP ranks
would normally each map their own copy — on this host that does not fit. The overlay
maps **one** copy under `/dev/shm` and both ranks open it read-only, which is why
`--shm-size=200g` is required and why `/dev/shm` is bind-mounted.

---

## Known limitations

- **No KV connector (LMCache) can be used with this split.** The 23/17 cut falls inside a
  DeepSeek-V4.1 KV-sharing group, so the model's cross-stage cache relay is required, and
  the relay refuses to coexist with `kv_transfer_config` (two owners of the same block
  content, and mutually exclusive KV allocations). Relay-free cuts are only 1, 2, 8, 14, 20,
  and 20/20 needs 11.3 GiB more on the A100 stage than it has. Full mechanism and the
  reproduction path: [`docs/lmcache-and-pp-relay.md`](docs/lmcache-and-pp-relay.md).
- **Decode is PP-latency bound.** Two pipeline stages execute sequentially, so a step
  costs the sum of both stages (~8.8 ms). Setups with 8 GPUs in a single EP group
  reach ~166 tok/s at the same context; we reach 113. This is a topology cost, not a
  kernel cost.
- **Block size 64 is mandatory at 1M.** With `block_size=128` (what the SM80 Triton
  sparse-MLA backend prefers) a single 1M request needs 80.86 GiB of KV and the engine
  refuses to start.
- **`gpu_memory_utilization` is inert** when `kv_cache_memory_bytes` is set — the engine
  logs that it skips profiling, so memory tuning must go through the KV byte budget.
- The SM80 stage has no split-KV sparse-decode kernel; the Triton `TRITON_MLA_SPARSE`
  backend that provides one was removed upstream after 0.33.
