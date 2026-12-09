# Benchmarks — DeepSeek-V4.1-Flash on 2× RTX PRO 6000 + 2× A100

All numbers below were measured on the same machine, same image, same weights, with
**cold, unique prefixes** (no prefix-cache hits) unless stated otherwise.

## 0. Test bed

| | |
|---|---|
| Node | Supermicro GPU server, 8× GPU, 251 GiB RAM, `pcie_aspm=off` |
| Serving GPUs | 2× RTX PRO 6000 96 GiB (SM120) + 2× A100 80 GiB (SM80) |
| Parallelism | TP2 × PP2, EP on, DSpark K=4 |
| Split | PP0 = layers 0–22 (PRO), PP1 = layers 23–39 + MTP (A100) |
| Context | `--max-model-len 1048576`, `--block-size 64` |
| KV budget | `--kv-cache-memory-bytes 7247757312` (6.75 GiB per rank) |
| TTFT | measured server-side, stream=True, from request write to first `delta` |

Sampling: **temperature = 0** (greedy) for every decode benchmark below, so acceptance
rates are directly comparable with other DSpark reports.

---

## 1. Capacity

```
GPU KV cache size: 3,699,831 tokens
Maximum concurrency for 1,048,576 tokens per request: 3.53x
```

Per-token KV cost is `4 × 584 B` (compressed FP8, 4 layers sharing one cache) plus
`4 × 132 B` (FP8 indexer) = **2,355 B/token**.
The checkpoint stores only 4 compressed-KV layers (`kv_source_layer_ids = [2,8,14,20]`)
for all 40 model layers, so capacity scales with 4 records, not 40.

Partition study (262K config, per-layer weight ≈ 3,650 MiB):

| Split | Pool (tokens) | PRO free | A100 free | Verdict |
|---|---:|---:|---:|---|
| 22/18 | 1,709,969 | 9,934 MiB | 2,006 MiB | baseline |
| **23/17** | **3,699,831** (1M cfg) | **622 MiB** | **1,554 MiB** | chosen |
| 24/16 | 2,229,000 | 1,302 MiB | 8,034 MiB | PRO exhausted |

Moving one layer is the whole win: after that, the memory freed on the A100 is enough
to more than double the KV budget, and a second layer pushes the PRO card to the wall.

---

## 2. Prefill (cold, unique prefix)

Throughput curve — every request used a freshly generated prompt, so nothing hits the
prefix cache (non-streaming, `max_tokens=1`, elapsed ≈ prefill + one decode step):

| Prompt tokens | Time | Throughput |
|---:|---:|---:|
| 24,336 | 2.65 s | 9,189 tok/s |
| **48,989** | 5.12 s | **9,570 tok/s** (peak) |
| 97,546 | 10.61 s | 9,196 tok/s |
| 195,858 | 23.92 s | 8,188 tok/s |
| 391,660 | 62.48 s | 6,269 tok/s |
| 774,261 | 181.37 s | 4,269 tok/s |
| 1,016,635 | 287.7 s | 3,534 tok/s |

The curve is flat to ~100K and then falls off as the compressed-KV gather starts to
dominate — 9.6K tok/s at 49K vs 3.5K at 1M.

Prefill attribution (CUDA-event instrumentation, PP1 = A100 stage):


| Stage | attention+indexer | per layer-step |
|---|---:|---:|
| PP1 (A100, 17 layers) | 209.3 s (72%) | 21.8 ms |
| PP0 (PRO, 23 layers) | 53.9 s | 4.17 ms |

**The A100 stage is 5.2× slower per layer** than the PRO stage. Its kernel time is
dominated by gathering the compressed KV for every prefill chunk — the same conclusion
the 8×A100 community branch reports, i.e. it is a design property of the sparse-attention
prefill path, not an SM80 tuning miss.

---

## 3. Decode

| Concurrency | Throughput | Notes |
|---|---:|---|
| C=1 | 113–114 tok/s | greedy, DSpark K=4, 2.64 accepted tokens/step |
| C=8 | ~370 tok/s | mixed 6K–122K prompts |
| C=16 | 571–583 tok/s | |

Acceptance under greedy is 2.64 tokens/step at K=4; the 8×A100 reference reports 3.2 at
K=5 with a 48% per-token acceptance.

---

## 4. Where this sits among published V4.1-Flash setups

| Setup | GPUs | KV/token | Pool | Prefill | Decode C=1 |
|---|---|---:|---:|---|---|
| **This work** (TP2×PP2 mixed) | 2× PRO 6000 + 2× A100 | 2,355 B FP8 | **3.70M** | **7,250 tok/s @255K** | 113 tok/s |
| vLLM issue #57144 (TP8+EP) | 8× A100 | FP8 | 8.73M | 36.6 s @100K (≈3,000 tok/s) | 166 tok/s (K=5) |
| Zanooda dsv41-sm80 (TP4×PP2) | 8× CMP 170HX | 288 B NVFP4 + 68 B | 25.6M | 10,154 tok/s @147K | 253 tok/s (K=5) |
| vLLM v0.13.1 backport (TP2×PP3) | 6× A100 | FP8, block 128 | 8.73M | not published | ~80 tok/s (live traffic) |

**Per-GPU prefill throughput:**

| Setup | tok/s per GPU |
|---|---:|
| **This work** (peak, 49K) | **2,393** |
| Zanooda (8×170HX, 147K) | 1,269 |
| 8×A100 (#57144, 100K) | ~342 |

The mixed pipeline wins on prefill because the SM120 cards do 23 of the 40 layers at a
per-layer cost 5× lower than Ampere, while the A100s only carry the tail plus the DSpark
head.

**Per-GPU capacity** favours the 8-card setups simply because each card holds ~36 GiB of
weights instead of ~90 GiB.

---

## 5. Stability

| Test | Result |
|---|---|
| 1 h mixed soak, C=8, 6K–122K | 365 req, 0 err, TTFT p50 33.7 / p95 57.2 s |
| 1 h at 1M, C=4 | 559 req, 0 err, TTFT p50 14.1 / p95 29.6 s, max 42.6 s |
| 2 h soak (262K config) | 11,508 req, 0 err |
| Long-context needle 400K, depths 0.1–0.9 | all PASS |

GPU memory is flat across a run (A100 stage 81,058 MiB, PRO stage 97,285 MiB peak) once
the CUDA graphs for the observed batch shapes are captured. A first request with a new
batch shape allocates its graph pool permanently (+874 MiB was observed going from C=1
to C=8), so the headroom budget must account for the maximum intended concurrency.

---

## 6. Quality

| Check | Result |
|---|---|
| GSM8K, 5-shot | 96.5% |
| 18-prompt battery (needle / math / MCQ / tool) | 17/18 |
| Indexer top-8 overlap vs unquantised reference (random data) | 95.31% |

The single battery failure is a prompt that degenerates into a 3,000-token loop in both
the FP8 and the MXFP4 arm, i.e. a property of the prompt, not of the quantisation.

---

## 7. Caveats

1. **KV precision differs across the tables above.** This work and the A100 setups use
   FP8 compressed KV; the CMP 170HX setup uses NVFP4 (288 B), which halves KV bandwidth
   and is a large part of its decode advantage. Lower KV precision was deliberately not
   taken here — capacity was bought with layer placement instead.
2. **Decode is PP-latency bound** (two sequential stages, ~8.8 ms/step). EP setups spread
   one step over 8 cards and win on latency.
3. **Different prompt mixes** — the 1M numbers use a synthetic unique prefix; the
   community numbers use agentic chat with 99% prefix-cache hits, which cannot be
   compared to cold prefill.
