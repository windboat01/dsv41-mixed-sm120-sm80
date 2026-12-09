# Why LMCache cannot be combined with the cross-stage cache relay

We tried to add an LMCache KV-cache tier to this deployment. It cannot be done on this
hardware, and this note records the mechanism so nobody re-walks the same path.

Three separate blockers showed up in order. Only the last one is fundamental; the first
two are worth recording because they cost time and are easy to hit.

| # | Symptom | Cause | Status |
|---|---|---|---|
| 1 | `ImportError: cannot import name 'get_kv_cache_spec_kind'` | LMCache 0.5.7 (shipped in the base nightly) hard-imports a symbol this vLLM no longer exports | Fixed by `lmcache==0.5.9` (guards the import) |
| 2 | `Value error, enable_extensible_kv_cache: a KV connector ... imports the KV cache through POSIX file descriptors ... which kv_cache_memory_bytes overrides` | LMCache's default VMM path needs a reserved, fd-exportable KV address range; `--kv-cache-memory` implies measured-free sizing | Worked around with `"lmcache.mp.use_vmm_api": false` (LEGACY_IPC) |
| 3 | `NotImplementedError: DeepSeek-V4.1 cross-stage cache relay requires packed FlashMLA caches and PCP=DCP=1, without microbatching, speculative decoding or KV transfer` | The model's PP relay and a KV connector both claim ownership of KV block content | **Fundamental** |

Note that blocker 3 also forbids speculative decoding, but that one has an escape hatch —
`VLLM_PP_RELAY_ALLOW_SPEC=1`. `kv_transfer_config` has none.

---

## What the relay actually does

DeepSeek-V4.1 shares compressed KV across layers (`kv_source_layer_ids = [2, 8, 14, 20]`).
A pipeline cut that falls *inside* one of those sharing groups means the downstream stage
needs KV that was produced upstream. The relay solves that by registering a **replica
attention layer** on the downstream stage, in the *same* scheduler cache group, and filling
it by copying rows across the boundary every forward step:

```python
# vllm/models/deepseek_v41/nvidia/pipeline.py
RELAY_SUFFIX = ".relay_in"   # replica name, so the specs do not clash

copy_pipeline_cache_rows(cache, tensors[key], positions, slot_mapping, ratio,
                         scatter=importing)   # export: gather; import: scatter
```

The replica never runs attention:

```python
def forward(self):
    raise RuntimeError("Pipeline cache replicas do not execute attention")
```

So a relay replica block's content is written by a raw slot-indexed scatter from the peer
stage, outside the block manager's data path.

---

## The four conflict axes

| | Relay model | KV-connector model (LMCache) |
|---|---|---|
| Who writes a block | cross-stage scatter at forward time | attention for that block's tokens |
| When a block is valid | only while its boundary's source is live | any time, indexed by token-prefix hash |
| Cross-stage identity | downstream block is meaningless without the upstream block | blocks are stored per rank, with no pairing notion |
| Memory layout | contiguous packed cache, scatterable by slot | reserved, fd-exportable address range (`enable_extensible_kv_cache`) |

Axes 1–3 are a **data-ownership** conflict: the connector treats block content as a pure
function of the block's tokens, which a relay replica block is not. Axis 4 is a **layout**
conflict: the two features want incompatible allocations of the same memory.

A correct fix is not a patch — the connector would have to store the relay *wire buffer*
alongside (or instead of) the block pages, and a prefix hit would have to restore both
stages in lockstep. That is a design change to the connector protocol.

---

## Why most deployments never see this

The relay is only needed when the cut lands inside a KV-sharing group. Enumerating all 39
cut positions for this checkpoint with the upstream helper
(`get_pipeline_boundaries`) gives:

```
relay-FREE cuts: 1, 2, 8, 14, 20
needs relay    : 3–7, 9–13, 15–19, 21–39
```

So a deployment that cuts at 20/20 (as the 8×CMP 170HX recipe does) never instantiates the
relay. Neither does a TP-only deployment, nor anything running a vLLM old enough to predate
the relay.

**Here the cut cannot be moved to a relay-free point.** With 2×96 GiB + 2×80 GiB and a
40-layer model whose per-layer weight cost is ~3,566 MiB (PRO) / ~3,764 MiB (A100):

- feasible cuts are 22/18 and 23/17 — both inside a sharing group;
- 20/20 would put 3 more layers on the A100 stage: `3 × 3,764 = 11,292 MiB` more, against
  `1,554 MiB` of headroom.

Hence: mixed architecture + this checkpoint + this memory split ⇒ relay required ⇒ no KV
connector.

---

## If you want LMCache on this model

1. Use a homogeneous cluster and cut at a relay-free point (e.g. 20/20), **or**
2. run without PP, **or**
3. extend the connector to carry boundary caches (not implemented upstream as of this
   writing; there is no open discussion of it in the vLLM tracker).

Everything else in this repository is unaffected: the relay is what makes the mixed-arch
split possible at all, and it is also what makes the model fit on four GPUs.
