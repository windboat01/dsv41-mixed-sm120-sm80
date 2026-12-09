#!/usr/bin/env bash
# DeepSeek-V4.1-Flash — 2x RTX PRO 6000 (SM120) + 2x A100 (SM80), TP2 x PP2
#
# Order of CUDA_VISIBLE_DEVICES matters: PP0 (the layer-heavy stage) must land on the
# two SM120 cards, PP1 on the two A100s.  Within each pair the two cards form one TP group.
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-/models/DeepSeek-V4.1-Flash-1017}
IMG=${IMG:-dsv41-mixed:2317-1m}
NAME=${NAME:-dsv41}
PORT=${PORT:-8000}
# comma-separated: <PRO#0>,<PRO#1>,<A100#0>,<A100#1>  (UUIDs or indices)
GPUS=${GPUS:-0,1,2,3}

# --- layer split -------------------------------------------------------------
# 23/17 is the balance point: one layer is ~3,650 MiB, and after moving one layer from
# the 80 GiB stage to the 96 GiB stage both sides have room for the KV budget below.
# 22/18 leaves the A100 stage with 2 GiB of headroom and halves the pool.
# 24/16 exhausts the PRO stage.
PARTITION=${PARTITION:-23,17}

# --- KV budget ---------------------------------------------------------------
# 6.75 GiB per rank -> 3,699,831 tokens (3.53x concurrency at 1M).
#   262K context: use 8053063680 (7.5 GiB) -> 3,419,988 tokens (13.05x).
# Per-token cost is 4*584 B (compressed FP8) + 4*132 B (FP8 indexer) = 2,355 B.
KVMEM=${KVMEM:-7247757312}
MAXLEN=${MAXLEN:-1048576}
LOGITSMEM=${LOGITSMEM:-128}   # 256/512 OOM at 1M; 64 works but is 6% slower

SHM_TAG=${SHM_TAG:-$(python3 - <<'PY'
import hashlib
print(hashlib.sha256(b"dsv41-engram").hexdigest()[:16] + "-0000000000000000")
PY
)}

exec docker run -d --name "$NAME" \
  --gpus all --network host --ipc=host --shm-size=200g \
  -v "$MODEL_DIR":/model:ro \
  -v /dev/shm:/dev/shm \
  -e CUDA_VISIBLE_DEVICES="$GPUS" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -e TORCH_NCCL_HIGH_PRIORITY=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
  -e HF_HUB_OFFLINE=1 \
  -e VLLM_PP_LAYER_PARTITION="$PARTITION" \
  -e VLLM_DSV41_SM80_KV=fp8_ds_mla \
  -e VLLM_PP_RELAY_WIRE_KV=584 \
  -e VLLM_PP_RELAY_WIRE_INDEX=132 \
  -e VLLM_PP_RELAY_ALLOW_SPEC=1 \
  -e VLLM_DSV41_MIXED_PREFILL_TOKENS=2048 \
  -e VLLM_DSV41_SPREAD_DECODE=32 \
  -e VLLM_DSV41_SPREAD_ADAPTIVE=1 \
  -e VLLM_DSV41_ENGRAM_STREAM_LOAD=1 \
  -e CANOZIIA_ENGRAM_SHM_DIR=/dev/shm \
  -e CANOZIIA_ENGRAM_SHM_TAG="$SHM_TAG" \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="$LOGITSMEM" \
  -e VLLM_DSV41_PCIE_P2P=0 \
  "$IMG" \
    /model \
    --served-model-name dsv41 \
    --host 0.0.0.0 --port "$PORT" \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --pipeline-parallel-size 2 \
    --kv-cache-dtype auto \
    --block-size 64 \
    --max-model-len "$MAXLEN" \
    --max-num-batched-tokens 2048 \
    --max-num-seqs 32 \
    --gpu-memory-utilization 0.97 \
    --kv-cache-memory "$KVMEM" \
    --engram-config '{"cpu_offload":true,"use_thp":false}' \
    --attention-config '{"indexer_kv_dtype":"fp8","sparse_mla_prefill_workspace_factor":2}' \
    --kernel-config '{"enable_jit_warmup": false}' \
    --speculative-config '{"method":"dspark","num_speculative_tokens":4}' \
    --enable-auto-tool-choice \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --no-enable-flashinfer-autotune
