# Reproducible build of the mixed SM120 + SM80 DeepSeek-V4.1-Flash image.
#
# Layers:
#   1. official vLLM nightly (contains upstream PR #66497, the native SM80 CuTe DSL backend)
#   2. Zanooda's dsv41-sm80 patch set, pinned to a commit — 18 SM80 overlay modules
#   3. our deltas: 3 patches + 15 overlay modules for the SM120<->SM80 pipeline
#
# Usage:
#   docker build -f Dockerfile.public -t dsv41-mixed:2317-1m .
#   # or against a locally mirrored base:
#   docker build -f Dockerfile.public --build-arg BASE=dsv41-nightly:87d2ad0e -t dsv41-mixed:2317-1m .

ARG BASE=vllm/vllm-openai:nightly-87d2ad0e7e80d84105cc927efe0e1af77fd1c70c
FROM ${BASE}

ARG ZANOODA_COMMIT=2553c3c5beff87064e97ce0c2767f8d09db6cb3c
ARG SITE=/usr/local/lib/python3.14/dist-packages

LABEL org.opencontainers.image.title="dsv41-mixed-sm120-sm80" \
      org.opencontainers.image.description="DeepSeek-V4.1-Flash on 2x RTX PRO 6000 (SM120) + 2x A100 (SM80), PP2xTP2" \
      dsv41.base.image="${BASE}" \
      dsv41.zanooda.commit="${ZANOODA_COMMIT}"

RUN apt-get update \
 && apt-get install -y --no-install-recommends git patch \
 && rm -rf /var/lib/apt/lists/*

# --- layer 2: third-party SM80 patch set, pinned -----------------------------
RUN git clone https://github.com/Zanooda/deepseek-v4.1-flash-cmp170hx /tmp/zanooda \
 && cd /tmp/zanooda \
 && git checkout ${ZANOODA_COMMIT} \
 && cp -r overlay/vllm/. ${SITE}/vllm/ \
 && rm -rf /tmp/zanooda

# --- layer 3: our deltas ----------------------------------------------------
COPY patches/ /tmp/ours/patches/
RUN cd ${SITE} \
 && for p in /tmp/ours/patches/*.diff; do \
      echo "applying $p"; \
      patch -p1 --batch --forward < "$p" || exit 1; \
    done \
 && rm -rf /tmp/ours/patches

COPY overlay/ ${SITE}/vllm/
COPY launch/ /opt/dsv41/launch/
COPY README.md BENCHMARKS.md /opt/dsv41/

WORKDIR /opt/dsv41
