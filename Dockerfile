# syntax=docker/dockerfile:1.7
#
# Production image: FastAPI service + llama.cpp (quantized GGUF on CPU).
# No torch, no compiler in the final image. Builds for linux/amd64 and linux/arm64
# (Oracle Ampere) from the same file.
#
#   docker build -t fastapi-assistant .
#   docker build --build-arg BAKE_MODEL=true -t fastapi-assistant:baked .   # weights inside
#
# Model weights are pulled from the Hugging Face Hub at the pinned revision on first
# start unless BAKE_MODEL=true. Configure the release with the env vars printed by
# `fastapi-assistant export env model-release.json`.

ARG PYTHON_VERSION=3.11

# ---- builder: compile wheels (llama-cpp-python needs a C/C++ toolchain) -------------
FROM python:${PYTHON_VERSION}-slim AS builder
ARG TARGETARCH
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Portable CPU build: no -march=native, so an image built on a CI runner does not
    # crash with "illegal instruction" on a different host CPU.
    CMAKE_ARGS="-DGGML_NATIVE=OFF" \
    FORCE_CMAKE=1
WORKDIR /build
COPY requirements/serve.txt ./requirements/serve.txt
# Hash-checked download of every pinned dependency, compiled to wheels. On arm64 llama.cpp
# may use the dot product instructions, which double its speed (ADR-002). Ampere, Graviton2
# and later, Apple silicon and the Raspberry Pi 5 have them; a Raspberry Pi 4 does not.
RUN if [ "$TARGETARCH" = "arm64" ]; then \
        CMAKE_ARGS="$CMAKE_ARGS -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod"; \
    fi \
    && pip wheel --require-hashes --wheel-dir /wheels -r requirements/serve.txt
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip wheel --no-deps --wheel-dir /wheels .

# ---- runtime ------------------------------------------------------------------------
FROM python:${PYTHON_VERSION}-slim AS runtime
ARG BAKE_MODEL=false
ARG BAKE_RAG_INDEX=true
ARG GGUF_REPO_ID=Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF
ARG GGUF_FILENAME=qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
ARG GGUF_REVISION=f86cb2c1fa58255f8052cc32aeede1b7482d4361
ARG GGUF_SHA256=cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    EMBEDDING_CACHE_DIR=/models/fastembed \
    RAG_INDEX_DIR=/models/rag_index \
    RAG_ENABLED=false \
    API_HOST=0.0.0.0 \
    API_PORT=8080 \
    HTTP_SERVER=hypercorn \
    LOG_JSON=true \
    ENGINE_BACKEND=llamacpp \
    GGUF_REPO_ID=${GGUF_REPO_ID} \
    GGUF_FILENAME=${GGUF_FILENAME} \
    GGUF_REVISION=${GGUF_REVISION} \
    GGUF_SHA256=${GGUF_SHA256} \
    FINETUNED_WEIGHTS=false \
    MODEL_VERSION=base-qwen2.5-coder-1.5b-q4km \
    WARMUP_ON_STARTUP=true

# Apply Debian security updates the base image does not have yet (the release gate
# fails on fixable HIGH CVEs). libgomp1: OpenMP runtime for llama.cpp's CPU backend.
# CI and Release pass today's UTC date as SECURITY_UPDATES_DATE. The value is part of
# this layer's cache key, so the build cache cannot keep serving an old upgrade while
# the base image digest stays the same (it served OpenSSL 3.5.9 after 3.5.10 shipped).
ARG SECURITY_UPDATES_DATE=unset
RUN echo "Debian security updates as of ${SECURITY_UPDATES_DATE}" \
    && apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Mounted, not copied: a layer keeps what a later one deletes.
RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels \
    pip install --no-index --find-links /wheels /wheels/*.whl
# Packaging tools are build-time only. Removing them drops their CVEs (pip, and the
# wheel and jaraco.context copies vendored in setuptools) from the shipped image.
RUN python -m pip uninstall -y pip setuptools wheel

# What follows writes to /models as the user that reads it later. Changing the owner
# afterwards would store every file a second time.
RUN useradd --create-home --uid 10001 appuser \
    && install -d -o appuser -g appuser /models
USER appuser
WORKDIR /home/appuser

# Optional: bake the documentation index (about 70 MB with the embedding model).
# Retrieval stays opt-in per request (use_retrieval=true, or RAG_ENABLED=true): on
# the base model it raised keyword recall but lowered code validity (see eval/).
RUN if [ "$BAKE_RAG_INDEX" = "true" ]; then \
        fastapi-assistant rag build --target local --workdir /tmp/fastapi-docs \
        && rm -rf /tmp/fastapi-docs; \
    fi
# Optional: bake the GGUF weights (about 1 GB) for faster cold starts.
RUN if [ "$BAKE_MODEL" = "true" ]; then \
        python -c "from huggingface_hub import hf_hub_download as d; d('${GGUF_REPO_ID}', '${GGUF_FILENAME}', revision='${GGUF_REVISION}')"; \
    fi
# License of this project and notices for third-party material baked into the image
# (llama.cpp, the FastAPI documentation index, the embedding model).
COPY LICENSE THIRD_PARTY_NOTICES.md /usr/share/doc/fastapi-assistant/

EXPOSE 8080

# Liveness only; /ready gates traffic until the model is loaded.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os,sys,urllib.request as u; sys.exit(0 if u.urlopen(f'http://127.0.0.1:{os.environ.get(\"API_PORT\",\"8080\")}/health', timeout=4).status == 200 else 1)"

CMD ["fastapi-assistant", "serve"]
