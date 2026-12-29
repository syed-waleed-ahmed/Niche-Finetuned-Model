# The model to answer with: source exp/model_env.sh released|coder|qwen35|seed-N
case "$1" in
  released) eval "$(fastapi-assistant export env model-release.json)" ;;
  coder)
    GGUF_REPO_ID=Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF
    GGUF_FILENAME=qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
    GGUF_REVISION=f86cb2c1fa58255f8052cc32aeede1b7482d4361
    GGUF_SHA256=cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046
    FINETUNED_WEIGHTS=false MODEL_VERSION=Qwen2.5-Coder-1.5B-Instruct ;;
  qwen35)
    GGUF_REPO_ID=unsloth/Qwen3.5-2B-GGUF
    GGUF_FILENAME=Qwen3.5-2B-Q4_K_M.gguf
    GGUF_REVISION=f6d5376be1edb4d416d56da11e5397a961aca8ae
    GGUF_SHA256=aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223
    FINETUNED_WEIGHTS=false MODEL_VERSION=Qwen3.5-2B ;;
  seed-*) GGUF_PATH=/tmp/trained/$1.gguf FINETUNED_WEIGHTS=true MODEL_VERSION=$1 ;;
esac
ENGINE_BACKEND=llamacpp
