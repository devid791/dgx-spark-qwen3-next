#!/bin/bash
# Canonical deployment of Qwen3-Next-Thinking NVFP4 with MTP on DGX Spark.
#
# Usage: ./docker-run-example.sh [IMAGE] [CONTAINER_NAME] [PORT]
#
# Requires:
# - Patched image built via ../docker/build-patched-image.sh
# - Model already downloaded to ~/.cache/huggingface
#   (e.g. HF_TOKEN=... uvx hf download nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4)

set -e

IMAGE="${1:-vllm-patched:mtp-fix}"
CONTAINER="${2:-qwen3next}"
PORT="${3:-8000}"

MODEL="nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4"
SERVED_NAME="qwen3-next-thinking"

echo "=== Deploying $MODEL on port $PORT ==="
docker rm -f "$CONTAINER" 2>/dev/null || true

docker run -d \
  --name "$CONTAINER" \
  --gpus all --ipc host --shm-size 64gb --network host \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm \
  "$IMAGE" \
    vllm serve "$MODEL" \
      --served-model-name "$SERVED_NAME" \
      --host 0.0.0.0 --port "$PORT" \
      --trust-remote-code \
      --max-model-len 262144 \
      --max-num-seqs 16 \
      --gpu-memory-utilization 0.9 \
      --kv-cache-dtype fp8 \
      --enable-chunked-prefill \
      --enable-prefix-caching \
      --tensor-parallel-size 1 \
      --load-format fastsafetensors \
      --reasoning-parser deepseek_r1 \
      --tool-call-parser hermes \
      --enable-auto-tool-choice \
      --speculative-config '{"method":"qwen3_next_mtp","num_speculative_tokens":2}'

echo ""
echo "Deployed. Monitor: docker logs -f $CONTAINER"
echo "Health:  curl http://localhost:$PORT/health"
echo ""
echo "First load takes ~4 min (weights + CUDA graph capture)."
