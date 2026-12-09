#!/usr/bin/env bash
set -euo pipefail
# Run in a dedicated Linux/CUDA environment, not the UI environment.
: "${MODEL_PATH:?Set MODEL_PATH to your checked Qwen2.5-VL snapshot or merged fine-tuned model}"
mkdir -p logs
python -m pip freeze > logs/vllm-environment.txt
nvidia-smi > logs/vllm-gpu.txt
vllm serve "$MODEL_PATH" \
  --served-model-name omnitune-vlm \
  --host 127.0.0.1 --port "${VLLM_PORT:-8000}" \
  --dtype bfloat16 --max-model-len 8192 \
  --gpu-memory-utilization 0.85 --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":6,"video":1}' \
  2>&1 | tee logs/vllm-server.log
