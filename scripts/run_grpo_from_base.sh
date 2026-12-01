#!/usr/bin/env bash
set -euo pipefail

# Direct GRPO training from base Qwen/Qwen2.5-3B-Instruct (no SFT warm-start)
# with live TensorBoard logging in runs/<RUN_NAME>.
#
# Usage:
#   bash scripts/run_grpo_from_base.sh [extra 05_train_grpo.py args...]
#
# View live metrics in TensorBoard:
#   .venv/bin/tensorboard --logdir runs --port 6006

export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export LLM_MODEL="${LLM_MODEL:-llama3.1:latest}"
# Leave SLM_MODEL unset so 05_train_grpo.py loads HF Qwen/Qwen2.5-3B-Instruct
# while workers.py uses Ollama's default 1B SLM.
unset SLM_MODEL || true

RUN_NAME="${RUN_NAME:-greenrag-grpo-from-base}"
OUTPUT_DIR="${OUTPUT_DIR:-models/${RUN_NAME}}"
TB_DIR="${TB_DIR:-runs/${RUN_NAME}}"

.venv/bin/python -u scripts/05_train_grpo.py \
  --from_base \
  --run_name "$RUN_NAME" \
  --output_dir "$OUTPUT_DIR" \
  --tb_dir "$TB_DIR" \
  --datasets hotpot \
  --total_steps 200 \
  --save_every 25 \
  --eval_every 25 \
  --joule_lambda 2.0e-5 \
  --learning_rate 3.0e-6 \
  --kl_coef 0.001 \
  --gradient_accum 4 \
  --no_wandb \
  "$@"
