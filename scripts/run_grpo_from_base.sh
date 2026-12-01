#!/usr/bin/env bash
set -euo pipefail

# Direct GRPO training from base Qwen/Qwen2.5-3B-Instruct (no SFT warm-start)
# with live TensorBoard logging in runs/<RUN_NAME>.
#
# Usage:
#   bash scripts/run_grpo_from_base.sh [extra 05b_train_grpo_zero.py args...]
#
# View live metrics in TensorBoard:
#   .venv/bin/tensorboard --logdir runs --port 6006

export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-21-openjdk-amd64}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export DIRECTOR_MODEL="${DIRECTOR_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export LLM_MODEL="${LLM_MODEL:-llama3:8b}"
export SLM_MODEL="${SLM_MODEL:-hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest}"

RUN_NAME="${RUN_NAME:-thrifty-rag-grpo-zero}"
OUTPUT_DIR="${OUTPUT_DIR:-models/${RUN_NAME}}"
TB_DIR="${TB_DIR:-runs/${RUN_NAME}}"

.venv/bin/python -u scripts/05b_train_grpo_zero.py \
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
  --seed 42 \
  --no_wandb \
  "$@"
