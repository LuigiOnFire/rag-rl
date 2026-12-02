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
export LLM_MODEL="${LLM_MODEL:-qwen2.5:32b}"
export SLM_MODEL="${SLM_MODEL:-qwen2.5:3b}"

RUN_NAME="${RUN_NAME:-thrifty-rag-grpo-zero}"
OUTPUT_DIR="${OUTPUT_DIR:-models/${RUN_NAME}}"
TB_DIR="${TB_DIR:-runs/${RUN_NAME}}"
TOTAL_STEPS="${TOTAL_STEPS:-1000}"

.venv/bin/python -u scripts/05b_train_grpo_zero.py \
  --run_name "$RUN_NAME" \
  --output_dir "$OUTPUT_DIR" \
  --tb_dir "$TB_DIR" \
  --datasets hotpot \
  --total_steps "$TOTAL_STEPS" \
  --save_every 50 \
  --eval_every 50 \
  --save_steps 250,500,750,1000 \
  --joule_lambda 1.5e-5 \
  --learning_rate 1.0e-5 \
  --head_lr_mult 5.0 \
  --min_lr 1.0e-6 \
  --kl_coef 0.001 \
  --clip_eps 0.2 \
  --temperature 1.0 \
  --num_generations 4 \
  --gradient_accum 4 \
  --lora_r 16 \
  --lora_alpha 32 \
  --use-action-mask \
  --no-force-trajectory \
  --seed 42 \
  --no_wandb \
  "$@"
