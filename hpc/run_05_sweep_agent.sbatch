#!/bin/bash
#SBATCH --job-name=05_sweep_agent
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --array=1-2
#SBATCH --output=logs/%A_%a_05_sweep_agent.out

set -euo pipefail
mkdir -p logs

if [ -z "${1:-}" ]; then
  echo "Error: You must provide a wandb sweep ID as the first argument."
  echo "Usage: sbatch hpc/run_05_sweep_agent.sbatch username/project/sweep_id"
  exit 1
fi

export SWEEP_ID="$1"

if [ -f ~/.env ]; then
    set -a
    source ~/.env
    set +a
fi

UNIQUE_PORT=$(( 11000 + ((${SLURM_ARRAY_JOB_ID:-434} + ${SLURM_ARRAY_TASK_ID:-0}) % 10000) ))
echo "Starting W&B Agent for sweep $SWEEP_ID on $HOSTNAME | Assigned Ollama Port: $UNIQUE_PORT"

export HF_HOME="/scratch.hpc/$USER/.cache/huggingface"
export APPTAINERENV_HF_HOME="$HF_HOME"
export JAVA_HOME="/scratch.hpc/$USER/.local/java/jdk-21.0.4+7"
export APPTAINERENV_JAVA_HOME="$JAVA_HOME"
export APPTAINERENV_PATH="$JAVA_HOME/bin:$PATH"
export PYSERINI_CACHE="/scratch.hpc/$USER/.cache/pyserini"
mkdir -p "$PYSERINI_CACHE"
export APPTAINERENV_PYSERINI_CACHE="$PYSERINI_CACHE"

apptainer exec --nv \
    --bind "/scratch.hpc/$USER:/scratch.hpc/$USER" \
    --env-file ~/.env \
    pytorch_2.4.0-cuda12.1-cudnn9-devel.sif \
    bash -c '
        set -euo pipefail
        echo "Starting Ollama inside container on 127.0.0.1:'"$UNIQUE_PORT"'..."
        export OLLAMA_MODELS="./ollama_models"
        export OLLAMA_HOST="127.0.0.1:'"$UNIQUE_PORT"'"
        export OLLAMA_FLASH_ATTENTION=true
        export OLLAMA_KV_CACHE_TYPE=q8_0
        export OLLAMA_GPU_OVERHEAD=15032385536
        export OLLAMA_KEEP_ALIVE="5m"
        export OLLAMA_MAX_LOADED_MODELS=2
        export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

        ./bin/ollama serve > "logs/ollama_grpo_sweep_'"$UNIQUE_PORT"'.log" 2>&1 &
        OLLAMA_PID=$!
        trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT

        sleep 15
        if [ -n "${LLM_MODEL:-}" ]; then ./bin/ollama pull "$LLM_MODEL"; fi
        if [ -n "${SLM_MODEL:-}" ]; then ./bin/ollama pull "$SLM_MODEL"; fi

        echo "Running Wandb Agent for Sweep: $SWEEP_ID"
        export GRPO_RUN_ID="sweep_${SLURM_ARRAY_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}"
        export WANDB_NAME="$GRPO_RUN_ID"
        .venv/bin/wandb agent "$SWEEP_ID"
    '
