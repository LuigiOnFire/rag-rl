#!/bin/bash
#SBATCH --job-name=05b_grpo_zero
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --time=60:00:00
#SBATCH --output=logs/%j_05b_grpo_zero.out

set -euo pipefail
mkdir -p logs

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -f ~/.env ]; then
    set -a
    source ~/.env
    set +a
fi

UNIQUE_PORT=$(( 11000 + (${SLURM_JOB_ID:-434} % 10000) ))
echo "Starting Thrifty RAG GRPO-Zero Training on $HOSTNAME | Assigned Ollama Port: $UNIQUE_PORT"

export HF_HOME="/scratch.hpc/$USER/.cache/huggingface"
export APPTAINERENV_HF_HOME="$HF_HOME"
export JAVA_HOME="/scratch.hpc/$USER/.local/java/jdk-21.0.4+7"
export APPTAINERENV_JAVA_HOME="$JAVA_HOME"
export APPTAINERENV_PATH="$JAVA_HOME/bin:$PATH"
export PYSERINI_CACHE="/scratch.hpc/$USER/.cache/pyserini"
mkdir -p "$PYSERINI_CACHE"
export APPTAINERENV_PYSERINI_CACHE="$PYSERINI_CACHE"

# Default to 3,000-step mixed-dataset GRPO-Zero smoke test (zero-init 9-action head + KV-cache)
if [ $# -eq 0 ]; then
    set -- \
        --run_name thrifty-rag-v15-grpo-zero-head-25e5 \
        --output_dir models/thrifty-rag-v15-grpo-zero-head-25e5 \
        --datasets hotpot,squad,nq \
        --joule_lambda 2.5e-4 \
        --learning_rate 1.0e-5 \
        --head_lr_mult 5.0 \
        --min_lr 1.0e-6 \
        --kl_coef 0.001 \
        --clip_eps 0.2 \
        --temperature 1.0 \
        --gradient_accum 4 \
        --start_step 0 \
        --total_steps 3000 \
        --save_steps 500,1000,1500,2000,2500,3000 \
        --no-force-trajectory \
        --use-action-mask \
        --seed 42
fi

echo "Passing arguments to GRPO-Zero script: $*"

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
        export OLLAMA_GPU_OVERHEAD=12884901888
        export OLLAMA_KEEP_ALIVE="5m"
        export OLLAMA_MAX_LOADED_MODELS=2
        export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

        ./bin/ollama serve > "logs/ollama_grpo_zero_'"$UNIQUE_PORT"'.log" 2>&1 &
        OLLAMA_PID=$!
        trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT

        sleep 15

        if [ -n "${LLM_MODEL:-}" ]; then ./bin/ollama pull "$LLM_MODEL"; fi
        if [ -n "${SLM_MODEL:-}" ]; then ./bin/ollama pull "$SLM_MODEL"; fi

        .venv/bin/python -u scripts/05b_train_grpo_zero.py "$@"
    ' bash "$@"

echo "GRPO-Zero Training complete."
