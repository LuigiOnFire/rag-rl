#!/bin/bash
#SBATCH --job-name=06_eval_checkpoints
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%j_06_eval_checkpoints.out

set -euo pipefail
mkdir -p logs data results

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -f ~/.env ]; then
    set -a
    source ~/.env
    set +a
fi

UNIQUE_PORT=$(( 11000 + (${SLURM_JOB_ID:-434} % 10000) ))
echo "Starting Checkpoint Evaluation on $HOSTNAME | Assigned Ollama Port: $UNIQUE_PORT"

export HF_HOME="/scratch.hpc/$USER/.cache/huggingface"
export APPTAINERENV_HF_HOME="$HF_HOME"
export JAVA_HOME="/scratch.hpc/$USER/.local/java/jdk-21.0.4+7"
export APPTAINERENV_JAVA_HOME="$JAVA_HOME"
export APPTAINERENV_PATH="$JAVA_HOME/bin:$PATH"
export PYSERINI_CACHE="/scratch.hpc/$USER/.cache/pyserini"
mkdir -p "$PYSERINI_CACHE"
export APPTAINERENV_PYSERINI_CACHE="$PYSERINI_CACHE"

# Default to standardized Stage 3 cross-dataset dev evaluation (N=200, seed=42)
if [ $# -eq 0 ]; then
    set -- \
        --datasets hotpot squad nq \
        --num_samples 200 \
        --seed 42 \
        --output_json results/eval_thrifty_rag.json
fi

echo "Passing arguments to evaluation script: $*"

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

        ./bin/ollama serve > "logs/ollama_eval_'"$UNIQUE_PORT"'.log" 2>&1 &
        OLLAMA_PID=$!
        trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT

        sleep 15

        if [ -n "${LLM_MODEL:-}" ]; then ./bin/ollama pull "$LLM_MODEL"; fi
        if [ -n "${SLM_MODEL:-}" ]; then ./bin/ollama pull "$SLM_MODEL"; fi

        # Preserve allocated GPU IDs before stripping SLURM_* env vars for CodeCarbon
        if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-}}" ]; then
            export CUDA_VISIBLE_DEVICES="${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS}}"
        fi
        # Strip all SLURM variables before Python/CodeCarbon launches
        for var in $(compgen -v | grep "^SLURM_" || true); do
            unset "$var"
        done

        echo "Running Python Checkpoint Evaluation with args: $*"
        .venv/bin/python -u scripts/06_eval_checkpoints.py "$@"
    ' bash "$@"

echo "Checkpoint Evaluation complete."
