#!/bin/bash
#SBATCH --job-name=01c_calibrate
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%j_01c_calibrate.out

set -euo pipefail
mkdir -p logs data

if [ -f ~/.env ]; then
    set -a
    source ~/.env
    set +a
fi

UNIQUE_PORT=$(( 11000 + (${SLURM_JOB_ID:-434} % 10000) ))
echo "Starting CodeCarbon Calibration on $HOSTNAME | Assigned Ollama Port: $UNIQUE_PORT"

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
        export OLLAMA_GPU_OVERHEAD=12884901888
        export OLLAMA_KEEP_ALIVE="5m"
        export OLLAMA_MAX_LOADED_MODELS=2

        ./bin/ollama serve > "logs/ollama_calib_'"$UNIQUE_PORT"'.log" 2>&1 &
        OLLAMA_PID=$!
        trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT

        sleep 15

        if [ -n "${LLM_MODEL:-}" ]; then ./bin/ollama pull "$LLM_MODEL"; fi
        if [ -n "${SLM_MODEL:-}" ]; then ./bin/ollama pull "$SLM_MODEL"; fi

        # Preserve allocated GPU IDs before stripping SLURM_* env vars for CodeCarbon
        if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS:-}}" ]; then
            export CUDA_VISIBLE_DEVICES="${SLURM_STEP_GPUS:-${SLURM_JOB_GPUS}}"
        fi
        # Strip SLURM_* env vars before CodeCarbon initializes
        for var in $(compgen -v | grep "^SLURM_" || true); do
            unset "$var"
        done

        echo "Running CodeCarbon Calibration with args: $*"
        .venv/bin/python -u scripts/01c_calibrate.py "$@"
    ' bash "$@"

echo "Calibration complete."
