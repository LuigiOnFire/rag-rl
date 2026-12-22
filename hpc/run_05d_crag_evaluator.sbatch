#!/bin/bash
#SBATCH --job-name=05d_crag_eval
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/%j_05d_crag_evaluator.out

set -euo pipefail
mkdir -p logs data/meta models

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ -f ~/.env ]; then
    set -a
    source ~/.env
    set +a
fi

UNIQUE_PORT=$(( 11000 + (${SLURM_JOB_ID:-434} % 10000) ))
echo "Starting Supervised CRAG Evaluator Training on $HOSTNAME | Assigned Ollama Port: $UNIQUE_PORT"

export HF_HOME="/scratch.hpc/$USER/.cache/huggingface"
export APPTAINERENV_HF_HOME="$HF_HOME"
export JAVA_HOME="/scratch.hpc/$USER/.local/java/jdk-21.0.4+7"
export APPTAINERENV_JAVA_HOME="$JAVA_HOME"
export APPTAINERENV_PATH="$JAVA_HOME/bin:$PATH"
export PYSERINI_CACHE="/scratch.hpc/$USER/.cache/pyserini"
mkdir -p "$PYSERINI_CACHE"
export APPTAINERENV_PYSERINI_CACHE="$PYSERINI_CACHE"

if [ $# -eq 0 ]; then
    set -- \
        --base_model Qwen/Qwen2.5-1.5B-Instruct \
        --datasets hotpot,squad,nq \
        --num_train_per_dataset 500 \
        --labels_jsonl data/meta/crag_evaluator_train_labels.jsonl \
        --output_dir models/thrifty-rag-crag-evaluator-1.5b \
        --epochs 3 \
        --seed 42
fi

echo "Passing arguments to Supervised CRAG Evaluator script: $*"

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

        ./bin/ollama serve > "logs/ollama_crag_'"$UNIQUE_PORT"'.log" 2>&1 &
        OLLAMA_PID=$!
        trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT

        sleep 15

        if [ -n "${LLM_MODEL:-}" ]; then ./bin/ollama pull "$LLM_MODEL"; fi
        if [ -n "${SLM_MODEL:-}" ]; then ./bin/ollama pull "$SLM_MODEL"; fi

        .venv/bin/python -u scripts/05d_train_crag_evaluator.py "$@"
    ' bash "$@"

echo "Supervised CRAG Evaluator Training complete."
