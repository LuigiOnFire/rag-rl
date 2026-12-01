#!/bin/bash
#SBATCH --job-name=03_train_sft
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%j_03_train_sft.out

set -euo pipefail
mkdir -p logs

if [ -f ~/.env ]; then
    set -a
    source ~/.env
    set +a
fi

echo "Starting SFT Training on $HOSTNAME"
export HF_HOME="/scratch.hpc/$USER/.cache/huggingface"
export APPTAINERENV_HF_HOME="$HF_HOME"
export JAVA_HOME="/scratch.hpc/$USER/.local/java/jdk-21.0.4+7"
export APPTAINERENV_JAVA_HOME="$JAVA_HOME"
export APPTAINERENV_PATH="$JAVA_HOME/bin:$PATH"

# Default to --latest-run-only so legacy trajectory runs on disk do not contaminate SFT
if [ $# -eq 0 ]; then
    set -- --latest-run-only
fi

apptainer exec --nv \
    --bind "/scratch.hpc/$USER:/scratch.hpc/$USER" \
    --env-file ~/.env \
    pytorch_2.4.0-cuda12.1-cudnn9-devel.sif \
    .venv/bin/python -u scripts/03_train_sft.py "$@"

echo "SFT Training complete."
