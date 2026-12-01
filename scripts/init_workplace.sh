#!/bin/bash
set -euo pipefail
echo "Initializing Thrifty RAG Workspace for NVIDIA HPC..."

# 1. Create necessary directories
echo "Setting up directories..."
mkdir -p logs ollama_models data results

# 2. Download Ollama if it doesn't exist
if [ ! -f "bin/ollama" ]; then
    echo "Downloading Ollama binary for Linux..."
    curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst -o ollama.tar.zst
    tar -xf ollama.tar.zst
    rm -f ollama.tar.zst
else
    echo "Ollama binary already exists."
fi

# 3. Scaffold the secure .env vault in the user's home directory
if [ ! -f ~/.env ]; then
    echo "Creating secure ~/.env template..."
    cat <<'EOF' > ~/.env
# Thrifty RAG Configuration
DIRECTOR_MODEL=Qwen/Qwen2.5-3B-Instruct
LLM_MODEL=llama3:8b
SLM_MODEL=hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest
HF_TOKEN=put_your_token_here
WANDB_API_KEY=
EOF
    chmod 600 ~/.env
    echo "ACTION REQUIRED: Edit ~/.env to set your HF_TOKEN (and optional WANDB_API_KEY)."
else
    echo "Secure ~/.env file already exists (verify DIRECTOR_MODEL, LLM_MODEL, SLM_MODEL are set)."
fi

# 4. Submit the heavy lifting to Slurm
echo "Submitting Apptainer and Python setup job to Slurm..."
sbatch hpc/setup_env.sbatch

echo "Workspace initialization triggered! Use 'squeue -u $USER' to monitor the setup."
