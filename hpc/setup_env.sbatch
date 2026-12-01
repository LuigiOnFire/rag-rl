#!/bin/bash
#SBATCH --job-name=setup_env
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/setup_%j.out

set -euo pipefail
echo "Starting NVIDIA environment setup on $HOSTNAME"

# 1. Paths
export JAVA_DIR="/scratch.hpc/$USER/.local/java"
export JAVA_HOME="${JAVA_DIR}/jdk-21.0.4+7"
export APPTAINER_CACHEDIR="/scratch.hpc/$USER/.apptainer_cache"
export APPTAINER_TMPDIR="/scratch.hpc/$USER/.apptainer_tmp"
export PYSERINI_CACHE="/scratch.hpc/$USER/.cache/pyserini"
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$JAVA_DIR" "$PYSERINI_CACHE" logs

# 2. Ensure Temurin JDK 21 is present for Pyserini / Lucene
if [ ! -x "$JAVA_HOME/bin/java" ]; then
    echo "JDK 21 not found at $JAVA_HOME; downloading Eclipse Temurin JDK 21.0.4+7..."
    JDK_URL="https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.4%2B7/OpenJDK21U-jdk_x64_linux_hotspot_21.0.4_7.tar.gz"
    curl -fL "$JDK_URL" -o "${JAVA_DIR}/jdk21.tar.gz"
    tar -xzf "${JAVA_DIR}/jdk21.tar.gz" -C "$JAVA_DIR"
    rm -f "${JAVA_DIR}/jdk21.tar.gz"
else
    echo "JDK 21 already present at $JAVA_HOME."
fi

# 3. Pull the PyTorch/CUDA image if not already present
if [ ! -f pytorch_2.4.0-cuda12.1-cudnn9-devel.sif ]; then
    echo "Pulling NVIDIA Apptainer image..."
    apptainer pull --force docker://pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel
fi

# 4. Create the virtual environment if not already present
if [ ! -d .venv ]; then
    echo "Creating .venv..."
    apptainer run --nv --env JAVA_HOME="$JAVA_HOME" --env PATH="$JAVA_HOME/bin:$PATH" \
        pytorch_2.4.0-cuda12.1-cudnn9-devel.sif python -m venv .venv
fi

# 5. Install dependencies
echo "Installing dependencies..."
apptainer run --nv --env JAVA_HOME="$JAVA_HOME" --env PATH="$JAVA_HOME/bin:$PATH" \
    pytorch_2.4.0-cuda12.1-cudnn9-devel.sif .venv/bin/pip install -r requirements.txt

# 6. Clean up temporary Apptainer caches
rm -rf "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

echo "Setup complete! You are ready to run the pipeline."
