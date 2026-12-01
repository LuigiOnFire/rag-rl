#!/bin/bash
#SBATCH --job-name=01a_sparse_index
#SBATCH --nodes=1
#SBATCH --partition=l40s
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j_01a_sparse_index.out

set -euo pipefail
mkdir -p logs

if [ -f ~/.env ]; then
    set -a
    source ~/.env
    set +a
fi

# Java / Pyserini environment variables
export JAVA_HOME="/scratch.hpc/$USER/.local/java/jdk-21.0.4+7"
export APPTAINERENV_JAVA_HOME="$JAVA_HOME"
export APPTAINERENV_PATH="$JAVA_HOME/bin:$PATH"
export PYSERINI_CACHE="/scratch.hpc/$USER/.cache/pyserini"
mkdir -p "$PYSERINI_CACHE"
export APPTAINERENV_PYSERINI_CACHE="$PYSERINI_CACHE"

INDEX_DIR="data/indices/fullwiki_index"

# 1. Logic for SQuAD/NQ (Prebuilt wikipedia-dpr index: warm the cache in scratch)
if [[ "${1:-}" == "squad" ]] || [[ "${1:-}" == "squad_wiki" ]] || [[ "${1:-}" == "dpr_wiki" ]]; then
    echo "Pre-warming Pyserini prebuilt 'wikipedia-dpr' index cache in $PYSERINI_CACHE..."
    apptainer exec \
        --bind "/scratch.hpc/$USER:/scratch.hpc/$USER" \
        --env-file ~/.env \
        pytorch_2.4.0-cuda12.1-cudnn9-devel.sif \
        bash -lc ".venv/bin/python -u -c \"from pyserini.search.lucene import LuceneSearcher; LuceneSearcher.from_prebuilt_index('wikipedia-dpr'); print('Prebuilt wikipedia-dpr index cached successfully.')\""
    exit 0
fi

# 2. Logic for Fullwiki (Custom Lucene build)
if [ -d "$INDEX_DIR" ] && [ "$(ls -A "$INDEX_DIR")" ]; then
    echo "Sparse index directory $INDEX_DIR already exists and is not empty. Skipping."
    exit 0
fi

echo "Building Lucene index for fullwiki..."
apptainer exec \
    --bind "/scratch.hpc/$USER:/scratch.hpc/$USER" \
    --env-file ~/.env \
    pytorch_2.4.0-cuda12.1-cudnn9-devel.sif \
    bash -lc ".venv/bin/python -u scripts/01a_build_sparse_index.py --corpus-type fullwiki"
