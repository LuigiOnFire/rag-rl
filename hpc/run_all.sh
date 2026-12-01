#!/bin/bash
set -euo pipefail

echo "Submitting Thrifty RAG Full Pipeline to Slurm..."
mkdir -p logs data results

# Step 00: Build both corpora in parallel (fullwiki for HotpotQA, squad_wiki for SQuAD/NQ)
echo "Submitting 00_build_corpus (fullwiki & squad_wiki)..."
JOB00_HOTPOT=$(sbatch --parsable hpc/run_00_build_corpus.sbatch fullwiki)
JOB00_SQUAD=$(sbatch --parsable hpc/run_00_build_corpus.sbatch squad_wiki)
echo "  fullwiki   Job ID: $JOB00_HOTPOT"
echo "  squad_wiki Job ID: $JOB00_SQUAD"

# Step 01a: Build fullwiki Lucene sparse index & pre-warm DPR sparse cache
echo "Submitting 01a_sparse_index..."
JOB01A_HOTPOT=$(sbatch --parsable --dependency=afterok:$JOB00_HOTPOT hpc/run_01a_sparse_index.sbatch fullwiki)
JOB01A_SQUAD=$(sbatch --parsable --dependency=afterok:$JOB00_SQUAD hpc/run_01a_sparse_index.sbatch squad_wiki)
echo "  fullwiki   Job ID: $JOB01A_HOTPOT"
echo "  dpr cache  Job ID: $JOB01A_SQUAD"

# Step 01b: Build FAISS HNSW dense indices for both corpora in parallel
echo "Submitting 01b_dense_index (HNSW for fullwiki & squad_wiki)..."
JOB01B_HOTPOT=$(sbatch --parsable --dependency=afterok:$JOB00_HOTPOT hpc/run_01b_dense_index.sbatch fullwiki hnsw)
JOB01B_SQUAD=$(sbatch --parsable --dependency=afterok:$JOB00_SQUAD hpc/run_01b_dense_index.sbatch squad_wiki hnsw)
echo "  fullwiki   HNSW Job ID: $JOB01B_HOTPOT"
echo "  squad_wiki HNSW Job ID: $JOB01B_SQUAD"

# Step 01c: Per-dataset CodeCarbon Energy Calibration (waits for all indices)
echo "Submitting 01c_calibrate (waiting for all sparse & HNSW indices)..."
JOB01C=$(sbatch --parsable --dependency=afterok:$JOB01A_HOTPOT:$JOB01A_SQUAD:$JOB01B_HOTPOT:$JOB01B_SQUAD hpc/run_01c_calibrate.sbatch)
echo "  calibrate  Job ID: $JOB01C"

# Step 02: Generate Oracle SFT Trajectories (uses freshly calibrated cost_table.json)
echo "Submitting 02_generate (waiting for $JOB01C)..."
JOB02=$(sbatch --parsable --dependency=afterok:$JOB01C hpc/run_02_generate.sbatch)
echo "  generate   Job ID: $JOB02"

# Step 03: Train SFT Warm-Start Policy (latest run only)
echo "Submitting 03_train_sft (waiting for $JOB02)..."
JOB03=$(sbatch --parsable --dependency=afterok:$JOB02 hpc/run_03_train_sft.sbatch --latest-run-only)
echo "  train_sft  Job ID: $JOB03"

# Step 04: Smoke-Test SFT Loop
echo "Submitting 04_test_loop (waiting for $JOB03)..."
JOB04=$(sbatch --parsable --dependency=afterok:$JOB03 hpc/run_04_test_loop.sbatch)
echo "  test_loop  Job ID: $JOB04"

# Step 05: Train Clean GRPO Policy (Bellman Causal Dr. GRPO)
echo "Submitting 05_train_grpo (waiting for $JOB04)..."
JOB05=$(sbatch --parsable --dependency=afterok:$JOB04 hpc/run_05_train_grpo.sbatch)
echo "  train_grpo Job ID: $JOB05"

# Step 06: Evaluate Baselines, SFT, and GRPO Checkpoints with Live CodeCarbon
echo "Submitting 06_eval_checkpoints (waiting for $JOB05)..."
JOB06=$(sbatch --parsable --dependency=afterok:$JOB05 hpc/run_06_eval_checkpoints.sbatch \
    --datasets hotpot squad nq \
    --num_samples 200 \
    --seed 42 \
    --output_json results/eval_thrifty_rag_clean.json \
    --checkpoints \
        models/thrifty-rag-grpo-clean/step_500 \
        models/thrifty-rag-grpo-clean/step_750 \
        models/thrifty-rag-grpo-clean/step_1000 \
        models/thrifty-rag-grpo-clean/best)
echo "  eval       Job ID: $JOB06"

echo "All pipeline jobs submitted! Monitor with: squeue -u $USER"
