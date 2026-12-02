#!/bin/bash
set -euo pipefail

# Usage:
#   bash hpc/run_all.sh               # Full pipeline with Oracle SFT warm-start (Steps 00-06)
#   bash hpc/run_all.sh --grpo-zero   # SFT-free GRPO-Zero pipeline directly from base Qwen2.5-3B-Instruct (skips Steps 02-04)

GRPO_ZERO=0
for arg in "$@"; do
    case "$arg" in
        --grpo-zero|--no-sft)
            GRPO_ZERO=1
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            echo "Usage: bash hpc/run_all.sh [--grpo-zero]" >&2
            exit 1
            ;;
    esac
done

if [ "$GRPO_ZERO" -eq 1 ]; then
    echo "Submitting Thrifty RAG GRPO-Zero Pipeline (No SFT Pre-Training) to Slurm..."
else
    echo "Submitting Thrifty RAG Full Pipeline (With SFT Warm-Start) to Slurm..."
fi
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

if [ "$GRPO_ZERO" -eq 1 ]; then
    # Skip Steps 02-04 (Oracle SFT warm-start); launch GRPO-Zero directly from base Qwen/Qwen2.5-3B-Instruct
    echo "Skipping Steps 02-04 (SFT pre-training) for GRPO-Zero..."

    # Step 05a (Stage 1): HotpotQA Multi-Hop GRPO-Zero (LoRA LR 5e-6 -> 5e-7, kl=0.001, clip=0.2, temp=1.0)
    echo "Submitting 05b_grpo_zero_p1_hotpot (waiting for $JOB01C)..."
    JOB05_P1=$(sbatch --parsable --dependency=afterok:$JOB01C hpc/run_05b_train_grpo_zero.sbatch \
        --run_name thrifty-rag-grpo-zero-p1-hotpot \
        --output_dir models/thrifty-rag-grpo-zero-p1-hotpot \
        --datasets hotpot \
        --joule_lambda 1.5e-5 \
        --learning_rate 1.0e-5 \
        --head_lr_mult 5.0 \
        --min_lr 1.0e-6 \
        --warmup_updates 12 \
        --kl_coef 0.001 \
        --clip_eps 0.2 \
        --temperature 1.0 \
        --num_generations 4 \
        --gradient_accum 4 \
        --lora_r 16 \
        --lora_alpha 32 \
        --start_step 0 \
        --total_steps 1000 \
        --save_steps 500,750,1000 \
        --use-action-mask \
        --no-force-trajectory \
        --seed 42)
    echo "  grpo_p1    Job ID: $JOB05_P1"

    # Step 05b (Stage 2): Mixed-Dataset Transfer & Thrifty Calibration (lower peak LR 2e-6 -> 5e-7 on Stage 1 adapter)
    echo "Submitting 05b_grpo_zero_p2_mixed (waiting for $JOB05_P1)..."
    JOB05_P2=$(sbatch --parsable --dependency=afterok:$JOB05_P1 hpc/run_05b_train_grpo_zero.sbatch \
        --run_name thrifty-rag-grpo-zero-p2-mixed \
        --output_dir models/thrifty-rag-grpo-zero-p2-mixed \
        --resume_from models/thrifty-rag-grpo-zero-p1-hotpot/step_1000 \
        --datasets hotpot,squad,nq \
        --joule_lambda 7.0e-6 \
        --learning_rate 2.0e-6 \
        --min_lr 5.0e-7 \
        --warmup_updates 12 \
        --kl_coef 0.001 \
        --clip_eps 0.2 \
        --temperature 1.0 \
        --num_generations 4 \
        --gradient_accum 8 \
        --start_step 1000 \
        --total_steps 2000 \
        --save_steps 1500,1750,2000 \
        --use-action-mask \
        --no-force-trajectory \
        --seed 42)
    echo "  grpo_p2    Job ID: $JOB05_P2"

    # Step 06: Evaluate Baselines and 2-Stage GRPO-Zero Checkpoints (skipping SFT baseline)
    echo "Submitting 06_eval_checkpoints (waiting for $JOB05_P2)..."
    JOB06=$(sbatch --parsable --dependency=afterok:$JOB05_P2 hpc/run_06_eval_checkpoints.sbatch \
        --datasets hotpot squad nq \
        --num_samples 200 \
        --seed 42 \
        --skip_sft \
        --use-action-mask \
        --output_json results/eval_thrifty_rag_grpo_zero_2stage.json \
        --checkpoints \
            models/thrifty-rag-grpo-zero-p1-hotpot/step_1000 \
            models/thrifty-rag-grpo-zero-p2-mixed/step_1500 \
            models/thrifty-rag-grpo-zero-p2-mixed/step_1750 \
            models/thrifty-rag-grpo-zero-p2-mixed/step_2000 \
            models/thrifty-rag-grpo-zero-p2-mixed/best)
    echo "  eval       Job ID: $JOB06"
else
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

    # Step 05a (Stage 1): HotpotQA Multi-Hop Mastery (forced exploration + peak LR 1.5e-6 -> 5e-7)
    echo "Submitting 05a_train_grpo_p1_hotpot (waiting for $JOB04)..."
    JOB05_P1=$(sbatch --parsable --dependency=afterok:$JOB04 hpc/run_05_train_grpo.sbatch \
        --run_name thrifty-rag-grpo-p1-hotpot \
        --output_dir models/thrifty-rag-grpo-p1-hotpot \
        --datasets hotpot \
        --joule_lambda 7.0e-6 \
        --learning_rate 1.5e-6 \
        --min_lr 5.0e-7 \
        --warmup_updates 12 \
        --kl_coef 0.0015 \
        --gradient_accum 8 \
        --start_step 0 \
        --total_steps 1000 \
        --save_steps 500,750,1000 \
        --force-trajectory \
        --seed 42)
    echo "  grpo_p1    Job ID: $JOB05_P1"

    # Step 05b (Stage 2): Mixed-Dataset Transfer & Thrifty Calibration (organic 4-rollout sampling)
    echo "Submitting 05b_train_grpo_p2_mixed (waiting for $JOB05_P1)..."
    JOB05_P2=$(sbatch --parsable --dependency=afterok:$JOB05_P1 hpc/run_05_train_grpo.sbatch \
        --run_name thrifty-rag-grpo-p2-mixed \
        --output_dir models/thrifty-rag-grpo-p2-mixed \
        --resume_from models/thrifty-rag-grpo-p1-hotpot/step_1000 \
        --datasets hotpot,squad,nq \
        --joule_lambda 7.0e-6 \
        --learning_rate 1.5e-6 \
        --min_lr 5.0e-7 \
        --warmup_updates 12 \
        --kl_coef 0.0015 \
        --gradient_accum 8 \
        --start_step 1000 \
        --total_steps 2000 \
        --save_steps 1500,1750,2000 \
        --no-force-trajectory \
        --seed 42)
    echo "  grpo_p2    Job ID: $JOB05_P2"

    # Step 06: Evaluate Baselines, SFT, and 2-Stage GRPO Checkpoints with Live CodeCarbon
    echo "Submitting 06_eval_checkpoints (waiting for $JOB05_P2)..."
    JOB06=$(sbatch --parsable --dependency=afterok:$JOB05_P2 hpc/run_06_eval_checkpoints.sbatch \
        --datasets hotpot squad nq \
        --num_samples 200 \
        --seed 42 \
        --output_json results/eval_thrifty_rag_2stage.json \
        --checkpoints \
            models/thrifty-rag-grpo-p1-hotpot/step_1000 \
            models/thrifty-rag-grpo-p2-mixed/step_1500 \
            models/thrifty-rag-grpo-p2-mixed/step_1750 \
            models/thrifty-rag-grpo-p2-mixed/step_2000 \
            models/thrifty-rag-grpo-p2-mixed/best)
    echo "  eval       Job ID: $JOB06"
fi

echo "All pipeline jobs submitted! Monitor with: squeue -u $USER"
