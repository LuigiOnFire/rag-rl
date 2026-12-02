# Thrifty RAG (formerly GreenRAG / CostAware-RAG)

**Goal:** Train an energy-aware Retrieval-Augmented Generation (RAG) routing agent (**Director**) using Supervised Fine-Tuning (SFT) and Bellman Causal Dr. GRPO to maximize answer accuracy while minimizing physical hardware energy consumption (Joules).

The Director acts as a discrete policy router over an environment composed of Small Language Model (SLM) workers, Large Language Model (LLM) workers, sparse BM25 retrieval (Pyserini/Lucene), and dense vector retrieval (FAISS HNSW with `BAAI/bge-base-en-v1.5`). See [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for the full experimental design.

## Architecture & Model Stack (All-Qwen2.5)

- **Policy Router (Director):** `Qwen/Qwen2.5-3B-Instruct` (HuggingFace BF16) with LoRA adapters trained via SFT and GRPO (configured via `DIRECTOR_MODEL`, kept separate from Ollama worker variables).
- **Worker S (Small / SLM):** `qwen2.5:3b` served via Ollama (`SLM_MODEL`, default `qwen2.5:3b`). Used for cheap generation, keyword query formulation, and tactical reasoning.
- **Worker L (Large / LLM):** `qwen2.5:32b` served via Ollama (`LLM_MODEL`, default `qwen2.5:32b`). Used for heavy generation, dense query formulation, strategic reasoning, and multi-hop decomposition.
- **Retriever:**
  - **Sparse:** Pyserini `LuceneSearcher` (`fullwiki_index` for HotpotQA; prebuilt `wikipedia-dpr` for SQuAD/NQ) and `BM25Okapi` for distractor-mode ephemeral retrieval.
  - **Dense:** `BAAI/bge-base-en-v1.5` + local FAISS **HNSW** (`hnsw`, with `ivf`/`flat` also supported).

## Atomic Action Space (0–8)

Defined in [src/agent/actions.py](src/agent/actions.py):

| ID | Mnemonic | Description | Worker / Backend |
| :--- | :--- | :--- | :--- |
| **0** | `GEN_SLM` | Answer main query or active subquery (cheap) | SLM |
| **1** | `GEN_LLM` | Answer main query or active subquery (heavy) | LLM |
| **2** | `RET_KEY` | Keyword search (BM25) | SLM query + Lucene / BM25 |
| **3** | `RET_VEC` | Vector search (dense embeddings) | LLM query + FAISS HNSW |
| **4** | `RSN_SLM` | Short-term tactical reasoning pass | SLM |
| **5** | `RSN_LLM` | Long-term strategic reasoning pass | LLM |
| **6** | `DEC_LLM` | Decompose query into independent sub-tasks | LLM |
| **7** | `DEC_RSN` | Deep reasoning trace + decomposition | LLM |
| **8** | `FAIL` | Abort / declare unsolvable | N/A |

## Prerequisites & Setup

1. **Python 3.10+** and a CUDA-capable GPU for dense indexing, SFT, and GRPO training.
2. **Java 21 JDK** (required by `pyserini` for Lucene indexing and search).
3. **Ollama** ([https://ollama.com](https://ollama.com)) running locally to serve worker models.
4. **Python dependencies:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

5. **Environment variables** (in `~/.env` or exported in your shell):

```dotenv
DIRECTOR_MODEL=Qwen/Qwen2.5-3B-Instruct
LLM_MODEL=qwen2.5:32b
SLM_MODEL=qwen2.5:3b
HF_TOKEN=<your_huggingface_token>
WANDB_API_KEY=<optional_wandb_key>
```

Pull your configured Ollama worker models while `ollama serve` is running:

```bash
ollama pull "$LLM_MODEL"
ollama pull "$SLM_MODEL"
```

## End-to-End Pipeline

All commands assume the repository root as the working directory.

### 00. Build Retrieval Corpora

```bash
python scripts/00_build_corpus.py --corpus-type fullwiki
python scripts/00_build_corpus.py --corpus-type squad_wiki
```

Outputs `data/meta/fullwiki_corpus.pkl` and `data/meta/squad_wiki_corpus.pkl`.

### 01a. Build Sparse Index (Lucene)

```bash
python scripts/01a_build_sparse_index.py --corpus-type fullwiki
```

Outputs `data/indices/fullwiki_index/`. (SQuAD/NQ use Pyserini's prebuilt `wikipedia-dpr` sparse index.)

### 01b. Build Dense Indices (FAISS HNSW)

```bash
python scripts/01b_build_dense_index.py --corpus-type fullwiki --index-type hnsw
python scripts/01b_build_dense_index.py --corpus-type squad_wiki --index-type hnsw
```

Outputs `data/meta/retriever_dense_{corpus_type}_hnsw.faiss`.

### 01c. Calibrate Action Energy Costs (CodeCarbon)

```bash
python scripts/01c_calibrate.py --datasets hotpot squad nq --iterations 10 --warmup 2 --index-type hnsw
```

Profiles per-action, per-dataset energy (Joules), latency (s), and effective power (W) over live Lucene + FAISS HNSW + Ollama workers, writes `data/meta/cost_table.json` (automatically loaded by `src/env/cost_table.py`), and prints suggested `--joule_lambda` sweep bounds.

### 02. Generate Oracle SFT Trajectories *(Optional — skipped for GRPO-Zero)*

```bash
python scripts/02_generate.py --limit 500 --seed 42
```

Runs `WaterfallOracle` (including single-hop and multi-hop IRCoT routes) over HotpotQA distractor examples and writes golden trajectories to `data/trajectories/run_<timestamp>/gold_trajectories.jsonl`. Skip Steps `02`–`04` if training directly from the base model via GRPO-Zero (`scripts/05b_train_grpo_zero.py`).

### 03. Train SFT Warm-Start Policy *(Optional — skipped for GRPO-Zero)*

```bash
python scripts/03_train_sft.py --latest-run-only
```

Fine-tunes LoRA adapters on `DIRECTOR_MODEL` (`Qwen/Qwen2.5-3B-Instruct`) with truncation-guarded completion-only loss masking on the final `Action:` decision token and saves to `models/green-rag-sft-v1`. Comparing SFT+GRPO against GRPO-Zero serves as a controlled ablation on imitation warm-starting.

### 04. Smoke-Test the SFT Loop *(Optional — SFT path only)*

```bash
python scripts/04_test_loop.py
```

Runs greedy multi-step episodes on HotpotQA validation (`fullwiki`) and writes traces to `data/post_sft_tests/`.

### 05. Train GRPO Policy (Bellman Causal Dr. GRPO)

Both **SFT warm-started GRPO** and **SFT-free GRPO-Zero** (directly from base `Qwen/Qwen2.5-3B-Instruct`) are supported, and **trajectory forcing is optional** in both modes:

- **Trajectory sampling modes (both first-class):**
  - `--no-force-trajectory` *(default in `05_train_grpo.py` and `05b_train_grpo_zero.py`)*: pure organic 4-rollout sampling with symmetric Dr. GRPO advantages and zero forced actions.
  - `--force-trajectory` *(optional exploration aid)*: forces rollout `g=0` to open with `ACTION_DEC_LLM` at $t=0$ (included in the advantage baseline only when it outperforms organic rollouts) to help explore multi-hop decomposition.

#### Path A — GRPO-Zero (No SFT Warm-Start, Directly from Base `Qwen/Qwen2.5-3B-Instruct`)

```bash
python scripts/05b_train_grpo_zero.py \
  --run_name thrifty-rag-grpo-zero \
  --output_dir models/thrifty-rag-grpo-zero \
  --datasets hotpot \
  --joule_lambda 7.0e-6 \
  --learning_rate 1.5e-6 \
  --kl_coef 0.0015 \
  --gradient_accum 8 \
  --total_steps 1000 \
  --save_steps 500,750,1000 \
  --no-force-trajectory \
  --seed 42
```

*(Convenience wrapper with TensorBoard logging: `bash scripts/run_grpo_from_base.sh`.)*

#### Path B — 2-Stage Curriculum with Optional SFT Warm-Start (`scripts/05_train_grpo.py`)

**Stage 1 (HotpotQA Multi-Hop Mastery — swap `--force-trajectory` to `--no-force-trajectory` for pure organic exploration):**

```bash
python scripts/05_train_grpo.py \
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
  --seed 42
```

**Stage 2 (Mixed-Dataset Transfer & Thrifty Calibration — pure organic sampling):**

```bash
python scripts/05_train_grpo.py \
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
  --seed 42
```

- Shared defaults: 12-update warmup to peak `1.5e-6` with cosine decay to `5.0e-7` (~`1.0e-6` midpoint), unmasked 9-action space (`--no-action-mask`), zero-gradient batch compensation, and automatic per-dataset corpus routing (`hotpot -> fullwiki`, `squad/nq -> squad_wiki`).
- Optional exploration / stabilization flags (`RESEARCH_PLAN.md` Section 3): `--force-trajectory` / `--no-force-trajectory`, `--use-action-mask` / `--no-action-mask`.
- Ablation flags (`RESEARCH_PLAN.md` Section 2): `--uniform-returns`, `--no-kl-decoupling`.

### 06. Evaluate Checkpoints & Baselines

```bash
python scripts/06_eval_checkpoints.py \
  --datasets hotpot squad nq \
  --num_samples 200 \
  --seed 42 \
  --output_json results/eval_thrifty_rag.json \
  --checkpoints models/thrifty-rag-grpo-clean/step_500 models/thrifty-rag-grpo-clean/step_1000
```

Profiles all static pipelines (`Direct SLM`, `Direct LLM`, `[2->0]`, `[2->1]`, `[3->1]`, `IRCoT [2->4->3->1]`, `Fixed Decompose`), `Heuristic Cascade`, post-hoc `Offline Optimal (Waterfall Oracle)`, SFT, and GRPO checkpoints with live CodeCarbon telemetry (preceded by an automatic cold-start warm-up pass). Use `--offset 200 --num_samples 500` for disjoint held-out test reporting, or `--offline-energy` for fast dry runs.

### HPC (Slurm + Apptainer)

Slurm wrappers matching the numbered pipeline live in `hpc/` (`hpc/run_all.sh` chains `00` through `06` across both `fullwiki` and `squad_wiki` with HNSW indices). Run `bash scripts/init_workplace.sh` once to scaffold `~/.env`, pull Ollama, and submit `hpc/setup_env.sbatch`.

## Repository Structure

```text
├── src/
│   ├── agent/          # Action IDs (0-8), state prompt formatting, Ollama workers
│   ├── data/           # Dataset streamers (HotpotQA, SQuAD, NQ, MuSiQue, 2Wiki) & MixedStreamer
│   ├── env/            # GreenState, GreenEngine/MultiCorpusEngine, retrievers, calibrated cost table
│   ├── oracle/         # SoftJudge (multi-ref), EnergyCalibrator (HNSW+CodeCarbon), WaterfallOracle
│   └── train/          # SFT trajectory dataset loader
├── scripts/            # Numbered end-to-end pipeline (00_build_corpus .. 06_eval_checkpoints)
├── hpc/                # Slurm + Apptainer job scripts
├── tests/              # Unit tests for core pipeline components
├── grpo_sweep.yaml     # W&B sweep configuration for 05_train_grpo.py
├── RESEARCH_PLAN.md    # Thrifty RAG research plan & experimental protocol
├── requirements.txt    # Python dependencies
└── README.md
```

## License

MIT
