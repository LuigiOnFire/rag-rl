# GreenRAG / CostAware-RAG

**Goal:** Train an energy-aware Retrieval-Augmented Generation (RAG) routing agent using Supervised Fine-Tuning (SFT) and Group Relative Policy Optimization (GRPO) to maximize answer accuracy while minimizing energy consumption (Joules).

The agent acts as a discrete policy router over an environment composed of Small Language Model (SLM) workers, Large Language Model (LLM) workers, sparse BM25 retrieval (Pyserini/Lucene), and dense vector retrieval (FAISS HNSW/IVF/Flat with `BAAI/bge-base-en-v1.5`).

## Architecture & Model Stack

- **Policy Router (Director):** `Qwen/Qwen2.5-3B-Instruct` with LoRA adapters trained via SFT and GRPO (overridable via `SLM_MODEL`).
- **Worker S (Small):** Served via Ollama (`SLM_MODEL`, default `hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:latest` or `qwen2.5:3b`). Used for cheap generation, keyword query formulation, and tactical reasoning.
- **Worker L (Large):** Served via Ollama (`LLM_MODEL`, default `llama3:8b` or a 32B-class model). Used for heavy generation, dense query formulation, strategic reasoning, and multi-hop decomposition.
- **Retriever:**
  - **Sparse:** Pyserini `LuceneSearcher` (`fullwiki_index` for HotpotQA; prebuilt `wikipedia-dpr` for SQuAD/NQ) and `BM25Okapi` for distractor-mode ephemeral retrieval.
  - **Dense:** `BAAI/bge-base-en-v1.5` + FAISS (`hnsw`, `ivf`, or `flat`).

## Atomic Action Space (0–8)

Defined in [src/agent/actions.py](src/agent/actions.py):

| ID | Mnemonic | Description | Worker / Backend |
| :--- | :--- | :--- | :--- |
| **0** | `GEN_SLM` | Answer main query or active subquery (cheap) | SLM |
| **1** | `GEN_LLM` | Answer main query or active subquery (heavy) | LLM |
| **2** | `RET_KEY` | Keyword search (BM25) | SLM query + Lucene / BM25 |
| **3** | `RET_VEC` | Vector search (dense embeddings) | LLM query + FAISS |
| **4** | `RSN_SLM` | Short-term tactical reasoning pass | SLM |
| **5** | `RSN_LLM` | Long-term strategic reasoning pass | LLM |
| **6** | `DEC_LLM` | Decompose query into independent sub-tasks | LLM |
| **7** | `DEC_RSN` | Deep reasoning trace + decomposition | LLM |
| **8** | `FAIL` | Abort / declare failure | N/A |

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

5. **Environment variables** (e.g. in `~/.env` or exported in your shell):

```dotenv
LLM_MODEL=llama3:8b
SLM_MODEL=qwen2.5:3b
HF_TOKEN=<your_huggingface_token>
WANDB_API_KEY=<optional_wandb_key>
```

Pull your configured Ollama models while `ollama serve` is running:

```bash
ollama pull "$LLM_MODEL"
ollama pull "$SLM_MODEL"
```

## End-to-End Pipeline

All commands assume the repository root as the working directory.

### 00. Build Retrieval Corpus

```bash
python scripts/00_build_corpus.py --corpus-type fullwiki
# Optional: for SQuAD / Natural Questions evaluation
python scripts/00_build_corpus.py --corpus-type squad_wiki
```

Outputs `data/meta/{corpus_type}_corpus.pkl`.

### 01a. Build Sparse Index (Lucene)

```bash
python scripts/01a_build_sparse_index.py --corpus-type fullwiki
```

Outputs `data/indices/fullwiki_index/`. (SQuAD/NQ use Pyserini's prebuilt `wikipedia-dpr` sparse index.)

### 01b. Build Dense Index (FAISS)

```bash
python scripts/01b_build_dense_index.py --corpus-type fullwiki --index-type hnsw
# Optional: for SQuAD / NQ
python scripts/01b_build_dense_index.py --corpus-type squad_wiki --index-type hnsw
```

Outputs `data/meta/retriever_dense_{corpus_type}_hnsw.faiss`.

### 01c. Calibrate Action Energy Costs (Optional)

```bash
python scripts/01c_calibrate.py
```

Measures per-action energy via CodeCarbon and saves `data/meta/cost_table.json`. Offline Table III costs in `src/env/cost_table.py` are used by default during GRPO training and as a fallback.

### 02. Generate Oracle SFT Trajectories

```bash
python scripts/02_generate.py
```

Runs `WaterfallOracle` over HotpotQA distractor examples and writes golden trajectories to `data/trajectories/run_<timestamp>/gold_trajectories.jsonl`.

### 03. Train SFT Warm-Start Policy

```bash
python scripts/03_train_sft.py
```

Fine-tunes LoRA adapters on `Qwen/Qwen2.5-3B-Instruct` with completion-only loss masking on the final `Action:` decision token and saves to `models/green-rag-sft-v1`.

### 04. Smoke-Test the SFT Loop

```bash
python scripts/04_test_loop.py
```

Runs greedy multi-step episodes on HotpotQA and writes traces to `data/post_sft_tests/`.

### 05. Train GRPO Policy (Bellman Causal Return-to-Go)

```bash
python scripts/05_train_grpo.py \
  --run_name greenrag-grpo-v12 \
  --output_dir models/greenrag-grpo-v12 \
  --datasets hotpot,squad,nq \
  --joule_lambda 2.0e-5 \
  --learning_rate 1.0e-6 \
  --kl_coef 0.0015 \
  --gradient_accum 8 \
  --no-force-trajectory
```

Pass `--no_wandb` for offline local runs. For W&B hyperparameter sweeps, see `grpo_sweep.yaml` and `hpc/init_grpo_sweep.sh`.

### 06. Evaluate Checkpoints & Baselines

```bash
python scripts/06_eval_checkpoints.py \
  --datasets hotpot squad nq \
  --num_samples 200 \
  --seed 42 \
  --offline-energy \
  --output_json results/eval_summary.json \
  --checkpoints models/greenrag-grpo-v12/step_500
```

Omit `--checkpoints` (or pass `--skip_sft` / `--skip_baselines`) to evaluate only baselines or SFT.

### HPC (Slurm + Apptainer)

Slurm wrappers matching the numbered pipeline live in `hpc/` (`hpc/run_all.sh` chains `00` through `05`, and `hpc/run_06_eval_checkpoints.sbatch` runs checkpoint evaluation). Update the container image, partition, and cache paths in `hpc/*.sbatch` for your cluster.

## Repository Structure

```text
├── src/
│   ├── agent/          # Action IDs (0-8), state prompt formatting, Ollama workers
│   ├── data/           # Dataset streamers (HotpotQA, SQuAD, NQ, MuSiQue, 2Wiki) & MixedStreamer
│   ├── env/            # GreenState, GreenEngine, GlobalRetriever/EphemeralRetriever, offline cost table
│   ├── oracle/         # SoftJudge, EnergyCalibrator, OracleSearch & WaterfallOracle
│   └── train/          # SFT trajectory dataset loader
├── scripts/            # Numbered end-to-end pipeline (00_build_corpus .. 06_eval_checkpoints)
├── hpc/                # Slurm + Apptainer job scripts
├── tests/              # Unit tests for core pipeline components
├── grpo_sweep.yaml     # W&B sweep configuration for 05_train_grpo.py
├── requirements.txt    # Python dependencies
└── README.md
```

## License

MIT
