# GreenRAG / CostAware-RAG: Idea, Experimental Plan & Expected Results

## 1. The Idea

### Motivation
Standard Retrieval-Augmented Generation (RAG) pipelines apply a fixed, one-size-fits-all execution strategy to every query—typically invoking dense vector retrieval and a Large Language Model (LLM) regardless of query complexity. This wastes substantial compute and energy (measured in Joules) on simple or parametric queries, while still failing on complex multi-hop questions that require structured decomposition or iterative search.

### Core Concept
**GreenRAG (CostAware-RAG)** frames RAG execution as a **sequential decision-making problem** controlled by a lightweight, energy-aware discrete policy router (**Director**). Rather than executing a static pipeline, the Director dynamically chooses the cheapest sequence of atomic retrieval, reasoning, decomposition, and generation actions needed to answer each query accurately.

- **Policy Router (Director):** `Qwen/Qwen2.5-3B-Instruct` with LoRA adapters, outputting a single discrete action token (`0`–`8`) conditioned on the current `GreenState` (query, active subqueries, retrieved evidence, reasoning trace, and step history).
- **Heterogeneous Worker & Retriever Pool:**
  - **Worker S (SLM):** Cheap local model (e.g., `Llama-3.2-1B-Instruct` / `qwen2.5:3b` via Ollama) for low-cost generation, keyword query formulation, and tactical reasoning.
  - **Worker L (LLM):** Heavy model (e.g., `llama3:8b` or 32B-class via Ollama) for complex generation, dense query formulation, strategic reasoning, and multi-hop decomposition.
  - **Sparse Retrieval (`RET_KEY`):** Low-energy BM25 / Pyserini Lucene search (~256–342 J).
  - **Dense Retrieval (`RET_VEC`):** High-energy `BAAI/bge-base-en-v1.5` + FAISS HNSW search (~1,321–2,379 J).

### Atomic Action Space (0–8)

| ID | Action | Role | Backend |
| :--- | :--- | :--- | :--- |
| **0** | `GEN_SLM` | Answer main query or active subquery (cheap) | SLM |
| **1** | `GEN_LLM` | Answer main query or active subquery (heavy) | LLM |
| **2** | `RET_KEY` | Keyword search (BM25) | SLM query + Lucene |
| **3** | `RET_VEC` | Dense vector search | LLM query + FAISS |
| **4** | `RSN_SLM` | Short-term tactical reasoning | SLM |
| **5** | `RSN_LLM` | Long-term strategic reasoning | LLM |
| **6** | `DEC_LLM` | Decompose query into sub-tasks | LLM |
| **7** | `DEC_RSN` | Deep reasoning trace + decomposition | LLM |
| **8** | `FAIL` | Abort / declare failure | N/A |

### Training Paradigm: SFT Warm-Start + Bellman Causal Dr. GRPO
1. **Oracle SFT Warm-Start:** A `WaterfallOracle` generates energy-ordered golden trajectories on HotpotQA. The Director is fine-tuned with completion-only loss masking on the `Action:` decision token to establish a valid routing prior.
2. **Bellman Causal Return-to-Go ($G_{i,t}$) & Depth-Aligned Dr. GRPO:**
   - Standard trajectory-level GRPO broadcasts a single return $G_{i,0}$ to every step, allowing redundant retrieval loops (e.g., `RET_KEY -> RET_KEY -> RET_KEY -> RET_KEY -> GEN_LLM`) to ride the coattails of a correct final answer.
   - GreenRAG replaces uniform returns with **causal return-to-go** for solved rollouts:
     $$G_{i,t} = 1.0 - \lambda_J \sum_{k=t}^{T_i - 1} J_{i,k}$$
     stripping out sunk energy $J_{<t}$ spent prior to step $t$, while retaining flat terminal penalties (`-0.10` / `-0.25`) on failures and timeouts to prevent "cowardice collapse" (prematurely guessing with `GEN_SLM` to avoid energy taxes).
   - **Depth-Aligned Baselines:** At each depth $t$, advantages $A_{i,t} = G_{i,t} - \bar{G}_t$ are computed across peers still active at step $t$ plus peers already absorbed into a solved terminal state ($G^{\text{abs}} = 1.0$), directly contrasting early stopping against additional retrieval/reasoning steps.

---

## 2. Experimental Plan

### Datasets & Benchmarks
- **Multi-Hop QA:** HotpotQA (`fullwiki` retrieval corpus) — tests iterative retrieval, reasoning, and decomposition.
- **Single-Hop QA:** SQuAD and Natural Questions (NQ) (`wikipedia-dpr` sparse / `squad_wiki` dense) — tests single-hop escalation suppression (avoiding unnecessary decomposition or dense search).
- **Energy Accounting:** Per-action hardware energy (Joules) using offline calibrated Table III costs (`src/env/cost_table.py`), with optional live CodeCarbon calibration (`scripts/01c_calibrate.py`).

### Baselines & Ablations
1. **Static Baselines:** Fixed pipelines (e.g., always `GEN_SLM`, always `RET_KEY -> GEN_SLM`, always `RET_VEC -> GEN_LLM`, always `DEC_LLM` + retrieval + `GEN_LLM`).
2. **SFT Warm-Start (`models/green-rag-sft-v1`):** Supervised policy trained on `WaterfallOracle` trajectories without RL optimization.
3. **Uniform-Return GRPO (v9/v10):** Trajectory-level return $G_{i,0}$ broadcast to all steps (baseline for credit-assignment ablation).
4. **Causal Return-to-Go Dr. GRPO (v11/v12):** Step-level causal $G_{i,t}$ with depth-aligned baselines.

### Execution Stages

#### Stage 0: Infrastructure & SFT Warm-Start
- Build `fullwiki` and `squad_wiki` corpora (`00_build_corpus.py`), Lucene sparse indices (`01a_build_sparse_index.py`), and FAISS HNSW dense indices (`01b_build_dense_index.py`).
- Generate golden trajectories (`02_generate.py`) and train the SFT router (`03_train_sft.py`), verifying multi-step execution via `04_test_loop.py`.

#### Stage 1: Multi-Hop Causal Credit Assignment (HotpotQA)
- Train from SFT on `hotpot` with Bellman causal return-to-go ($G_{i,t}$) and depth-aligned Dr. GRPO (`05_train_grpo.py`).
- Compare learning rates (`2.0e-6` vs. `5.0e-6`) with `gradient_accum=8` and `kl_coef=0.01` to isolate the impact of causal $G_{i,t}$ over uniform $G_{i,0}$.

#### Stage 2: Mixed-Dataset Transfer & Trust-Region Recalibration
- Resume from top Stage 1 checkpoints on an equal mixture of `--datasets hotpot,squad,nq` with organic 4-rollout sampling (`--no-force-trajectory`).
- Apply stabilized optimizer/trust-region controls:
  - Peak `--learning_rate 1.0e-6` with 40-step linear warmup (`LambdaLR`).
  - `--kl_coef 0.0015` (with `0.001` as a secondary KL sensitivity sweep).
  - Tighter PPO clipping (`CLIP_EPS = 0.1`), `--gradient_accum 8` (64 trajectories/step), and gradient norm clipping (`max_norm=0.5`).

#### Stage 3: Pareto Frontier Sweep ($\lambda_J$)
- Sweep `--joule_lambda` across orders of magnitude (e.g., `7.0e-7`, `2.0e-6`, `5.0e-6`, `2.0e-5`, `5.0e-5`) to trace the full accuracy–energy Pareto frontier and identify the optimal knee point.

#### Stage 4: Standardized Cross-Dataset Evaluation
- Run `scripts/06_eval_checkpoints.py` on deterministic validation splits ($N=200$, `seed=42`) across `hotpot`, `squad`, and `nq`.
- Log:
  - **Accuracy** (SoftJudge / EM / F1)
  - **Energy** (mean & median Joules per query)
  - **Efficiency** (average steps per trajectory, action distribution)
  - **Behavioral Diagnostics** (single-hop vs. multi-hop action stratification, abstention rate, and rescue rate over cheap baselines)

---

## 3. Expected Results

1. **Pareto Dominance Over Static Pipelines & SFT:**
   - The GreenRAG RL policy is expected to strictly dominate static RAG baselines and the SFT warm-start on the Accuracy vs. Joules Pareto frontier—matching or exceeding heavy LLM/dense-retrieval accuracy while reducing mean energy consumption by avoiding unnecessary heavy actions.
   - On HotpotQA, causal return-to-go (v11/v12) is expected to outperform the uniform-return v9 Pareto knee (`50.5%` accuracy @ `1,939.5 J`, `5.37` avg steps), sustaining `~58–65%` accuracy with shorter, cleaner trajectories.

2. **Elimination of Redundant Retrieval Loops:**
   - By removing sunk-cost variance ($J_{<t}$) and comparing active trajectories against solved peers at depth $t$, Bellman causal $G_{i,t}$ should suppress repetitive `RET_KEY -> RET_KEY -> ...` loops and reduce average steps per episode without hurting multi-hop recall.

3. **Adaptive Query-Difficulty Routing (Cross-Dataset Generalization):**
   - After mixed-dataset training (`hotpot,squad,nq`), the Director should exhibit clear **task-stratified routing**:
     - **Single-hop queries (SQuAD, NQ):** High usage of `GEN_SLM` and `RET_KEY -> GEN_SLM`, with strong suppression of `DEC_LLM`, `DEC_RSN`, and `RET_VEC`.
     - **Multi-hop queries (HotpotQA):** Selective invocation of `DEC_LLM` / `DEC_RSN`, `RET_VEC`, and `GEN_LLM` only when sparse retrieval or SLM reasoning is insufficient.

4. **Stable, Controllable Trade-Off Curve:**
   - Varying $\lambda_J$ should smoothly shift the policy along the accuracy–energy frontier without triggering either **policy paralysis** (over-regularized KL) or **cowardice collapse** (100% immediate `GEN_SLM` guessing).
