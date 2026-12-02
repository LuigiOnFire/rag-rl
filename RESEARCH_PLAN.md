# Thrifty RAG: Research Plan, Experimental Design & Expected Results

> **Naming Note:** The canonical project and paper name is **Thrifty RAG** (replacing the legacy working name *GreenRAG*). Legacy class/file identifiers such as `GreenState`, `GreenEngine`, and `05_train_grpo.py` may still appear in the repository during codebase cleanup.

---

## 1. The Idea

### Motivation
Standard Retrieval-Augmented Generation (RAG) pipelines apply a fixed, one-size-fits-all execution strategy to every query—typically invoking dense vector retrieval and a large language model (LLM) regardless of query complexity. Existing adaptive RAG frameworks optimize abstract software proxies (such as hop counts, token volumes, or retrieval counts) that obscure actual physical hardware cost. This wastes substantial energy (measured in Joules) on simple or parametric queries while still failing on complex multi-hop questions that require structured decomposition or iterative search.

### Core Concept
**Thrifty RAG** frames RAG execution as a **sequential decision-making problem** controlled by a lightweight, hardware-energy-aware discrete policy router (**Director**). Rather than executing a static pipeline, the Director dynamically selects the lowest-energy sequence of atomic retrieval, reasoning, decomposition, and generation actions needed to answer each query accurately.

- **Policy Router (Director):** `Qwen/Qwen2.5-3B-Instruct` with LoRA adapters (BF16), outputting a single discrete action token (`0`–`8`) conditioned on the current state (query, active subqueries, retrieved evidence, reasoning trace, and step history).
- **Heterogeneous Worker & Retriever Pool (Qwen2.5 Family):**
  - **Worker S (SLM):** `qwen2.5:3b` (served via Ollama) for low-cost answer generation, keyword query formulation, and tactical reasoning.
  - **Worker L (LLM):** `qwen2.5:32b` (served via Ollama) for complex synthesis, dense query formulation, strategic reasoning, and multi-hop decomposition.
  - **Sparse Retrieval (`RET_KEY`):** Low-energy BM25 / Pyserini Apache Lucene search over local indices.
  - **Dense Retrieval (`RET_VEC`):** `BAAI/bge-base-en-v1.5` query encoding + local **FAISS HNSW** approximate nearest-neighbor search.

> **⚠️ Prerequisite — Cost Table Recalibration (`src/env/cost_table.py`):**
> RL training uses an offline per-action, per-dataset Joule lookup table to eliminate live CodeCarbon polling overhead during parallel rollouts. Legacy fallback constants were profiled on CPU `IndexFlatIP` (where `RET_VEC` cost ~1,321–2,379 J). Because the active stack uses **Qwen2.5-3B / Qwen2.5-32B** with **local FAISS HNSW**, `scripts/01c_calibrate.py` **must be run with CodeCarbon** before final RL sweeps to populate `data/meta/cost_table.json` with accurate per-dataset HNSW Joule tables (and verify the $\lambda_J$ sweep bounds).

### Atomic Action Space (0–8)

| ID | Action | Role | Backend |
| :--- | :--- | :--- | :--- |
| **0** | `GEN_SLM` | Answer main query or active subquery (cheap) | SLM (`qwen2.5:3b`) |
| **1** | `GEN_LLM` | Answer main query or active subquery (heavy) | LLM (`qwen2.5:32b`) |
| **2** | `RET_KEY` | Keyword search (BM25) | SLM (`qwen2.5:3b`) query + Lucene |
| **3** | `RET_VEC` | Dense vector search | LLM (`qwen2.5:32b`) query + FAISS HNSW |
| **4** | `RSN_SLM` | Short-term tactical reasoning | SLM (`qwen2.5:3b`) |
| **5** | `RSN_LLM` | Long-term strategic reasoning | LLM (`qwen2.5:32b`) |
| **6** | `DEC_LLM` | Decompose query into sub-tasks | LLM (`qwen2.5:32b`) |
| **7** | `DEC_RSN` | Deep reasoning trace + decomposition | LLM (`qwen2.5:32b`) |
| **8** | `FAIL` | Abort / declare unsolvable | N/A |

### Training Paradigm: Optional SFT Warm-Start + Bellman Causal Dr. GRPO
1. **Optional Oracle SFT Warm-Start (`02_generate.py` → `03_train_sft.py`) vs. GRPO-Zero (`05b_train_grpo_zero.py`):**
   - The SFT phase is **strictly optional** and serves as an explicit experimental ablation axis.
   - **SFT-Free / GRPO-Zero Path (`05b_train_grpo_zero.py`):** Launches Bellman Causal Dr. GRPO directly from the base `Qwen/Qwen2.5-3B-Instruct` model with zero oracle demonstrations—supporting an open-ended RL discovery regime without imitation priors.
   - **Optional SFT Warm-Start Path (`02_generate.py` → `03_train_sft.py` → `05_train_grpo.py`):** A `WaterfallOracle` profiles cost-ordered candidate trajectories (including single-hop and multi-hop IRCoT routes) and retains the cheapest correct path per query; completion-only SFT on the `Action:` decision token provides a warm-started routing prior for RL. Comparing both paths directly quantifies whether SFT helps or constrains final Pareto performance.
2. **Bellman Causal Return-to-Go ($G_{i,t}$) & Depth-Aligned Dr. GRPO:**
   - Standard trajectory-level GRPO broadcasts a single return $G_{i,0}$ to every step, allowing redundant retrieval loops (`RET_KEY -> RET_KEY -> ... -> GEN_LLM`) to ride the coattails of a correct final answer while injecting sunk-cost variance ($J_{<t}$) into late-step gradients.
   - Thrifty RAG replaces uniform returns with **causal return-to-go** for solved rollouts:
     $$G_{i,t} = 1.0 - \lambda_J \sum_{k=t}^{T_i - 1} J_{i,k}$$
     stripping out sunk energy $J_{<t}$ incurred prior to step $t$, while retaining flat terminal penalties (`-0.10` for wrong answers, `-0.25` for timeouts) on failed rollouts to prevent "cowardice collapse" (prematurely guessing with `GEN_SLM` to dodge energy costs).
   - **Depth-Aligned Baselines:** At each depth $t$, mean-centered Dr. GRPO advantages $A_{i,t} = G_{i,t} - \bar{G}_t$ (without standard-deviation division distortion) are computed across peers still active at step $t$ plus peers already absorbed into a solved terminal state ($G^{\text{abs}} = 1.0$), directly contrasting early exit against additional retrieval or reasoning steps.
   - **Conditional KL Decoupling:** Inside `grpo_loss`, `effective_kl_coef` is set to `0.0` on all-pass rollout groups so the reference KL tether does not outbid the marginal energy-savings gradient when multiple paths solve the same query.
   - **Optional Trajectory Forcing (`--no-force-trajectory` vs. `--force-trajectory`):** Both pure organic 4-rollout sampling (`--no-force-trajectory`, the script default) and optional `g=0` decomposition exploration (`--force-trajectory`) are supported and treated as an explicit experimental toggle / ablation axis.

---

## 2. Experimental Plan

### Datasets & Retrieval Corpora
- **Multi-Hop QA:** **HotpotQA** (`fullwiki` corpus — local Lucene BM25 + local FAISS HNSW). Tests iterative retrieval, reasoning, and multi-hop decomposition.
- **Single-Hop QA:** **SQuAD v1.1** and **Natural Questions (NQ)** (`dpr_wiki` corpus, currently aliased as `squad_wiki` in parts of the repo — local Lucene BM25 + local FAISS HNSW). Tests single-hop escalation suppression.
- **Energy Accounting:**
  - *Training:* Offline calibrated per-action, per-dataset Joule table (`data/meta/cost_table.json` loaded by `src/env/cost_table.py`, freshly calibrated on Qwen2.5-3B/32B + HNSW via `01c_calibrate.py`).
  - *Evaluation & Baselines:* Live hardware energy profiling via **CodeCarbon** (NVML GPU power + host CPU/DRAM TDP modeling), explicitly scoped to sequential (`batch_size = 1`) execution, with a warm-up query prior to telemetry capture to prevent cold-start index loading spikes from skewing Query 0.

### Baselines & CodeCarbon Reproduction Plan
All baselines below must be executed and profiled with **CodeCarbon** on the exact same hardware node, corpus indices (local Lucene + FAISS HNSW), and evaluation splits to obtain apples-to-apples **Accuracy (Judge / EM / F1)**, **Mean & Median Joules**, **Latency (s)**, and **Effective Power (W = J/s)**.

| Category | Baseline | Mechanism / Configuration | Expected Energy Profile | CodeCarbon Reproduction Protocol |
| :--- | :--- | :--- | :--- | :--- |
| **Static Pipelines** | **Direct SLM (`[0]`)** | Parametric generation only (`qwen2.5:3b`) | Lowest floor (~480–500 J) | Run via `GreenEngine` with live CodeCarbon; sets zero-retrieval lower bound. |
| **Static Pipelines** | **Direct LLM (`[1]`)** | Parametric generation only (`qwen2.5:32b`) | Low (~600–630 J) | Run via `GreenEngine`; isolates LLM parametric cost vs. SLM. |
| **Static Pipelines** | **Sparse Single-Hop (`[2→0]`, `[2→1]`)** | Single Lucene BM25 lookup + SLM or LLM synthesis | Low–Moderate (~1.0–1.6 kJ) | Run via `GreenEngine`; primary cheap-RAG Pareto anchor. |
| **Static Pipelines** | **Dense Single-Hop (`[3→1]`)** | Single FAISS HNSW lookup + LLM synthesis | Moderate (~1.5–1.6 kJ) | Run via `GreenEngine`; standard Naive RAG baseline. |
| **Static Pipelines** | **Iterative Multi-Hop (IRCoT-style)** | Interleaved retrieval + reasoning + synthesis | Moderate–High (~2.7–2.9 kJ) | Execute fixed multi-step reasoning trajectory (`[2→4→3→1]` / IRCoT loop) under CodeCarbon. |
| **Static Pipelines** | **Fixed Decompose (`[6→...]`)** | Always decompose + subquery retrieval/reasoning + LLM synthesis | Highest ceiling (~13 kJ) | Run via `GreenEngine`; upper energy bound for always-on agentic RAG. |
| **Heuristic / Oracle** | **Heuristic Cascade** | Cheap `[2→1]` first; escalate to decomposition only on abstention/uncertainty | Low–Moderate | Run via `06_eval_checkpoints.py` under CodeCarbon; tests simple non-learned routing. |
| **Heuristic / Oracle** | **Offline Optimal (Waterfall Oracle)** | Post-hoc cheapest correct trajectory per query | Theoretical Pareto frontier | Computed from per-query CodeCarbon telemetry across candidate static routes; quantifies misrouting waste. |
| **Literature Baselines** | **Adaptive-RAG** *(Jeong et al., 2024)* | Pre-execution query-complexity classifier routing to *No Retrieval*, *Single-Hop*, or *Multi-Hop* | Moderate (classifier + routed pipeline) | Reproduce classifier + 3-tier execution over local Lucene/HNSW + Qwen2.5 workers; wrap full end-to-end call (including classifier inference) in CodeCarbon. |
| **Literature Baselines** | **Self-RAG** *(Asai et al., ICLR 2024)* | Self-reflective token generation gating retrieval, passage critique, and support verification | Moderate–High (reflection token overhead) | Run official Self-RAG checkpoint (or Qwen2.5-adapted reflection loop) over local HNSW index; log total GPU+CPU Joules via CodeCarbon. |
| **Literature Baselines** | **CRAG** *(Yan et al., 2024)* | Lightweight retrieval evaluator scoring fetched docs and triggering corrective re-retrieval/refinement | Moderate–High (evaluator + corrective hops) | Instrument retrieval + relevance grader + corrective retrieval + generation end-to-end with CodeCarbon. |
| **Literature Baselines** | **DeepRAG** *(Guan et al., ICLR 2026)* | MDP-based sub-query decomposition with binary retrieve-vs-parametric gating per sub-query | High (multi-turn decomposition) | Reproduce DeepRAG decomposition + atomic retrieval gating over local HNSW + Qwen2.5; wrap full loop in CodeCarbon. |
| **Literature Baselines** | **RAGRouter** *(NeurIPS 2025)* | Document-aware contrastive router selecting among RAG-augmented LLMs | Low–Moderate (routing + single-tier LLM) | Optional comparison if multi-model routing over retrieved docs is needed; instrument router + selected worker via CodeCarbon. |
| **Internal Ablations** | **SFT Warm-Start (`step_0`)** | Supervised router trained on `WaterfallOracle` paths (no RL; optional warm-start) | Low (~1.0–1.1 kJ) | Run via `06_eval_checkpoints.py` with CodeCarbon; isolates RL gain over imitation learning. |
| **Internal Ablations** | **GRPO-Zero (No SFT)** | Direct RL from base `Qwen/Qwen2.5-3B-Instruct` via `05b_train_grpo_zero.py` (skipping SFT entirely) | Variable | Isolates whether optional SFT warm-starting helps or constrains open-ended RL policy discovery. |
| **Internal Ablations** | **Organic vs. Forced Exploration** | Pure organic 4-rollout (`--no-force-trajectory`, default) vs. optional `g=0` decomposition forcing (`--force-trajectory`) | Variable | Quantifies whether optional root decomposition forcing improves multi-hop discovery or biases routing. |
| **Internal Ablations** | **Uniform-Return GRPO** | Trajectory return $G_{i,0}$ broadcast to all steps | Variable | Isolates benefit of Bellman causal return-to-go $G_{i,t}$ & depth-aligned baselines. |
| **Internal Ablations** | **No KL Decoupling** | Fixed `kl_coef` even on all-pass batches | Higher Joules | Isolates effect of conditional KL decoupling on energy pruning. |

> **Note on Calibrated Hardware Stack:** All active experiments and CodeCarbon profiles run on the **Qwen2.5 stack** (`Qwen/Qwen2.5-3B-Instruct` Director + `qwen2.5:3b` SLM + `qwen2.5:32b` LLM) with local Lucene + FAISS HNSW indices on NVIDIA L40S GPUs.

### Execution Stages

#### Stage 0: Infrastructure, HNSW Indexing & CodeCarbon Calibration
- Verify local `fullwiki` and `dpr_wiki` (`squad_wiki`) Lucene sparse indices and **FAISS HNSW** dense indices (`00_build_corpus.py`, `01a_build_sparse_index.py`, `01b_build_dense_index.py`).
- Run `01c_calibrate.py` with CodeCarbon across `hotpot`, `squad`, and `nq` on the **Qwen2.5-3B / Qwen2.5-32B + HNSW** stack to update `data/meta/cost_table.json`.
- Profile all Static, Heuristic, and Literature Baselines with CodeCarbon using the standardized evaluation harness.
- *(Optional SFT Warm-Start Path)* Generate golden trajectories (`02_generate.py`, including single-hop and multi-hop IRCoT routes) and train the SFT warm-start router (`03_train_sft.py`), verifying end-to-end loop integrity via `04_test_loop.py`. Skip these steps for **GRPO-Zero** runs (`05b_train_grpo_zero.py`).

#### Stage 1: 2-Stage Curriculum RL Training & Hyperparameter Calibration
- Train the Director via `05_train_grpo.py` (from optional SFT) or `05b_train_grpo_zero.py` (directly from base `Qwen/Qwen2.5-3B-Instruct`, no SFT) using Bellman causal return-to-go ($G_{i,t}$), depth-aligned Dr. GRPO baselines, conditional KL decoupling (`effective_kl_coef = 0.0` on all-pass batches), zero-gradient batch compensation, and stabilized trust-region controls (`CLIP_EPS = 0.1`, `max_norm = 0.5`, `gradient_accum = 8`, `kl_coef = 0.0015`, 12-update warmup to peak `1.5e-6` with cosine decay to `5.0e-7`).
- **Phase 1 (`hotpot`, steps `0→1000`):** Acquire multi-hop IRCoT and decomposition routing without single-hop dilution. Supports both **pure organic rollouts (`--no-force-trajectory`, script default)** and **optional decomposition forcing (`--force-trajectory`)**.
- **Phase 2 (`hotpot,squad,nq`, steps `1000→2000`, `--no-force-trajectory`):** Resume from Phase 1's `step_1000` with organic 4-rollout sampling to learn single-hop escalation suppression while preserving multi-hop recall.

#### Stage 2: Pareto Frontier Sweep ($\lambda_J$)
- Sweep `--joule_lambda` across a controlled bracket spanning low, balanced, intermediate, and high thrift regimes (e.g., `2e-6`, `7e-6`, `1.5e-5–2.0e-5`, `3.7e-5`—calibrated on Qwen2.5-3B/32B + HNSW so that $\lambda_J \cdot \Delta E_{\text{decomp}}$ spans roughly `0.02` to `0.35` of the `1.0` accuracy reward).
- Hold all other hyperparameters (LR schedule, `kl_coef`, `gradient_accum`, seed, and step budget) strictly constant across the sweep.

#### Stage 3: Standardized Cross-Dataset Evaluation & Checkpoint Hygiene
- **Separation of Validation & Test Splits:**
  - *In-training monitoring (`N=20`):* Used strictly for live health diagnostics (5% step quantization per question; never compared directly against larger benchmarks).
  - *Development validation (`N=200`, `seed=42`):* Used for hyperparameter tuning, ablation analysis, and early-stopping selection across `hotpot`, `squad`, and `nq`.
  - *Final paper test reporting:* Evaluate final selected checkpoints on an untouched held-out split (`N=500` or a fresh non-overlapping seed) across all three benchmarks.
- **Checkpoint Selection Policy (Preventing Cherry-Picking):**
  - Evaluate all $\lambda_J$ runs on a **uniform pre-committed step grid** (e.g., `step_500`, `step_750`, `step_1000`) to compare learning dynamics transparently.
  - **Motivating Validation-Based Early Stopping:** Under static scalarized energy penalties ($\lambda_J$), extended RL optimization can eventually induce late-stage energy overfitting (*tool extinction*), where the policy over-prunes useful multi-hop tools. Applying formal **validation-based early stopping** on the `N=200` dev split—and reporting the full uniform step progression alongside it—both selects the true Pareto knee and documents late-stage trajectory dynamics candidly.
- **Required Telemetry Metrics (`06_eval_checkpoints.py`):**
  - **Accuracy:** SoftJudge Accuracy, standard normalized **Exact Match (EM)**, and **Token-F1** (reported separately for QA literature comparability).
  - **Hardware Cost:** **Mean & Median Energy (Joules)**, **Mean Latency (s)**, and **Effective Power (W = Total J / Total s)** to prove energy carries signal distinct from duration.
  - **Routing Diagnostics:** Average steps/query, action composition (`% GEN_SLM/LLM`, `% RET_KEY`, `% RET_VEC`, `% RSN`, `% DEC`), single-hop vs. multi-hop escalation counts, timeout rate, and net rescue rate over `[2→1]`.

---

## 3. Optional Exploration & Stabilization Mechanisms

The following two mechanisms are **strictly optional** CLI toggles (both disabled by default in `05_train_grpo.py` and `05b_train_grpo_zero.py`) and can be enabled independently or ablated against the pure unconstrained organic baseline:

1. **Optional Subquery State-Machine Action Masking (`--use-action-mask`, default: off via `--no-action-mask`):**
   - Enforces valid transitions inside active decomposition loops (`DEC (6/7)` $\to$ must retrieve `RET (2/3)` $\to$ `RSN (4/5)` or sub-answer `GEN (0/1)` $\to$ synthesize final `GEN (0/1)` once all subqueries are answered) and masks `ACTION_FAIL (8)` at Step 0. Prevents compounding transition errors across 8–10 step trajectories.
2. **Optional Root Trajectory Forcing (`--force-trajectory`, default: off via `--no-force-trajectory`):**
   - When disabled (`--no-force-trajectory`), all 4 rollouts per query are sampled purely organically with symmetric Dr. GRPO advantages.
   - When enabled (`--force-trajectory`, e.g., as an optional Phase 1 HotpotQA exploration aid), rollout `g=0` is forced to open with `ACTION_DEC_LLM` at $t=0$ and uses asymmetric baseline masking (including `g=0` in the group baseline only when `rewards[0] > organic_mean`, and shielding internal subquery solver steps from negative energy advantages). Comparing `--force-trajectory` vs. `--no-force-trajectory` directly tests whether guided decomposition discovery outperforms pure organic exploration.

---

## 4. Expected Results

1. **Pareto Dominance Over Static Pipelines, SFT, & Proxy-Based Adaptive Baselines:**
   - Thrifty RAG is expected to sit on—or strictly dominate—the Accuracy vs. Joules Pareto frontier across `HotpotQA`, `SQuAD`, and `NQ`, matching or exceeding heavy static pipelines (`Fixed [3→1]`, `Fixed Decompose`) and proxy-based adaptive baselines (`Adaptive-RAG`, `Self-RAG`, `CRAG`, `DeepRAG`) at substantially lower mean hardware energy.
   - *(All accuracy comparisons will be reported strictly on matched $N=200$ dev / $N=500$ test splits—never mixing $N=20$ training snapshots with full benchmark evaluations.)*
2. **Reward-Driven Loop Pruning (Conditional on Calibrated $\lambda_J$):**
   - Combining Bellman causal return-to-go ($G_{i,t}$) with a properly calibrated $\lambda_J$ (and single-hop data exposure) should prune redundant retrieval loops (`[2→3→3→...]` or `[2→2→2→...]`) and reduce average steps per query without degrading recall. *(Prior runs showed that causal $G_{i,t}$ alone does not eliminate search loops when $\lambda_J$ is too weak, e.g., `2e-6`.)*
3. **Adaptive Cross-Dataset Stratification:**
   - On **SQuAD** and **NQ**, the Director should strongly suppress `DEC_LLM`, `DEC_RSN`, and unnecessary multi-hop chains, routing predominantly to cheap single-hop (`[2→0]`, `[2→1]`, `[3→1]`) or direct parametric generation (`[0]`, `[1]`).
   - On **HotpotQA**, the Director should selectively escalate only queries where shallow retrieval is insufficient, lifting multi-hop accuracy above blind `Fixed Decompose` while maintaining substantially lower mean Joules.
4. **Controllable Budget Knob ($\lambda_J$) & Decoupled Power Profiling:**
   - Sweeping $\lambda_J$ should trace a smooth, monotonic operating curve from accuracy-maximizing multi-hop routing to ultra-frugal single-hop routing, while Effective Power (W) telemetry highlights how hardware draw diverges from raw latency across SLM, LLM, and retrieval actions.

---

## 5. Future Work

- **Additional Multi-Hop Benchmarks:** Extend zero-shot and fine-tuned evaluation to **MuSiQue** and **2WikiMultihopQA** (streamers already scaffolded in `src/data/`).
- **Domain-Specific Enterprise Verticals (FinQA):** Adapt the framework to document-grounded financial reasoning (`FinQA` / `TAT-QA`) using `EphemeralRetriever` and Program-of-Thoughts (PoT) tool execution.
- **Constrained / Batched Serving:** Replace static scalarized penalties with Lagrangian constrained RL (enforcing hard per-query Joule budgets without late-stage tool extinction) and evaluate amortized energy under batched serving (`batch_size > 1`).

---

## Appendix: Historical RL Iterations (`v9` – `v12`)

Prior developmental iterations on the **Qwen2.5-3B / 32B** worker stack established the core algorithmic findings that shaped the clean Thrifty RAG design:

- **`v9` (Uniform-Return Dr. GRPO + Conditional KL Decoupling, HotpotQA):** Established that removing the all-pass KL tether enables $\lambda_J$ to control trajectory cost monotonically across `7e-7` to `5e-5`. On uniform $N=200$ (`seed=42`) HotpotQA evaluation, `v9-cond-2e5 @ step_450` reached `50.5%` accuracy at `1,939.5 J` (vs. SFT `43.5%` @ `902 J` and Fixed `[2→1]` `48.5%` @ `701 J`), while `step_1000` exhibited keyword-loop inflation (`[2→2→2→...]`) under uniform trajectory returns $G_{i,0}$ and late-stage tool decay at high $\lambda_J$.
- **`v11` (Bellman Causal Return-to-Go $G_{i,t}$ & Depth-Aligned Baselines):** Replaced uniform $G_{i,0}$ with per-step causal returns and absorbed-peer baselines, eliminating mid-training pruning collapses across 700+ steps (`lr=5e-6` and `lr=2e-6`).
- **`v12` (Trust-Region Recalibration & Uniform $N=200$ Audit, $\lambda_J = 2.0\times 10^{-6}$):** Tightened `CLIP_EPS = 0.1`, `max_norm = 0.5`, `kl_coef = 0.0015`, `gradient_accum = 8`, and lowered LR (`5e-7`, `1e-6`, `2e-6`) with linear warmup. Confirmed `5e-7` as a stable decay floor and proved selective multi-hop routing beats every static baseline (`lr=2e-6 @ step_500` achieved **`51.5%` accuracy**, `+8.0%` over SFT and `+3.0%` over `[2→1]`, while blind `Fixed Decompose` scored only `43.0%`). Also revealed that low $\lambda_J$ (`2e-6`) combined with 100% HotpotQA training eliminated single-hop `[2→1]` paths (`0/200`) and allowed unpenalized dense retrieval loops (`[2→3→3→...]`) at `~5,300–8,200 J`.