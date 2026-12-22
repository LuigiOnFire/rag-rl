## Abstract

* **Problem:** Agentic Retrieval-Augmented Generation (RAG) improves multi-hop question answering, but iterative retrieval, reasoning, and query decomposition impose severe, heterogeneous energy burdens across GPU and host subsystems—and even the routing agent itself incurs a non-trivial inference tax. Existing adaptive RAG frameworks optimize abstract software proxies (such as hop counts, token volumes, or latency) that fail to reflect actual hardware energy consumption.

* **Contribution:** Introduce **Thrifty RAG**, a hardware-grounded reinforcement learning framework that trains an autonomous step-level **policy router** to dynamically balance task accuracy against end-to-end physical energy expenditure (measured in Joules, including both worker execution and live router overhead).

* **Approach:** Model multi-step RAG as an energy-discounted Semi-Markov Decision Process (SMDP) over a dual-scale Qwen2.5 worker hierarchy (`3B` SLM vs. `32B` LLM) and heterogeneous retrieval/reasoning/decomposition primitives (`BM25`, `FAISS HNSW`, tactical/strategic reasoning, and bridge-aware decomposition). Pair **append-only lossless prompt serialization with prefix KV-cache reuse** (slashing live multi-hop router energy `3.1×–4.5×`) with **Bellman causal energy-discounted SMDP returns** ($G_{i,t} = \exp(-\lambda_J \sum_{k=t}^{T_i-1} J_{i,k})$), depth-aligned Dr. GRPO/DAPO optimization, and zero-inference-overhead intrinsic exploration (**Annealed Tool-Signature UCB + SMDP Potential-Based Evidence-Gain Shaping**).

* **Key Findings:** Evaluated live with single-GPU process-scoped CodeCarbon across `HotpotQA`, `SQuAD-Open`, and `NQ-Open` ($N=600$ dev; held-out $N=1,500$ test queued; strictly final `step_3000` checkpoints, `0.0%` timeouts), Thrifty RAG traces a strictly monotonic Accuracy–Joule Pareto frontier. Across router backbones (`0.5B`, `1.5B`, `3B`), we uncover an **Inverted-U Router Scaling Law** where `1.5B` is the Pareto-optimal sweet spot—beating all zero-router-cost static pipelines on live total expected SMDP reward ($E[R]$) while cutting energy `-17.6%` vs. `Fixed IRCoT`. Adding `UCB + PBRS` yields super-additive gains: SFT-warm-started `1.5B` reaches `42.33%` macro accuracy @ `665.3 J` (exact $E[R]=0.3045$), cutting energy **`2.76×` (`-63.8%`, $p < 0.0001$) at higher accuracy** than an identically trained **Step-Count Proxy RL** ablation (`42.00% @ 1,836.9 J`), and outperforming stack-matched **Pre-Execution Complexity Routing (Adaptive-RAG-style)** (`+7.00 pp`, $p = 0.005$) and **CRAG-style retrieval-sufficiency cascades** (`+1.67 pp`, `-51.3 J`, $p = 0.024$). Remarkably, SFT-free **GRPO-Zero `1.5B` + `UCB + PBRS`** autonomously discovers an out-of-oracle 3-step Dense-then-Sparse chain (`[3 -> 2 -> 1]`) achieving `41.67%` Acc (`39.00%` EM, `49.32%` F1) at `589.5 J` (exact $E[R]=0.3025$), strictly dominating `Fixed IRCoT` on accuracy, EM, F1, and live Joules (`-10.0%`, $p < 0.0001$).

---

## Introduction

### LLMs & Hallucination

* **Enterprise Deployment Barriers:** Large Language Models (LLMs) generate statistically plausible but factually false statements (hallucinations) and struggle with multi-step factual reasoning. In high-stakes domains requiring strict Service Level Agreements (SLAs)—such as legal, clinical, manufacturing, and financial auditing—hallucinations create unacceptable operational risks.

* **Architectural Limits of Parametric Knowledge:** Scaling model parameters is computationally expensive, cannot prevent parametric knowledge from becoming outdated, and provides no verifiable source attribution for generated answers.

### RAG as the Solution—and Its Hidden Systems Tax

* **Decoupling Reasoning from Knowledge:** RAG mitigates hallucinations by pairing parametric LLM reasoning with an external, non-parametric knowledge corpus without requiring continuous model retraining.

* **From Control-Plane Orchestration to Cross-Tier Data-Plane Loops:** While standalone LLM serving relies on the host CPU primarily for lightweight control-plane orchestration (tokenization and kernel scheduling), compute and memory bottlenecks remain concentrated on the GPU. Agentic RAG turns the host subsystem into an active data-plane bottleneck across iterative turns.

* **VRAM Contention & Host-Bound Index Traversals:** Because LLM weights and KV caches monopolize scarce GPU VRAM, large dense graph indices (FAISS HNSW over multi-million-passage Wikipedia corpora) and branch-heavy sparse inverted indices (BM25/Lucene) typically reside in high-capacity host DRAM.

* **Cross-Tier Compounding & The Hidden Router Tax:** Each agentic step interleaves GPU query formulation/decoding with host DRAM index traversals, context accumulation, and PCIe transfers—while the policy router itself incurs growing prefill energy if multi-turn contexts are re-encoded from scratch on every turn.

### The Cost Blind Spot in Existing RAG Systems

* **Inadequacy of Software Proxies:** Prior adaptive and agentic RAG frameworks optimize efficiency only through high-level software proxies—such as retrieval counts, token volumes, or wall-clock duration. These proxies obscure stark physical energy disparities across atomic primitives (from `~47 J` for sparse lexical `RET_KEY` and `~141–174 J` for dense `RET_VEC` up to `~1,000–1,273 J` for `RSN_LLM` / `DEC_RSN` on a single L40S node) and ignore the router's own inference overhead (`5.9–15.3 J` per step across `0.5B–3B` backbones).

* **Our Goal:** Bridge NLP routing and physical infrastructure telemetry by formulating multi-step RAG as an energy-discounted SMDP and training a right-sized, KV-cached policy router directly on calibrated hardware Joules to navigate the live Accuracy–Energy Pareto frontier.

---

## Background and Related Work

### Naive RAG vs. Agentic RAG

* **Naive RAG:** A static, single-shot pipeline (single retrieval + single LLM generation pass). Memory allocation and host bandwidth are bounded to one turn, making resource scheduling predictable, but performance degrades on multi-hop questions requiring iterative evidence gathering.

* **Agentic RAG:** An open-ended, state-driven execution loop in which a model dynamically plans, decomposes queries, retrieves iteratively, reasons over intermediate evidence, and decides when to synthesize an answer.

* **Existing Routing & Reasoning Paradigms:**
  * **Adaptive-RAG:** Uses an upfront pre-execution query-complexity classifier to route queries into static buckets (*No Retrieval*, *Single-Hop*, or *Multi-Hop*), but cannot adapt mid-trajectory to retrieval quality or intermediate evidence.
  * **DeepRAG:** Formulates multi-hop reasoning as an MDP that decomposes complex queries into sub-queries and makes atomic binary decisions per sub-query on whether to retrieve externally or rely on parametric memory.
  * **Self-RAG:** Introduces four specialized model-generated reflection tokens to decide whether retrieval is warranted, whether retrieved passages are relevant, whether claims are supported, and whether the final response is useful.
  * **Corrective RAG (CRAG):** Introduces a lightweight retrieval evaluator to calculate confidence scores and trigger corrective re-retrieval or refinement when initial context is ambiguous.
  * **IRCoT (Interleaving Retrieval with Chain-of-Thought):** Interleaves iterative retrieval with chain-of-thought reasoning steps to bridge multi-hop entities, providing a strong fixed multi-hop baseline without explicit query splitting.

#### Hardware Abstraction Gaps in Previous RAG Measurements

* **Proxy-Only Efficiency Metrics:** Adaptive-RAG evaluates efficiency via step/latency proxies; DeepRAG uses raw retrieval counts; Self-RAG tracks retrieval frequency while omitting reflection-token overhead; CRAG reports theoretical generation-only FLOPs per token while omitting index traversal and evaluator overhead.

* **Lack of End-to-End Telemetry & Router Accounting:** None of these frameworks incorporate direct hardware energy telemetry (Joules) across both host and accelerator subsystems, nor do they charge the router/evaluator's own physical energy against the pipeline budget.

### Previous Works Dedicated to LLM Energy Management

* **Inference-Level vs. Agent-Level Optimization:** Prior systems literature optimizes LLM energy through dynamic batching, KV-cache compression, DVFS, and single-turn model cascading (routing easy prompts to SLMs and hard prompts to LLMs).

* **Gap for Multi-Step Tool Use:** Single-turn model routers do not address sequential multi-hop RAG trajectories, where early retrieval choices compound downstream context length, prefill cost, and multi-turn energy expenditure.

### CodeCarbon and Process-Scoped Hardware Telemetry

* **Cross-Subsystem Energy Attribution:** Explain how CodeCarbon measures operational energy in Joules without requiring external physical wall meters—polling GPU power directly via NVIDIA Management Library (`NVML`) counters while estimating host CPU and DRAM overhead from process compute footprints and Thermal Design Power (`TDP`) profiles.

* **Solving Shared-HPC Attribution Pitfalls:** Highlight a critical systems lesson for reproducible ML energy research: default `tracking_mode="machine"` sums power across all co-located GPUs and cores on shared multi-GPU/224-core HPC nodes (inflating Joules `2×–5×`), and aggressive background polling triggers `/proc` scan thread storms. Scoping to `tracking_mode="process"`, explicitly binding `gpu_ids` from `CUDA_VISIBLE_DEVICES`/`SLURM_*_GPUS`, and relying on synchronous `start_task`/`stop_task` deltas (`measure_power_secs=15.0`) yields clean, single-GPU causal energy measurements.

---

## Methodology

### Hardware-Grounded SMDP Formulation

* **State Space ($\mathcal{S}$) & Append-Only KV-Cached Serialization:** The state $S_t$ captures the user query, accumulated retrieved passages, reasoning traces, active sub-queries, and intermediate sub-answers. To break Markov state symmetry while eliminating quadratic multi-turn router re-prefill, we serialize $S_t$ in a **strict append-only lossless format**: the action menu and query are emitted once, each retrieved document is emitted in full exactly once on the step it is added, and frozen monotonic step-header cues (`[Step k/15 | Docs: N]` and sub-task completion status) mark progress. A token-prefix-verified **`KVCachedRouterSession`** reuses `past_key_values` across turns, slashing live multi-hop router energy by `3.1×–4.5×`.

* **Dual-Scale Worker Hierarchy & Multi-Backbone Policy Router:** A resource-lean Small Language Model (`SLM`, `qwen2.5:3b`) and a parameter-heavy Large Language Model (`LLM`, `qwen2.5:32b`) serve as execution workers, orchestrated by a learned discrete step-level **policy router** ($\pi_\theta(a_t \mid S_t)$) evaluated across `Qwen2.5-0.5B`, `1.5B`, and `3B` backbones.

* **Atomic Action Space ($\mathcal{A}$, 8 Primitives, IDs 0–7):**
  * **Generation:** `GEN_SLM (0)` and `GEN_LLM (1)` synthesize an answer to the active sub-query or final user query.
  * **Dual-Retriever Primitives:** `RET_KEY (2)` prompts the SLM to emit lexical keywords for a sparse BM25 index (Lucene); `RET_VEC (3)` prompts the LLM to emit a semantic query for a dense FAISS HNSW index (`BAAI/bge-base-en-v1.5`).
  * **Reasoning & Bridge-Aware Decomposition:** `RSN_SLM (4)` and `RSN_LLM (5)` produce tactical/strategic reasoning traces; `DEC_LLM (6)` and `DEC_RSN (7)` decompose complex queries into $\le 3$ bridge-aware sub-questions (injecting resolved sub-answers for entity substitution, filtering refusal sub-answers, and tagging docs by `subquery_id`).

* **Minimal Structural & Horizon-Feasibility Mask:** Rather than hard-coding rigid multi-hop templates, we apply a minimal 3-rule execution mask (`get_valid_action_mask`): (1) force `GEN {0,1}` when `steps_remaining <= unanswered_subqueries + 1` to guarantee feasible termination, (2) disallow `DEC {6,7}` when `steps_remaining <= 2`, and (3) disallow `DEC {6,7}` while an active subquery plan exists (preventing plan overwrite). Reasoning escalation (`4 -> 5`), retrieval depth, and SLM/LLM selection remain completely unconstrained.

* **End-to-End Router Energy Accounting & Context-Scaled Offline Model:** To prevent training–deployment mismatch, every step charges both worker execution energy and the router's own forward-pass energy (`router_decision`). During high-throughput RL rollouts, we use a calibrated **context-length-aware offline energy model** (scaling worker prefill by `+2.5%/doc` for LLM and `+1.5%/doc` for SLM above the 5-doc baseline, plus KV-cached router prefill scaling per new/total doc), while all final evaluations measure live energy end-to-end with CodeCarbon.

### Phase 1: Empirical Cost Calibration & Optional Oracle Trajectory Profiling

* **Single-GPU Per-Action & Per-Backbone Calibration (`01c_calibrate.py`):** Profile all atomic worker actions per dataset (`hotpot`, `squad`, `nq`) and each router backbone (`0.5B`, `1.5B`, `3B`) via live process-scoped CodeCarbon (`5.86 J`, `8.24 J`, and `15.30 J` per router decision, respectively).

* **Waterfall Oracle (Optional SFT Data + Theoretical Upper Bound):** Execute cost-ordered candidate trajectories spanning Minimal (`[0]`, `[1]`, `[2 -> 0]`), Moderate (`[2 -> 1]`, `[3 -> 1]`), and Multi-Hop (`IRCoT [2 -> 4 -> 3 -> 1]`, `Decompose`) pipelines; for each query, select the cheapest correct trajectory $\tau^*$ as both the optional SFT target and the post-hoc **Offline Optimal** Pareto bound.

### Phase 2: Optional SFT Warm-Start vs. GRPO-Zero

* **Completion-Only SFT Warm-Start (`03_train_sft.py`):** Unroll Oracle trajectories into append-only state–action pairs $(S_t, a_t^*)$ and fine-tune LoRA adapters on the `Action:` decision token. This seeds valid multi-step tool priors (including `[4] RSN_SLM` bridge reasoning) in `~5–16` minutes.

* **SFT-Free Ablation (`GRPO-Zero`, `05b_train_grpo_zero.py`):** To test whether imitation warm-starting helps or constrains RL discovery, we unify SFT-warm-started RL and pure from-scratch RL on one shared engine (`src/rl/grpo_core.py`). Because base `Qwen2.5-3B-Instruct`'s 152k LM head exhibits a `~90%` zero-shot bias toward `[6] DEC_LLM`, GRPO-Zero attaches a **zero-initialized 8-action linear head** (`weight=0, bias=0`) yielding an exact uniform `1/8` starting policy over valid actions.

### Phase 3: Energy-Discounted SMDP Bellman Causal RL (Dr. GRPO / DAPO)

* **Energy-Discounted SMDP Causal Return-to-Go ($G_{i,t}$):**
  * Early experiments with linear subtraction ($1.0 - \lambda_J E$) exposed a critical failure mode under true single-GPU Joules: at high $\lambda_J$, expensive *correct* trajectories can drop below the failure penalty (`-0.10`) or trigger false timeout classification.
  * We replace linear subtraction with **exponential energy discounting**—the physical-energy analog of continuous-time SMDP discounting ($\gamma_k = e^{-\lambda_J J_k}$):
    $$G_{i,t} = \exp\!\left(-\lambda_J \sum_{k=t}^{T_i - 1} J_{i,k}\right) = e^{-\lambda_J J_{i,t}}\, G_{i,t+1} \in (0, 1]$$
  * **Theoretical Properties:** Provably preserves strict correctness dominance ($G_{i,t} > 0 > -0.10$) and strict energy monotonicity ($\partial G / \partial J < 0$, zero floor saturation) for all $\lambda_J > 0$, while retaining exact Bellman separability (sunk energy $J_{<t}$ drops out, and peers already absorbed into a solved terminal state equal $e^0 = 1.0$).

* **Failure Shaping (Preventing Reward Hacking & Cowardice Collapse):**
  * All incorrect answers receive a flat `-0.10` terminal penalty (with zero Joule tax on failures), eliminating both subsidy-farming ("Danger Pay" reward hacking) and "Cowardice Collapse" (immediately guessing with `GEN_SLM` to fail cheaply).
  * Non-terminating trajectories hitting the 15-step limit receive a steeper `-0.25` penalty (explicitly guarded by `not is_correct`, with Step-0 root protection and all-failed advantage clamping `<= 0` so failed guesses are not reinforced over timeouts).

* **Depth-Aligned Dr. GRPO & Trust-Region Stabilizations:**
  * **Mean-Centered Depth-Aligned Baselines:** Replace z-score reward normalization (which magnifies microscopic Joule differences on all-pass batches into huge artificial penalties) with Dr. GRPO mean-centered advantages at every step depth $t$: $A_{i,t} = G_{i,t} - \bar{G}_t$, averaged over rollouts still active at step $t$ ($T_i > t$) plus peers already terminated correctly prior to step $t$ ($T_i \le t$, modeled as an absorbing solved state with zero future energy, $G^{\text{abs}} = e^{-\lambda_J \cdot 0} = 1.0$).
  * **Discrete Action-Space KL & Conditional KL Decoupling:** Compute KL strictly over the discrete action logits (preventing 152k-vocab KL explosions) and disable the SFT KL pull (`effective_kl_coef = 0.0`) on all-pass groups so $\lambda_J$ can optimize energy efficiency freely.
  * **Exploration, Clip-Higher & Rollout Allocation:** Combine DAPO's asymmetric **Clip-Higher** PPO clipping ($\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$) and near-zero KL (`kl_coef = 0.0005` / `0.0`) with standard valid-action Shannon entropy regularization (`ent_coef = 0.003`), uniform trajectory-length loss normalization ($1/\vert\tau\vert$), and a compute-matched counterfactual rollout budget (`B=1, G=8, grad_accum=8` = 64 rollouts/update, doubling per-query group size to lower baseline variance).

* **Zero-Inference-Cost Intrinsic Exploration Synergy (Phase 17):**
  * **Annealed Tool-Signature Count UCB (`ToolSignatureUCB`):** Adds $\beta(t)/\sqrt{N_w(\text{sig}(\tau))+1}$ over a sliding window (`256`) of deduplicated canonical action signatures (collapsing consecutive repeats so retrieval loops cannot farm novelty), zeroed on timeouts and linearly annealed to `0.0` by step `1,500`.
  * **SMDP Potential-Based Evidence-Gain Shaping (PBRS):** Applies Ng et al. (1999) energy-discounted potential shaping $\Delta G^{\text{PBRS}}_{i,t} = \beta\!\left(e^{-\lambda_J J_{t:T-1}} \Phi_{\text{eff}}(s_{\text{final}}) - \Phi(s_t)\right)$ using a training-only whole-word gold-evidence indicator $\Phi(s) \in \{0,1\}$. Setting $\Phi_{\text{eff}} = 1.0$ on solved trajectories preserves exact parametric vs. retrieval energy ordering while densely crediting genuine evidence discovery during training (with zero test-time cost).

---

## Experimental Setup

* **Model Stack (All-Qwen2.5):**
  * **Execution Workers:** `qwen2.5:3b` (`SLM`) and `qwen2.5:32b` (`LLM`), served locally via Ollama with full GPU VRAM residency (zero CPU layer spillover).
  * **Multi-Backbone Policy Router Suite:** `Qwen/Qwen2.5-0.5B-Instruct`, `1.5B-Instruct`, and `3B-Instruct` with LoRA adapters (`BF16`), trained directly for `3,000` steps on equal-weighted mixed workloads (`hotpot,squad,nq`, `--no-force-trajectory`).

* **Retrievers & Open-Domain Benchmarks:**
  * **Sparse Lexical (`RET_KEY`):** BM25 via Pyserini / Apache Lucene (`fullwiki_index` for HotpotQA; `wikipedia-dpr` for SQuAD-Open and NQ-Open).
  * **Dense Semantic (`RET_VEC`):** `BAAI/bge-base-en-v1.5` embeddings over local **FAISS HNSW** indices (`fullwiki` and `squad_wiki` / `dpr_wiki`).
  * **Evaluation Split & Checkpoint Hygiene:** Standardized multi-benchmark evaluation across `HotpotQA`, `SQuAD-Open`, and `NQ-Open` ($N=600 = 200 \times 3$, `seed=42`; plus optional held-out test split). All headline results report strictly **final `step_3000` checkpoints** to eliminate validation cherry-picking.

* **Hardware Testbed & Energy Protocol:**
  * Executed sequentially (`BS=1`) on an enterprise GPU server node (NVIDIA L40S GPU, dual Intel Xeon Platinum CPUs, host DDR5 RAM) for causal step-level attribution, preceded by an automatic cold-start warm-up pass.
  * **Training:** Context-length-aware calibrated offline energy tables (`cost_table_{0.5b,1.5b,3b}.json`) for fast rollouts.
  * **Evaluation & Baselines:** Live end-to-end single-GPU process-scoped CodeCarbon telemetry, decomposing **Total Joules = Router Joules + Worker Joules**, alongside latency (`s`) and effective power (`W = J/s`).

* **Baselines & Metrics:**
  * **7 Static Pipelines (`0 J` Router):** `Direct SLM [0]`, `Direct LLM [1]`, `Fixed [2 -> 0]`, `Fixed [2 -> 1]`, `Fixed [3 -> 1]`, `Fixed IRCoT [2 -> 4 -> 3 -> 1]`, and lean `Fixed Decompose [6 -> 3 -> 1 ...]`.
  * **Oracle & Learned Baselines:** Post-hoc `Offline Optimal (Waterfall Oracle)`, `SFT` warm-start (`0.5B/1.5B/3B`), `Vanilla GRPO-Zero`, `DAPO GRPO-Zero`, `Dr. GRPO-SFT` (`3B`), `DAPO-SFT` (`0.5B/1.5B/3B`), `DAPO-SFT + UCB/PBRS` (`1.5B`), plus stack-matched adaptive/proxy baselines on the identical Qwen2.5 + HNSW testbed: **Step-Count Proxy RL** (flat per-step penalty), **Pre-Execution Complexity Router (Adaptive-RAG-style, `1.5B`)**, **Zero-Shot SLM & Supervised `1.5B` Retrieval-Sufficiency Cascades (CRAG-style)**, and **Heuristic Abstention Cascades (`[2->1] -> IRCoT/Dec`)**.
  * **Metrics:** SoftJudge Accuracy, normalized Exact Match (`EM`), token-level `F1`, Total / Router / Worker Energy (`Joules`), Effective Power (`Watts`), Latency (`s`), Expected SMDP Reward ($E[R(\lambda_J)]$), Avg Steps, Multi-Hop %, Timeout Rate (`%`), and per-dataset action breakdowns.

---

## Results

### 1. Calibrated Action Energy Profile & Systems Optimizations
* **Single-GPU Action Energy Spectrum (`72377`):** Report calibrated per-action Joules across the 8 primitives (`RET_KEY` `47–50 J`, `GEN_SLM` `48–79 J`, `RSN_SLM` `88–94 J`, `RET_VEC` `141–174 J`, `GEN_LLM` `152–212 J`, `DEC_LLM` `341–433 J`, `RSN_LLM` `999–1,256 J`, `DEC_RSN` `1,160–1,273 J`) and per-backbone router decision costs (`0.5B`: `5.86 J`, `1.5B`: `8.24 J`, `3B`: `15.30 J`).
* **Prefix KV-Cache Systems Gain:** Append-only serialization + `KVCachedRouterSession` slashed live multi-hop `3B` router overhead by **`3.1×–4.5×`** (`439.8 J -> 98.3 J` at 4 steps; `461.3 J -> 148.3 J` at 6.5 steps), closing Phase 14's `317 J -> 1,726 J` Pareto dead zone.
* **Lean Bridge-Aware Decomposition:** Tier-1 decomposition fixes + dropping redundant per-subquery `RSN_LLM` cut `Fixed Decompose` energy **`4.56×`** (`6,817 J -> 1,494 J`) while lifting accuracy (`34.50% -> 36.67%`).

### 2. Multi-Benchmark Accuracy–Energy Pareto Frontier (`HotpotQA`, `SQuAD-Open`, `NQ-Open`)
* **Strictly Monotonic, Zero-Timeout `step_3000` Frontier (`v15c` 3B Sweep, $N=600$):** Across $\lambda_J \in \{3\text{e-3}, 6\text{e-4}, 2.5\text{e-4}, 1\text{e-4}\}$, final checkpoints trace a clean curve (`36.00% @ 304 J` $\to$ `39.50% @ 584 J` $\to$ `41.17% @ 764 J` $\to$ `42.67% @ 1,225 J`) with `0.0%` timeouts, strictly dominating `Fixed Decompose` (`+6.0 pp` Acc, `-18%` energy) and outperforming mid-training `best` snapshots.
* **Flagship Operating Points (`v17 1.5B + UCB + PBRS`, $\lambda_J=2.5\text{e-4}$):**
  * **SFT-Warm-Started (`74224`):** Achieves **`42.33%` macro accuracy (`EM 38.33%`, `F1 49.17%`) at `665.3 J`** (exact `E[R(2.5e-4)] = 0.3045`), beating `Fixed IRCoT` (`41.17% @ 654.6 J`, exact `E[R] = 0.2927`) on **all three datasets**—including being strictly more accurate *and* cheaper on HotpotQA (`52.5% @ 547.7 J` vs. `51.5% @ 561.5 J`)—and matching `3B λ=1e-4` accuracy at **`-45.7%` lower live energy**.
  * **SFT-Free GRPO-Zero (`74847`):** Autonomously discovers `[3 -> 2 -> 1]` (`RET_VEC -> RET_KEY -> GEN_LLM`) on `97%` of queries, reaching **`41.67%` macro accuracy (`EM 39.00%`, `F1 49.32%`) at `589.5 J`** (exact `E[R(2.5e-4)] = 0.3025`)—strictly Pareto-dominating `Fixed IRCoT` on accuracy, EM (`+1.67 pp`), F1, and live Joules (`-10.0%`, paired bootstrap $p < 0.0001$) with standout SQuAD-Open accuracy (`35.5%`).
  * **Phase-Transition Behavior on `1.5B` (`74844`–`74846`):** Extending `1.5B + UCB + PBRS` across $\lambda_J \in \{3\text{e-3}, 6\text{e-4}, 2.5\text{e-4}, 1\text{e-4}\}$ reveals a sharper threshold than `3B` (`6e-4` drops to `0%` MH @ `284 J`, `36.17%`; `1e-4` lifts NQ to `42.5%` @ `760 J`, `42.17%`), motivating finer $\lambda_J$ calibration (`~4e-4`) around the `1.5B` adaptive knee.
* **Headroom to Offline Optimal:** Compare against `Waterfall Oracle` (`57.50% @ 169.3 J`, `1.57` avg steps) to quantify remaining routing headroom.

### 3. Inverted-U Router Backbone Scaling Law (`0.5B` vs. `1.5B` vs. `3B`, Phase 16)
* At matched $\lambda_J=2.5\text{e-4}$ (`DAPO-SFT`), router capacity exhibits a clear **Inverted-U in live total $E[R]$**:
  * **`0.5B` (`72968`):** Lowest router tax (`30.7 J`), fastest training (`7.4h`), but under-capacity—collapses to `[2 -> 1]` (`35.83% @ 277.5 J`, `0.2%` MH, `E[R] = 0.2702`).
  * **`3B` (`72962`):** Highest raw accuracy in the scaling sweep (`41.67%`), but loses adaptivity (`100%` MH) and pays a heavy `96.3 J` router tax (`814.3 J` total, `E[R] = 0.2816`).
  * **`1.5B` (`72965`):** Hits the Pareto sweet spot (`40.33% @ 539.4 J`, `54.3 J` router, `57.8%` adaptive MH, `E[R] = 0.2928`)—becoming the **first learned policy to beat all zero-router-cost static baselines on live total $E[R]$**, cutting energy `-17.6%` vs. `Fixed IRCoT` (`-27.2%` on HotpotQA).

### 4. Emergent Routing Strategies & Dataset-Conditional Stratification
* **IRCoT Over Unconditional Decomposition:** Explain empirically why RL policies favor iterative `[2 -> 4 -> 3 -> 1]` bridge reasoning over blind query splitting: even after a `4.56×` speedup, `Fixed Decompose` (`36.67% @ 1,494 J`) still trails `Fixed IRCoT` (`41.17% @ 655 J`) on HotpotQA and SQuAD-Open.
* **Autonomous 4-Tool Query- & Dataset-Aware Routing:** Show how the `1.5B` routers learn `[1]`, `[2 -> 1]`, `[3 -> 1]`, and `[2 -> 4 -> 3 -> 1]`, achieving **`57.3%–72.0%` accuracy on early-stopped `[2 -> 1]` queries** while autonomously escalating `15.5%–21.5%` of NQ queries to dense `[3 -> 1]` (vs. `0.5%` on HotpotQA)—matching the exact benchmark where dense retrieval outperforms sparse by `+9 pp`.

### 5. Controlled Algorithmic Ablations
* **Hardware Grounding & Matched-Stack Baseline Ablations (Phase 18):**
  * **Physical Joules vs. Step-Count Proxy RL (`74224` vs. `75745`):** Identical `1.5B` DAPO-SFT + UCB + PBRS training with flat per-step cost (`150/step`) instead of physical Joules blows up live energy **`2.76×` (`1,836.9 J` vs. `665.3 J`, $p < 0.0001$)** at lower accuracy (`42.00%` vs. `42.33%`, $\Delta E[R] = +0.0669$) because hop-count proxies price `RSN_LLM` (`~1,100 J`) identically to `RSN_SLM` (`~90 J`), triggering `14.0%` `RSN_LLM` spam.
  * **Mid-Trajectory RL vs. Pre-Execution Complexity Routing (Adaptive-RAG-style) & CRAG-Style Cascades:** `74224` significantly outperforms both the `1.5B` Pre-Execution Complexity Router (`+7.00 pp`, $p = 0.005$) and the Zero-Shot SLM Sufficiency Cascade (`+1.67 pp`, `-51.3 J`, $p = 0.024$), and is benchmarked against steelmanned unweighted `1,500`-query Pre-Execution Routing and a Supervised `1.5B` Retrieval-Sufficiency Cascade on the disjoint held-out test split ($N=1,500$).
* **4-Way SFT vs. GRPO-Zero Ablation (Matched $\lambda_J=2.5\text{e-4}$):**
  * `Vanilla GRPO-Zero` (`3B`) collapses to single-hop `[2 -> 1]` (`36.17%`, `0%` MH).
  * `DAPO GRPO-Zero` (`3B`, $G=8$, Clip-Higher, entropy floor) rescues adaptive routing (`40.67% @ 754 J`, `38.0%` SQuAD), but misses `[4] RSN_SLM`, loops on `17.7%` of queries (`5.80` steps), and costs `1.8×` more GPU-hours.
  * **`1.5B` `DAPO GRPO-Zero + UCB + PBRS` (`74847`):** Eliminates looping (`0.8%` step-15 hits, `0.0%` timeouts, `3.12` avg steps) and autonomously invents an out-of-oracle 3-step Dense-then-Sparse chain (`[3 -> 2 -> 1]`) reaching **`41.67%` Acc / `39.00%` EM / `49.32%` F1 @ `589.5 J`** (exact `E[R] = 0.3025`), strictly dominating `Fixed IRCoT` (`-10.0%` live Joules) without any SFT demonstrations.
  * **`1.5B` `DAPO-SFT + UCB + PBRS` (`74224`):** Complementary to GRPO-Zero—SFT priors unlock `[4] RSN_SLM` bridge reasoning and **query-adaptive gating** (`78.7%` MH, `72.0%` early-exit accuracy on HotpotQA), yielding the highest overall accuracy (`42.33%`) and `E[R]` (`0.3045`).
* **4-Way Intrinsic Exploration Ablation (`1.5B`, Matched $\lambda_J=2.5\text{e-4}$, Phase 17):**
  * `None` (`40.33% @ 539 J`, exact `E[R]=0.2989`) vs. `UCB` alone (`39.33% @ 551 J`, `E[R]=0.2888`) vs. `PBRS` alone (`41.33% @ 709 J`, `E[R]=0.2910`) vs. **`UCB + PBRS`** (`42.33% @ 665 J`, **`E[R]=0.3045`**).
  * Highlight the **mechanistic complementarity**: `UCB` alone expands `[3 -> 1]` exploration broadly without evidence filtering (`-1.0 pp`); `PBRS` alone boosts accuracy (`+1.0 pp`) but over-commits to multi-hop (`88%` MH); combined, `UCB` keeps diverse single-hop/dense exits alive while `PBRS` filters them by genuine evidence gain (`+2.0 pp` over `None`, `+3.0 pp` over `UCB`, `+1.0 pp` & `-44 J` over `PBRS`).

---

## Discussion

* **The Router Energy Tax & Right-Sizing Policy Routers:** A central systems lesson of Thrifty RAG is that adaptive routing is only net-positive when the router's own energy is accounted for and minimized. Without prefix KV-caching and right-sizing the router (`1.5B`), a `3B` router's inference overhead (`51–148 J/query`, or `>400 J` without KV-caching) can easily erase the worker energy saved by early exiting.

* **Engineering Principles for Multi-Step RL Tool Routing:** Synthesize why standard sequence-level RLHF defaults fail on discrete hybrid action spaces—and why exponential SMDP discounting, causal depth-aligned returns, discrete-action KL decoupling, lightweight SFT priors (to unlock latent reasoning tools like `RSN_SLM`), and complementary `UCB + PBRS` exploration together produce loop-free, monotonic operating frontiers.

* **Cloud Serving & Sustainability Takeaways:** Discuss how a single tunable physical-energy knob ($\lambda_J$) lets enterprise operators trade accuracy against concrete Joule budgets—reserving multi-hop compute for genuinely hard queries while serving easy lookups through cheap lexical or parametric paths.

* **Limitations & Future Work:**
  * Sequential (`BS=1`) causal energy attribution vs. amortized energy under high-throughput batched serving (`BS > 1`).
  * TDP-based host CPU/DRAM estimation in CodeCarbon vs. direct hardware RAPL/wall-meter counters.
  * Completing the matched-stack adaptive baselines (Step-Count Proxy RL, Adaptive-RAG query classifier, CRAG-style confidence cascade), evaluating on a disjoint held-out test split ($N=1,500$) and zero-shot OOD benchmarks (`MuSiQue`, `2WikiMultihopQA`), and replacing static scalarized $\lambda_J$ with Lagrangian constrained RL for hard per-query Joule budgets.

---

## Conclusion

* **Summary of Contributions:** Recap the formulation of adaptive multi-hop RAG as an energy-discounted SMDP with end-to-end router energy accounting, the append-only KV-cached router architecture, the Inverted-U `0.5B/1.5B/3B` scaling law, and the super-additive `UCB + PBRS` Bellman causal RL pipeline.

* **Closing Takeaway:** Conclude with the empirical impact of Thrifty RAG—demonstrating that hardware-grounded, right-sized RL routers can strictly outperform fixed multi-hop pipelines on both accuracy and physical Joules across heterogeneous open-domain QA workloads.
