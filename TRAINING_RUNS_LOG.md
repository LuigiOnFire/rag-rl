### GRPO Training Run Log & Analysis

**Phase 1: The Baseline & The Iron Anchor (High Learning Rate)**

```bash
sbatch hpc/run_05_train_grpo.sbatch --learning_rate 2.0e-6 --kl_coef 0.04 --danger_pay_base 0.10 --run_name "greenrag-grpo-baseline" --output_dir "models/green-rag-grpo-baseline"

```

* **Hypothesis:** A standard GRPO configuration with an empirically calibrated learning rate and a standard generative KL tether ($\beta = 0.04$) will allow the agent to optimize for the Danger Pay reward safely.
* **Finding:** Catastrophic KL Explosion. The KL divergence violently spiked to >3.5 within the first 100 steps, indicating the policy gradient updates were destroying the SFT prior and tearing the underlying language syntax apart.

```bash
sbatch hpc/run_05_train_grpo.sbatch --learning_rate 2.0e-6 --kl_coef 0.08 --danger_pay_base 0.10 --run_name "greenrag-grpo-kl08" --output_dir "models/green-rag-grpo-kl08"

```

* **Hypothesis:** Doubling the KL coefficient to a strict 0.08 (The "Iron Anchor") will force the model to stay close to the SFT baseline and prevent the weights from melting.
* **Finding:** The anchor failed. The KL still exploded to 3.15 at Step 90. This proved that a learning rate of `2.0e-6` was structurally too massive for the variance of the environment at a batch size of 2 (effective 8). The gradients acted like a sledgehammer, overpowering even heavy regularization.

**Phase 2: The Over-Correction & Paralysis (Low Learning Rate)**

```bash
sbatch hpc/run_05_train_grpo.sbatch --learning_rate 1.0e-6 --kl_coef 0.04 --danger_pay_base 0.05 --run_name "greenrag-grpo-lr1e6-dp05" --output_dir "models/green-rag-grpo-lr1e6-dp05"

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-7 --gradient_accum 4 --kl_coef 0.04 --danger_pay_base 0.05 --run_name "greenrag-grpo-micro-lr5e7" --output_dir "models/green-rag-grpo-micro-lr5e7"

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 1.0e-6 --gradient_accum 8 --kl_coef 0.04 --danger_pay_base 0.05 --run_name "greenrag-grpo-smooth-acc8" --output_dir "models/green-rag-grpo-smooth-acc8"

```

* **Hypothesis:** Shrinking the learning rate (and optionally increasing gradient accumulation to 8) will stop the sledgehammer effect, allowing safe, gradual optimization.
* **Finding:** Severe Policy Paralysis. The KL divergence flatlined between 0.001 and 0.01. Because the KL penalty pushes back against change, the microscopic learning rates lacked the momentum to shift the policy at all. The agents were mathematically frozen.
* **The Paradigm Shift:** We realized that a high KL divergence (e.g., 2.0) is actually mathematically expected and necessary for a discrete 1-token router shifting probabilities from one categorical action to another. Applying generative sequence RLHF limits (KL < 0.1) was artificially stifling the model.

**Phase 3: The Unleashed Runs & The Loophole Discovery (High LR, Low/Zero KL)**

```bash
sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.005 --danger_pay_base 0.05 --run_name "greenrag-grpo-unleashed-kl005" --output_dir "models/greenrag-grpo-unleashed-kl005"

```

* **Hypothesis:** By raising the learning rate back to `5.0e-6` but dropping the KL penalty to a near-zero `0.005` tether, the agent is unchained to freely alter its routing probabilities relying solely on PPO clipping (`CLIP_EPS = 0.2`) for safety.
* **Finding:** The routing metrics looked perfect (KL rose to a healthy 1.0–1.6, decomposition settled at a Pareto-efficient 20%), but the greedy evaluation accuracy plummeted from 0.45 to 0.15.
* **Root Cause:** Reward Hacking. The agent discovered an "infinite money glitch" in the reward function. Because the script clamped energy penalties at zero (`max(0.0, 0.0 - joule_penalty)`), the agent realized it could intentionally fail via the expensive Decomposition pipeline to farm a guaranteed +0.05 Danger Pay subsidy without paying any energy costs.

**Phase 4: The V2 Runs (The Loophole Fix)**
*   **Hypothesis:** The V1 "Unleashed" runs achieved good telemetry but collapsed in evaluation because the energy penalty was floored at `0.0`. The agent was farming Danger Pay without consequence. Removing the floor will force true efficiency.
*   **Finding:** The environment was fixed, but it revealed a new behavioral collapse...

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.0 --danger_pay_base 0.05 --run_name "greenrag-grpo-v2-kl0" --output_dir "models/greenrag-grpo-v2-kl0"

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.005 --danger_pay_base 0.05 --run_name "greenrag-grpo-v2-kl005" --output_dir "models/greenrag-grpo-v2-kl005"

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.0 --danger_pay_base 0.10 --run_name "greenrag-grpo-v2-kl0-dp10" --output_dir "models/greenrag-grpo-v2-kl0-dp10"

**Phase 5: The Cowardice Collapse (V3 Tuning)**
*   **Date:** October 8, 2026
*   **Finding:** Closing the zero-floor reward loophole caused the agent to become terrified of energy costs. `tools/generate_pct` hit 100% across all runs, and `mean_joules` dropped to 700J. 
*   **Root Cause:** The Math of Cowardice. At `joule_lambda=2.0e-5`, failing via `Generate` (-0.02) was mathematically less punishing than failing via `Decompose` (-0.03). The agent realized that immediately guessing and failing was the safest way to avoid massive, uncapped looping penalties.

**The Fix:** Lowered `JOULE_LAMBDA` in `05_train_grpo.py` from `5.0e-5` to `2.0e-5` to make energy taxes 60% cheaper, leveling the risk/reward ratio. 

**V3 Overnight Commands:**
sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.0 --danger_pay_base 0.05 --joule_lambda 2.0e-5 --run_name "greenrag-grpo-v3-pure" --output_dir "models/greenrag-grpo-v3-pure"

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.005 --danger_pay_base 0.05 --joule_lambda 2.0e-5 --run_name "greenrag-grpo-v3-tether" --output_dir "models/greenrag-grpo-v3-tether"

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.005 --danger_pay_base 0.10 --joule_lambda 2.0e-5 --run_name "greenrag-grpo-v3-high-subsidy" --output_dir "models/greenrag-grpo-v3-high-subsidy"

**Phase 6: Risk-Bounded Exploration (V4 Tuning)**
*   **The Fix:** Lowered `JOULE_LAMBDA` to `1.0e-5` and added a `max(-0.05, reward)` safety net to the failure calculation. This creates a perfect risk hierarchy:
    *   Failed Decompose (~4000J): `+0.01`
    *   Failed Generate (~1000J): `-0.01`
    *   Looping (>5000J): `-0.05` (Bounded)
*   **V4 Commands:**
sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.005 --danger_pay_base 0.05 --joule_lambda 1.0e-5 --run_name "greenrag-grpo-v4-tether" --output_dir "models/greenrag-grpo-v4-tether" # FAILED, collapsed to only generate quickly, replaced by pure smooth

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.0 --danger_pay_base 0.05 --joule_lambda 1.0e-5 --run_name "greenrag-grpo-v4-pure" --output_dir "models/greenrag-grpo-v4-pure" # failed, was genearting only

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 5.0e-6 --gradient_accum 4 --kl_coef 0.005 --danger_pay_base 0.10 --joule_lambda 1.0e-5 --run_name "greenrag-grpo-v4-high-subsidy" --output_dir "models/greenrag-grpo-v4-high-subsidy" # we decided decomposition was polluting the reward space too much

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 2.0e-6 --gradient_accum 8 --kl_coef 0.0 --danger_pay_base 0.05 --joule_lambda 1.0e-5 --run_name "greenrag-grpo-v4-pure-smooth" --output_dir "models/greenrag-grpo-v4-pure-smooth" # also failed, generated only

**Phase 7 (The Clean Baseline)**

* In Phases 1–6, hyperparameters were compensating for broken mathematical implementations:
    * The high LR (5.0e-6) was required because step_loss was being diluted by 1 / len(traj).
    * The KL exploded because log-softmax was computed across the 151,643-token vocabulary rather than the 9-action space.
    * The cowardice collapse happened because failures had unequal rewards.
    * Danger pay removed. We wish to avoid corrupting the reward space.

* With those bugs resolved, the gradient updates should be cleaner and more potent.

sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 2.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 2.0e-5 \
  --gradient_accum 4 \
  --run_name "greenrag-grpo-v5-anchor" \
  --output_dir "models/greenrag-grpo-v5-anchor"

  sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 2.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 1.0e-5 \
  --gradient_accum 4 \
  --run_name "greenrag-grpo-v5-gentle-tax" \
  --output_dir "models/greenrag-grpo-v5-gentle-tax"

  sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 2.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 2.0e-5 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v5-smooth-acc8" \
  --output_dir "models/greenrag-grpo-v5-smooth-acc8"

### Phase 7: The "KL Tax" Deadlock

**Date:** October 8, 2026
**Finding:** The V5 runs failed to explore Decomposition, despite the environment math being fixed. Telemetry revealed the agent was executing `Keyword -> Generate` (Standard Single-Hop RAG) for almost every query.
**Root Cause:** The KL Tax. Because the model's SFT prior heavily favored Single-Hop RAG, executing `Keyword -> Generate` incurred zero KL penalty. Exploring the `Decompose` path generated a KL divergence of ~4.5. Even with `kl_coef` reduced to `0.01`, the resulting KL Tax (-0.045) entirely wiped out the Danger Pay subsidy (+0.01 net), making exploration mathematically worse (-0.035) than safely failing via Single-Hop RAG (-0.015).

### Phase 8: The Purified Ledger & Hardware Unblocking

**Date:** October 11, 2026

**Context & Previous Failures:**
Previous attempts were bottlenecked by a combination of hardware constraints and mathematical paradoxes within the environment.

1. **The Hardware Deadlock:** Runs like `v4-high-subsidy` stalled to 3-minute iteration times because `OLLAMA_GPU_OVERHEAD` was set too high (14GB), forcing the final 2 layers of the Qwen-32B model to spill over into CPU RAM.
2. **The "Cowardice" Collapse:** Penalizing energy on failed trajectories taught the agent to fail as quickly and cheaply as possible (100% `Generate` actions) to avoid massive negative variance.
3. **The "Reward Hacking" Paradox:** Introducing "Danger Pay" corrupted the Markov Decision Process by applying a static subsidy, teaching the agent to intentionally fail complex trajectories just to harvest the base reward.

**The Fixes:**
The environment is now a pristine mathematical ledger.

* **Hardware:** `OLLAMA_GPU_OVERHEAD` is reduced to 12GB (`12884901888`), ensuring all 65/65 layers remain in VRAM for rapid inference.
* **Reward:** Danger Pay is dead. **Flat Failure Penalties** are active. All failures receive a static `-0.10` reward. Energy (Joules) is only taxed on *successful* trajectories to find the Pareto efficiency. This permanently removes the agent's fear of exploring complex routes, while simultaneously removing any financial incentive to farm failures.
* **Mathematical Stability:** The KL divergence is calculated exactly over the discrete 9-action space (eliminating 150k-token vocab variance), and trajectory length dilution (`len(traj)`) has been removed from the gradient updates.

**V8 HPC Commands (The 3-Slot Strategy):**
With the math purified, we utilize the three HPC slots to test the optimal balance of exploration and gradient stability.

**Slot 1: The Clean Baseline (Pure PPO)**
With Flat Failure penalties protecting the agent from massive negative variance, we can safely drop the KL coefficient to 0.0. This completely severs the "KL Tax" that tied the agent to its single-hop SFT prior, allowing it to freely explore the decomposition space purely based on energy efficiency and success rates.

```bash
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 2.0e-6 \
  --kl_coef 0.0 \
  --joule_lambda 1.0e-5 \
  --gradient_accum 4 \
  --run_name "greenrag-grpo-v8-pure" \
  --output_dir "models/greenrag-grpo-v8-pure"

```

**Slot 2: The Micro-Tether**
This acts as a gentle safety net. A microscopic `0.001` KL penalty provides just enough gradient pressure to prevent the policy from wandering into completely nonsensical random token generation, but the "KL Tax" is so small that it will not artificially suppress the +0.01 advantage of a successful decomposition.

```bash
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 2.0e-6 \
  --kl_coef 0.001 \
  --joule_lambda 1.0e-5 \
  --gradient_accum 4 \
  --run_name "greenrag-grpo-v8-micro-tether" \
  --output_dir "models/greenrag-grpo-v8-micro-tether"

```

**Slot 3: The Slow & Steady Variance Reducer**
Zero KL tether, but doubling the gradient accumulation to 8. The agent calculates advantages across 16 questions (64 rollouts) before executing a single gradient update. This ensures that any remaining environment noise (e.g., the downstream 32B model hallucinating on a perfectly routed query) is completely smoothed out over the larger batch size, guaranteeing highly stable policy shifts.

```bash
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 2.0e-6 \
  --kl_coef 0.0 \
  --joule_lambda 1.0e-5 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v8-pure-smooth" \
  --output_dir "models/greenrag-grpo-v8-pure-smooth"

```

sbatch hpc/run_05_train_grpo.sbatch --learning_rate 2.0e-6 --kl_coef 0.04 --danger_pay_base 0.10 --run_name "greenrag-grpo-baseline" --output_dir "models/green-rag-grpo-baseline"



### Phase 6: Trajectory Forcing
Next we implement trajectory forcing and lower the joule lambda and the learning rate. I'll put kl coeff a bit higher, closer to where it was in earlier versions. With this setup I will try a range of learning rates.

sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 1.0e-7 \
  --kl_coef 0.0 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v6-low-lr" \
  --output_dir "models/greenrag-grpo-v6-low-lr"

sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-7 \
  --kl_coef 0.0 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v6-med-lr" \
  --output_dir "models/greenrag-grpo-v6-med-lr"

sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.0 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v6-high-lr" \
  --output_dir "models/greenrag-grpo-v6-high-lr"

### Phase 7: Termination Urgency, Length Normalization & KL Anchoring
**Phase 6 Findings (`v6-high-lr` Analysis):**

* **Proof of Concept:** Trajectory forcing (`Gen 1/4` forced to `ACTION_DEC_LLM` at Step 0) successfully broke Advantage Starvation, driving evaluation accuracy up to **0.65** before collapsing back to **0.35–0.40**.

* **Root Cause of Collapse (`[6 -> 3 -> ... -> 3]` Loop):** By Step 647, `Gen 1/4` locked into an infinite dense retrieval loop (`[6 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3 -> 3]`) on 100% of questions, failing to call `Generate` before hitting the 15-step limit.

* **Why It Locked In:**
1. **Unnormalized Trajectory Gradients:** `step_loss` in `grpo_loss` was not divided by `len(traj)`, causing repeated intermediate retrieval steps (`Action 3`) in successful multi-step chains to receive $3\times$–$10\times$ larger cumulative gradient updates than the single terminal `Generate` step (`Action 1`).
2. **Softmax Saturation (`kl_coef = 0.0`):** With no KL tether, `KL` drifted to `1.0–2.96` nats and $\pi_\theta(3 \mid s_{\text{decomp}})$ saturated to $\approx 1.0$, causing the policy gradient $\propto (1 - \pi_\theta(a))$ on Steps 1–14 to vanish to zero.

3. **Markov State Stagnation:** Repeated retrievals returned identical documents, and `format_state_for_prompt` lacked a step counter, making $s_{t+1}$ indistinguishable from $s_t$.
4. **No Termination Urgency:** Timeouts with no answer (`PRED=''`) received the exact same `-0.100` penalty as an honest wrong answer, creating no incentive to commit to an answer before Step 15.

**Code & Hyperparameter Changes:**

1. **Explicit Step Horizon in Prompt (`src/agent/prompts.py`):** Updated `format_state_for_prompt` to inject `Step: {current_step}/{max_steps} (Steps Remaining: {steps_remaining})` in the header and immediately above the `Action:` trigger, plus step indices (`[Step X]`) on each history entry to break Markov state symmetry across repeated tool calls.
2. **Asymmetric Timeout Penalty (`05_train_grpo.py`):** Updated `compute_reward` to penalize non-termination/empty answers (`-0.25`) harder than incorrect answers (`-0.10`). Added two safeguards in `grpo_loss`:
* Clamped advantages to `max=0.0` when all rollouts in a group fail (`reward_tensor.max() <= 0.0`), preventing failed `[2 -> 1]` guesses (`-0.10`) from receiving positive advantages against a `-0.25` timeout.
* Exempted `step_i == 0` from timeout penalties (`raw_r <= -0.20`) so downstream looping (`-> 3 -> 3 -> 3`) is punished without suppressing the root `Decompose` decision.


3. **Restored KL Anchor (`--kl_coef 0.01`):** Raised `kl_coef` from `0.0` back to `0.01` to prevent logit runaway/softmax saturation and retain the SFT reference policy's ability to transition from retrieval to generation.
4. **Trajectory-Length Loss Normalization (`05_train_grpo.py`):** Divided `step_loss` by `len(traj)` during backpropagation (`step_loss = (pg_loss + kl_loss) * (1.0 / (len(traj) * num_valid * batch_scale))`) so long trajectories do not disproportionately amplify intermediate retrieval actions over terminal generation actions.

```bash
# Relaunch High LR with KL anchor, timeout penalty, step horizon, and length-normalized loss
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v7-high-lr" \
  --output_dir "models/greenrag-grpo-v7-high-lr"

# Optional Mid-High LR (2.0e-6) if 5.0e-6 still shows volatility
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 2.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v7-2e6-lr" \
  --output_dir "models/greenrag-grpo-v7-2e6-lr"

```

# Thrifty RAG: GRPO Training Journal & Experiment Log

## 1. Architectural & Mathematical Debugging Log
- **Advantage Starvation & The EV Trap**: Initial multi-step decomposition success rates (~15%) lagged far behind single-hop retrieval/generation (~40%), causing the optimizer to prematurely prune complex tools. Resolved via **Stratified Exploration / Trajectory Forcing** (Forcing Rollout 0 to execute `ACTION_DEC_LLM` at Step 0 while leaving rollouts 1–3 organic).
- **Environment & Software Fixes**:
  - Solved `scontrol` missing binary spam by scrubbing all `SLURM_*` environment variables right before launching Python/`wandb`.
  - Resolved VRAM deadlocks and Ollama/PyTorch thrashing by adding frequent `torch.cuda.empty_cache()` calls per question iteration.
- **GRPO Advantage & Loss Normalization**:
  - Discovered that standard z-score normalization (`(R - mean) / std`) divides by microscopic $\sigma_R$ on all-pass batches (e.g., `0.999` vs `1.000`), creating an unintended `-1.50` penalty on successful decomposition rollouts. Transitioned to **Dr. GRPO mean-centered advantages (`R - \bar{R}`)**.
  - Restored `kl_coef = 0.01` to anchor policies to the SFT reference prior and prevent softmax saturation.
  - Added trajectory length normalization (`/ len(traj)`) to `step_loss` to prevent intermediate multi-hop retrieval steps from accumulating $3\times$–$10\times$ larger cumulative gradients than terminal generation steps.

## 2. Prompt Engineering & Evaluation Improvements
- **Step Horizon Tracker**: Injected `[Step X/15]` directly above the action trigger window and indexed history items (`[Step 1]`, `[Step 2]`) to break Markov state repetition during infinite retrieval loops.
- **Deterministic Validation Set**: Pre-loaded a fixed set of validation samples (`fixed_eval_samples`) once at initialization to eliminate evaluation noise across checkpoints.

---

## 3. Experiment History & Configurations

### Phase 6: Ablation & Scaling Runs (`v6`)
- **Setup**: Launched three ablation runs across learning rates (`low-lr` at `1.0e-7`, `med-lr` at `5.0e-7`, and `high-lr` at `5.0e-6`).
- **Observations**: 
  - `high-lr` achieved a peak evaluation accuracy of **0.65**, proving multi-step decomposition works without Danger Pay, but eventually crashed into a dense retrieval loop (`[6 -> 3 -> 3 -> ... -> 3]`) due to logit saturation and unnormalized trajectory loss.
  - All three learning rates followed identical KL divergence scaling curves proportional to their learning rates.

### Phase 7: Production Runs (`v7`)
- **Key Modifications**:
  1. Explicit step horizon injected into prompts (`src/agent/prompts.py`).
  2. Asymmetric timeout penalty (`-0.25` for non-termination vs `-0.10` for incorrect guesses) with step-0 root action protection.
  3. Restored KL anchor (`--kl_coef 0.01`).
  4. Trajectory-length loss normalization (`1.0 / (len(traj) * num_valid * batch_scale)`).
  5. Dr. GRPO mean-centered advantages.
---
---
- **Launch Commands**:
```bash
# High-LR Production Run
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v7-5e-6-lr" \
  --output_dir "models/greenrag-grpo-v7-5e-6-lr"

# Mid-LR Production Run
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 2.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v7-2e6-lr" \
  --output_dir "models/greenrag-grpo-v7-2e-6-lr"

* **Phase 7 Key Findings**:
1. **Zero Collapse**: Both runs completed 1,000 steps with **0.0% evaluation timeouts**. The `-0.25` timeout penalty + step horizon prompt + `kl_coef=0.01` permanently solved the `v6` infinite-loop collapse.

2. **Emergent Discovery of `[2 -> 1]` (`RET_KEY -> GEN_LLM`)**: Between Step 500 and Step 750, `v7-5e-6-lr` escaped the human-designed SFT prior (`[3 -> 1]`) and discovered `[2 -> 1]`—a hybrid combination not present in the 7 Oracle cascade routes (`02_generate_oracle.py` only had `[2 -> 0]` and `[3 -> 1]`). This boosted accuracy by **+4.5% (`44.0% -> 48.5%`)** while cutting energy by **-33.1% to -36.2% (`1,075 J -> 687–720 J`)**.



### Phase 8: Subquery State-Machine Masking & Pareto Sweep (`v8`)

* **Key Architectural Additions**:
1. **Subquery State-Machine Grammar Mask**: Implemented `get_valid_action_mask(state, device)` to enforce valid subquery transitions (`Retrieve {2,3} -> [Optional Reason {4,5}] -> Answer Subquery {0,1}`), eliminating mid-trajectory subquery failures (`[6 -> 3 -> 1 -> 1 -> 1]`).
2. **Root-Step Gradient Undilution**: Set `traj_norm = 1.0` at `step_i == 0` so root routing choices receive full gradient weight, preventing long trajectory chains from suppressing early decision updates.



# SLOT 1: Direct v8 Control (Isolates Subquery Mask + Root Gradient Fix)
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v8-masked-5e6" \
  --output_dir "models/greenrag-grpo-v8-masked-5e6"

# SLOT 2: Pure Discriminative Accuracy (Zero All-Pass Penalty / Skips All-Pass Batches via std_r < 1e-6)
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 0.0 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v8-acc-only" \
  --output_dir "models/greenrag-grpo-v8-acc-only"

# SLOT 3: High-Thrift Pareto Point (Calibrated Linear Joule Penalty + Light KL Tether)
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.002 \
  --joule_lambda 5.0e-5 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v8-high-thrift" \
  --output_dir "models/greenrag-grpo-v8-high-thrift"

  

* **Phase 8 Key Findings & Behavioral Dynamics**:
1. **`v8-acc-only` Unlocked True Multi-Hop Decomposition & Reasoning (75% Peak Eval Accuracy)**:
* Because `joule_lambda = 0.0` sets `std_r == 0.0 < 1e-6` on all-pass batches, easy single-hop questions are completely skipped (`Loss = 0.0, KL = 0.0`). This eliminated the "All-Pass KL Pull" that previously dragged policies back toward their single-hop SFT prior on easy questions.


* Consequently, `tools/decompose_pct` rose to **`0.10–0.14`**, with organic rollouts (`Gen 2–4`) actively selecting `DEC_SLM (6)` and `DEC_LLM (7)` and inserting `REASON_LLM (5)` before subquery/final generation (`[6 -> 3 -> 5 -> 1 -> 3 -> 5 -> 1 -> 1]` and `[3 -> 5 -> 1]`). Validation accuracy reached **`0.70` at Step 350**, **`0.75` at Step 400**, and **`0.70` at Step 500**.




2. **`v8-masked-5e6` Confirmed the All-Pass KL Tether Effect**:
* With `joule_lambda = 1.0e-7`, passing 2-step rollouts (`R = 1.000`) and passing 7-step Decompose rollouts (`R = 0.999`) have `std_r ≈ 1.4e-4 > 1e-6`. Thus, all-pass batches were not skipped, and the `0.01` KL penalty continuously anchored organic rollouts to `[2 -> 1]` (`RET_KEY -> GEN_LLM`).


* The run was rock-solid across all 1,000 steps (`0.55` eval accuracy at Step 1000, zero timeouts, `decompose_pct` locked at `0.0714–0.0833` corresponding to 1 forced Decompose + 3 two-step single-hop rollouts).




3. **`v8-high-thrift` Demonstrated the "Grammar Mask Lifeboat" Effect**:
* Lowering `kl_coef` to `0.002` under a heavy `5.0e-5` Joule penalty caused `KL` to spike to `4.1–5.5` between Steps 200 and 300. Because `get_valid_action_mask` only constrained trajectories *after* `Decompose` was invoked, unmasked non-decompose rollouts (`Gen 2–4`) fell into 15-step retrieval loops (`reward_mean = -0.2125`, `eval/accuracy = 0.00` at Step 300).


* Because forced `Decompose` (`Gen 1/4`) was protected by the Subquery Grammar Mask and always terminated cleanly (`-0.10` vs `-0.25` timeout), `Decompose` accumulated a massive positive advantage during the crash. At Step 305, the policy fled into `Decompose` (`decompose_pct` jumped from `0.018` to `0.138`), rescuing `eval/accuracy` from **`0.00` (Step 300) back to `0.50` (Step 450)** before gradually annealing back to ultra-cheap single-hop (`KL = 0.22`) by Step 1000.

### Phase 9: Conditional KL Decoupling & Controlled $\lambda_J$ Sweep (`v9`)
- **Diagnosis of Phase 8 Bimodal Split**:
  - `v8-acc-only` (`joule_lambda = 0.0`) discovered emergent "Probe-Then-Decompose" routing (`[2 -> 6 -> ...]`) and reached **54.0% accuracy (+10.0% over SFT)**, but decomposed on 93.5%–100% of queries (`5,198–9,315 J`) due to zero energy penalty when single-hop and multi-hop both succeeded.
  - Conversely, `v8-masked-5e6` (`joule_lambda = 1e-7`) converged to 100% single-hop `[2 -> 1]` (`48.5%` @ `667.4 J`) because nonzero energy variance (`std_r > 1e-6`) kept all-pass batches active, causing the `kl_coef = 0.01` tether to pull the policy back toward the single-hop SFT prior on every easy question.
- **Key Modifications**:
  1. **Conditional KL Decoupling on All-Pass Batches (`05_train_grpo.py`)**: Set `effective_kl_coef = 0.0 if all_passed else kl_coef` inside `grpo_loss()`. When all rollouts succeed (`min(R) > 0`), the SFT KL pull is disabled while the Policy Gradient (`pg_loss`) remains active, allowing $\lambda_J$ to reward `[2 -> 1]` over `[2 -> 6 -> ...]` on easy queries without erasing multi-hop weights.
  2. **Upgraded Evaluation Telemetry (`06_eval_checkpoints.py`)**: Added subquery grammar masking (`get_valid_action_mask`), standard SQuAD/HotpotQA Exact Match (`EM`) and token-level `F1`, effective system power (`Watts = Joules / Seconds`), per-query JSON records, and multi-dataset (`--dataset`) support.

## Gemini's suggested values. Low: 5e-6, Med: 1.5e-5, High 3.5e-5
## My plan: Low: 1e-7, Med: 7e-7, High: 5e-6
## Med is roughly (very roughly the geometric mean (7.07))

- **Launch Commands (3-Slot Controlled $\lambda_J$ Sweep)**:
```bash
# SLOT 1: Light Energy Penalty (1.0e-7)
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 1.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v9-cond-1e7" \
  --output_dir "models/greenrag-grpo-v9-cond-1e7"

# SLOT 2: Mid Energy Penalty (7e-7)
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 7.0e-7 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v9-cond-7e7" \
  --output_dir "models/greenrag-grpo-v9-cond-7e7"

# SLOT 3: High Energy Penalty (5e-6)
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 5.0e-6 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v9-cond-5e6" \
  --output_dir "models/greenrag-grpo-v9-cond-5e6"

  # SLOT A: 2.0e-5 (4x stronger than 5e6 — 5,000 J costs -0.10 reward)
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 2.0e-5 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v9-cond-2e5" \
  --output_dir "models/greenrag-grpo-v9-cond-2e5"

# SLOT B: 5.0e-5 (10x stronger than 5e6 — 5,000 J costs -0.25 reward)
sbatch hpc/run_05_train_grpo.sbatch \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --joule_lambda 5.0e-5 \
  --gradient_accum 8 \
  --run_name "greenrag-grpo-v9-cond-5e5" \
  --output_dir "models/greenrag-grpo-v9-cond-5e5"

  # ------------------------------------------------------------------------------
# RUN 1: Resume v9-cond-7e7 from step_650 to step_1000
# ------------------------------------------------------------------------------
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v9-cond-7e7-resumed \
  --output_dir models/greenrag-grpo-v9-cond-7e7 \
  --joule_lambda 7.0e-7 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --resume_from models/greenrag-grpo-v9-cond-7e7/step_650 \
  --start_step 650 \
  --total_steps 1500


# ------------------------------------------------------------------------------
# RUN 2: New intermediate lambda sweep (v9-cond-5e6)
# ------------------------------------------------------------------------------
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v9-cond-5e6 \
  --output_dir models/greenrag-grpo-v9-cond-5e6 \
  --joule_lambda 5.0e-6 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01


# ------------------------------------------------------------------------------
# RUN 3: New intermediate lambda sweep (v9-cond-2e6)
# ------------------------------------------------------------------------------
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v9-cond-2e6 \
  --output_dir models/greenrag-grpo-v9-cond-2e6 \
  --joule_lambda 2.0e-6 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --total_steps 1000 \
  --datasets hotpot


# New plan: Continue training after the 1000 checkpoint hotpot training without trajectory forcing
# 
# 1. Highest Thrift (5.0e-5) — resumes from v9-cond-5e5/step_1000
# DONE to 1000 extra steps
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v10-mixed-5e5 \
  --resume_from models/greenrag-grpo-v9-cond-5e5/step_1000 \
  --output_dir models/greenrag-grpo-v10-mixed-5e5 \
  --start_step 1000 \
  --total_steps 2000 \
  --joule_lambda 5.0e-5 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --datasets hotpot,squad,nq \
  --no-force-trajectory

# 2. Mid-High Thrift (2.0e-5) — resumes from v9-cond-2e5/step_1000
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v10-mixed-2e5 \
  --resume_from models/greenrag-grpo-v9-cond-2e5/step_1000 \
  --output_dir models/greenrag-grpo-v10-mixed-2e5 \
  --start_step 1000 \
  --total_steps 2000 \
  --joule_lambda 2.0e-5 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --datasets hotpot,squad,nq \
  --no-force-trajectory

# 3. Balanced Thrift (5.0e-6) — resumes from v9-cond-5e6/step_1000
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v10-mixed-5e6 \
  --resume_from models/greenrag-grpo-v9-cond-5e6/step_1000 \
  --output_dir models/greenrag-grpo-v10-mixed-5e6 \
  --start_step 1000 \
  --total_steps 2000 \
  --joule_lambda 5.0e-6 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --datasets hotpot,squad,nq \
  --no-force-trajectory

# 4. Mid-Low Penalty (2.0e-6) — change --resume_from to v9-cond-2e6/step_1000 once Stage 1 completes
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v10-mixed-2e6 \
  --resume_from models/greenrag-grpo-v9-cond-5e6/step_1000 \
  --output_dir models/greenrag-grpo-v10-mixed-2e6 \
  --start_step 1000 \
  --total_steps 2000 \
  --joule_lambda 2.0e-6 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --datasets hotpot,squad,nq \
  --no-force-trajectory

# 5. Low Penalty (7.0e-7) — resumes from v9-cond-7e7/step_1000
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v10-mixed-7e7 \
  --resume_from models/greenrag-grpo-v9-cond-7e7/step_1000 \
  --output_dir models/greenrag-grpo-v10-mixed-7e7 \
  --start_step 1000 \
  --total_steps 2000 \
  --joule_lambda 7.0e-7 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --datasets hotpot,squad,nq \
  --no-force-trajectory

  ## Phase 11 (v11): Bellman Causal Return-to-Go ($G_{i,t}$) & Depth-Aligned Baselines

### Motivation & Code Changes (`05_train_grpo.py`)
In **v9/v10**, `grpo_loss` broadcast a single full-trajectory return $G_{i,0}$ to every step $t$ in rollout $i$[cite: 1]. On multi-hop questions where 2 of 4 rollouts failed, successful trajectories with redundant keyword loops (`[2 -> 2 -> 2 -> 2 -> 1]`) rode their own accuracy coattails ($A_i = G_{i,0} - \bar{G}_0 > 0$), positively reinforcing redundant searches at $t \ge 2$ while adding sunk-cost variance ($J_{<t}$) to late-step updates[cite: 1].

To fix multi-step credit assignment without adding heuristic shaping penalties or step caps, **v11** updates `05_train_grpo.py` with three principled RL changes:
1. **Per-step Joule accounting (`step_joules`):** Records marginal hardware energy `max(0.0, curr_joules - prev_joules)` around every `engine.step(state, action_id)` call inside `rollout_one_trajectory`.
2. **Bellman causal return-to-go ($G_{i,t}$):** Replaces uniform trajectory return $G_{i,0}$ with step-specific causal returns $G_{i,t} = 1.0 - \lambda_J \sum_{k=t}^{T_i - 1} J_{i,k}$ for solved rollouts (keeping flat terminal penalties `-0.10` / `-0.25` on failures/timeouts to preserve the root anti-cowardice guarantee), stripping out sunk energy $J_{<t}$ spent before step $t$.
3. **Depth-aligned Dr. GRPO baselines ($A_{i,t} = G_{i,t} - \bar{G}_t$):** Computes step-level baselines at every depth $t$ across rollouts still active at step $t$ plus peers already absorbed into a solved terminal state ($G^{\text{abs}} = 1.0$), directly pitting early stopping (`GEN_SLM`) against additional retrieval (`RET_KEY`/`RET_VEC`) on remaining Joules.

### Hyperparameter Rationale
* **`--joule_lambda 2.0e-5`:** Calibrated Pareto knee from `v9-cond-2e5`[cite: 1]—each extra `~342 J` `RET_KEY` step costs `0.0068` return-to-go at depth $t$, giving early exit a clean positive advantage over redundant `>=4x` loops while keeping `5,000 J` decomposition (`R = 0.90`) viable on genuine multi-hop queries[cite: 1].
* **Learning Rate Sweep (`2.0e-6` vs. `5.0e-6`):**
  * **Run 1 (`2.0e-6`):** Lower step size allows smaller per-step marginal Joule differences ($\Delta G_t \approx 0.007\text{–}0.022$) to accumulate smoothly over `gradient_accum 8` without early batch variance locking in greedy `RET_KEY -> RET_KEY` transitions.
  * **Run 2 (`5.0e-6`):** Direct `v9` LR control[cite: 1] isolating the effect of causal $G_{i,t}$ against uniform $G_{i,0}$ under identical optimizer dynamics.

### Launch Commands

## MISLEADING, this was run as 2e5 in the name but with 2e6 as the value
```bash
# 1. Causal Return-to-Go (2.0e-5) — Stabilized LR (2.0e-6) from SFT
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v11-causal-2e5-lr2e6 \
  --output_dir models/greenrag-grpo-v11-causal-2e5-lr2e6 \
  --start_step 0 \
  --total_steps 1000 \
  --joule_lambda 2.0e-6 \
  --learning_rate 2.0e-6 \
  --kl_coef 0.01 \
  --gradient_accum 8 \
  --datasets hotpot

# 2. Causal Return-to-Go (2.0e-5) — v9 Control LR (5.0e-6) from SFT
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v11-causal-2e5-lr5e6 \
  --output_dir models/greenrag-grpo-v11-causal-2e5-lr5e6 \
  --start_step 0 \
  --total_steps 1000 \
  --joule_lambda 2.0e-6 \
  --learning_rate 5.0e-6 \
  --kl_coef 0.01 \
  --gradient_accum 8 \
  --datasets hotpot

  ## Phase 12 (v12): Optimizer/Trust-Region Recalibration, Standalone Pareto Eval & Mixed-Dataset Transfer

### Motivation & Experimental Design
In **Phase 11 (v11)**, Bellman causal return-to-go ($G_{i,t} = 1.0 - \lambda_J \sum_{k=t}^{T_i - 1} J_{i,k}$) and depth-aligned Dr. GRPO baselines ($A_{i,t} = G_{i,t} - \bar{G}_t$) eliminated mid-training pruning collapses on HotpotQA, sustaining 59.3% mean `eval/accuracy` on `v11-lr5e6` (holding 60.0%–65.0% from `step_100` through `step_650`) and 58.0% mean `eval/accuracy` on `v11-lr2e6` (peaking at 65.0% at `step_300`, `step_350`, and `step_700`)[cite: 1].

**Phase 12 (v12)** builds on those checkpoints in two stages:
1. **Stage 12A — Standalone $N=200$ Pareto Selection (`06_eval_checkpoints.py`):** Evaluates top `v11` checkpoints on the deterministic $N=200$ (`seed=42`) HotpotQA validation split to measure exact mean/median Joules, step counts, and action distributions against the `v9-cond-2e5` Pareto knee (`50.5%` accuracy @ `1,939.5 J`, `5.37` avg steps)[cite: 1].
2. **Stage 12B — Recalibrated Policy Optimization & Phase 2 Mixed-Dataset Transfer (`hotpot,squad,nq`, `--no-force-trajectory`):** Resumes from the top `v11` checkpoint(s) with tightened trust-region/optimizer controls and organic 4-rollout sampling (`forced_first_action = None`) across an equal mixture of multi-hop (`hotpot`) and single-hop (`squad`, `nq`) queries so the router learns single-hop escalation suppression without forgetting multi-hop decomposition[cite: 1].

### Code & Hyperparameter Recalibrations (`05_train_grpo.py`)
* **Learning Rate & Linear Warmup (`LambdaLR`):** Dropped peak `--learning_rate` from `5.0e-6` / `2.0e-6` to `1.0e-6` with a **40-step linear warmup** (`LambdaLR`) to prevent early optimizer shock when transitioning to organic mixed-dataset rollouts.
* **KL Coefficient & Tighter PPO Clipping:** Lowered `--kl_coef` from `0.01` to `0.0015` (with `0.001` as a secondary sweep point) so KL prevents vocabulary/logit drift without outbidding the energy reward signal, while tightening `CLIP_EPS` from `0.2` to `0.1` to bound single-step policy ratio updates.
* **Effective Batch Size (`--gradient_accum 8`):** Set `--gradient_accum 8` (up from the `4` default—`16` questions / `64` trajectories per optimizer step at `BATCH_SIZE = 2`, `NUM_GENERATIONS = 4`) to cut batch-level multi-hop variance in half[cite: 1].
* **Tighter Gradient Norm Clipping:** Applied `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)` immediately before `optimizer.step()` (tightened from `1.0`) to damp occasional high-variance multi-hop gradient spikes[cite: 1].
* **Phase 2 Workload & Rollout Mode:** Enabled `--datasets hotpot,squad,nq` (equal `1/3` sampling weights) and `--no-force-trajectory` (symmetric 4-rollout Dr. GRPO advantage normalization in `grpo_loss`)[cite: 1].

# Primary v12 Run: lr=1.0e-6 (40-step warmup), kl_coef=0.0015, clip_eps=0.1, grad_accum=8, max_norm=0.5
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v12-mixed-2e5-lr1e6-kl15e4 \
  --output_dir models/greenrag-grpo-v12-mixed-2e5-lr1e6-kl15e4 \
  --total_steps 1000 \
  --joule_lambda 2.0e-5 \
  --learning_rate 1.0e-6 \
  --kl_coef 0.0015 \
  --gradient_accum 8 \
  --datasets hotpot,squad,nq \
  --no-force-trajectory

# Secondary KL Sensitivity Check: kl_coef=0.001
sbatch hpc/run_05_train_grpo.sbatch \
  --run_name greenrag-grpo-v12-mixed-2e5-lr1e6-kl1e3 \
  --output_dir models/greenrag-grpo-v12-mixed-2e5-lr1e6-kl1e3 \
  --start_step 650 \
  --total_steps 1000 \
  --joule_lambda 2.0e-5 \
  --learning_rate 1.0e-6 \
  --kl_coef 0.001 \
  --gradient_accum 8 \
  --datasets hotpot,squad,nq \
  --no-force-trajectory
```

---

## Phase 13 (v13): Single-GPU CodeCarbon Calibration, Router Energy Accounting & 2-Stage 3-$\lambda_J$ Publication Sweep (Jobs `70395`–`70402`)

### Infrastructure & Accounting Fixes (Commits `9392b28`, `4de646c`, `5c3521f`)
* **All-Qwen2.5 Stack & 2-Stage Curriculum:** Standardized Director (`Qwen/Qwen2.5-3B-Instruct`), SLM worker (`qwen2.5:3b`), and LLM worker (`qwen2.5:32b`) with dual matched HNSW corpora (`fullwiki` for HotpotQA, `squad_wiki` for SQuAD/NQ), per-stage cosine LR (`peak=1.5e-6`, `min_lr=5.0e-7`, `warmup_updates=12`), bounded zero-grad batch compensation (`min(3.0, expected/active)`), and FSM action masking (`--use-action-mask`).
* **Single-GPU Process-Scoped CodeCarbon (`src/env/energy.py`):** Replaced shared-node `tracking_mode="machine"` (which inflated Joules 2–5× across shared 224-core / 4-GPU nodes) with `tracking_mode="process"`, explicit `gpu_ids` resolved from `CUDA_VISIBLE_DEVICES`/`SLURM_*_GPUS`, and `measure_power_secs=15.0` (fixing the CodeCarbon 3.2.3 thread-storm hang observed in job `70236`).
* **Router Decision Energy Accounting:** Added live calibration of the 3B Director forward pass (`router_decision = 16.16 J`, `58.5 ms` in `data/meta/cost_table.json`), charged on every router step during offline training and measured live during `06_eval_checkpoints.py`.
* **Fresh Calibrated Costs (Job `70395`, `00:20:24`):**
  * `GEN_SLM`: `52–68 J` | `GEN_LLM`: `161–219 J` (~3.5× true separation)
  * `RET_KEY`: `46–59 J` | `RET_VEC`: `147–185 J` (~3× separation)
  * `RSN_SLM`: `95–100 J` | `RSN_LLM`: `1,043–1,164 J` (~11× separation)
  * `DEC_LLM`: `670–697 J` | `DEC_RSN`: `1,308–1,573 J` | `router_decision`: `16.16 J`

### Sweep Configuration & Observed Results (`70396`–`70402`)
Launched three 2-stage runs across $\lambda_J \in \{2\text{e-6}, 1\text{e-5}, 5\text{e-5}\}$:
* **Stage 1 (`0 -> 1000`, HotpotQA, `--force-trajectory --use-action-mask`):**
  * `70396` (`2e-6`), `70398` (`1e-5`), `70400` (`5e-5`) all completed cleanly in `11.8–12.7h` with near-zero timeouts (`1–5` across 4,000 rollouts each, down from `348` unmasked).
  * All three converged to nearly identical `step_1000` checkpoints (`50.0–50.9%` rollout acc, `27.6–28.8%` dec, `100% [2 -> 1]` greedy eval).
* **Stage 2 (`1000 -> 3000`, Mixed `hotpot,squad,nq`, `--no-force-trajectory --use-action-mask`):**
  * `70397` (`2e-6` P2): **TIMEOUT** at `48:00:10` at step `2889/3000` (`latest` @ 2850, `best` @ 2500). Late rollouts: `42.0%` acc (`56.8 / 42.6 / 25.5%`), `1,963 J` train / `2,305 J` eval (`16/20` on `2->3->3->4->3->5->1`, `359` timeouts).
  * `70399` (`1e-5` P2): **COMPLETED** in `36:41:53` (`step_3000`). Late rollouts: `40.4%` acc (`53.1 / 42.0 / 26.2%`), `1,437 J` train / `2,015 J` eval (`9/20` on `2->3->3->4->3->3->3->3->1`, `345` timeouts, `2/20` eval timeouts).
  * `70401` (`5e-5` P2): Completed/nearing `step_3000` (~35h). Late rollouts (`2501–2821`): `42.0%` acc (`53.6 / 42.5 / 28.9%`), `1,245 J` train / `1,520 J` eval (`14/20` on `2->3->3->4->3->3->(3)->1`, `260` timeouts).
  * `70402` (`06_eval_checkpoints`): Entered `DependencyNeverSatisfied` due to `70397` timeout; cancelled in favor of Phase 14.

### Diagnostic Root-Cause Findings
1. **$\lambda_J$ Scale Was 5–20× Too Weak Under Single-GPU Joules + Flat Failure Penalty:** Because single-GPU calibration lowered per-action Joules 3–4× (`RET_VEC` ≈ `163 J`) and failed rollouts pay `0 J` (flat `-0.10`), even `5e-5` only charged `0.42 × 163 × 5e-5 = 0.0034` expected reward per extra `RET_VEC`. Since `workers.generate_query_for_vector_search` uses `prev_searches` as a taboo list and appends 5 new docs per call, repeating `3` 4–6× bought +1–2% recall and genuinely maximized the reward we gave it—explaining why **all three runs converged to 86–95% multi-hop (`1,245–1,963 J`) with zero dataset differentiation** and OOD 15-step timeouts from 30–40-doc router prompts.
2. **Negative Correct-Return Hazard at High $\lambda_J$:** Under linear `1.0 - λ·J`, pushing $\lambda_J \ge 3\text{e-4}$ allows expensive *correct* trajectories to drop below `-0.10` (worse than failing) and falsely trigger `is_timeout = (raw_r <= -0.20)` in `grpo_loss`.

---

## Phase 14 (v14): Energy-Discounted SMDP Causal Returns & Recalibrated 3-$\lambda_J$ Pareto Sweep

### Motivation & Code Changes (`05_train_grpo.py`, `05b_train_grpo_zero.py`, `hpc/run_05_train_grpo.sbatch`)
1. **Energy-Discounted SMDP Return-to-Go:** Replaced linear subtraction `1.0 - λ·J` with exponential energy discounting (the physical-energy analog of SMDP continuous-time discounting, $\gamma_k = e^{-\lambda J_k}$):
   $$G_{i,t} = \exp\!\left(-\lambda_J \sum_{k=t}^{T_i - 1} J_{i,k}\right) = e^{-\lambda_J J_{i,t}}\, G_{i,t+1} \in (0, 1]$$
   * Keeps flat `-0.10` on honest failures (`-0.25` on timeouts) so multi-hop/decomposition exploration is never punished on misses.
   * Provably preserves correctness dominance ($G_{i,t} > 0 > -0.10$) and strict monotonicity ($\partial G/\partial J < 0$, zero floor saturation) for all $\lambda_J > 0$, while maintaining exact Bellman separability (sunk energy $J_{<t}$ drops out and absorbed solved trajectories equal $e^0 = 1.0$).
2. **Timeout Classification Guard:** Updated `grpo_loss` to `is_timeout = (not is_corr) and (raw_r <= -0.20)`.
3. **Wall-Time Safety Margin:** Raised `#SBATCH --time` in `hpc/run_05_train_grpo.sbatch` from `48:00:00` to `60:00:00` (cluster max `72h`) to eliminate late Stage 2 timeouts.
4. **Shared Stage 1 Warm-Start:** All three Stage 2 runs resume from the identical low-penalty Stage 1 checkpoint (`models/thrifty-rag-pub-2e6-p1/step_1000`), preserving HotpotQA multi-hop/decomposition warmth, cleanly isolating $\lambda_J$ as the sole Stage 2 independent variable, and saving 36 GPU-hours.

### Recalibrated $\lambda_J$ Spread (Analytical Break-Evens on Single-GPU `cost_table.json`)
* **Low (`1.0e-4`):** High-accuracy multi-hop (`IRCoT` `~550 J` beats both `[2->1]` and 8-step `3`-spam on Hotpot & NQ; hard-query Decompose still scores `+0.70` vs `-0.10`).
* **Medium (`3.0e-4`):** Adaptive sweet spot (`[2->1]` wins on SQuAD, `IRCoT` wins on NQ and hard Hotpot bridge queries, `3`-spam crushed).
* **High (`1.8e-3`):** Thrifty operating point (`+0.17` advantage for `[2->0]` `~140 J` on easy queries, `[2->1]`/`[3->1]` on harder ones, zero `[0]` cowardice).

### Launch Commands (Shared Stage 1 → 3-Point Stage 2 Pareto Sweep + Final Eval)
```bash
# 1. Low Penalty / High-Accuracy Multi-Hop (lambda = 1.0e-4)
JOB_LOW=$(sbatch --parsable hpc/run_05_train_grpo.sbatch \
  --run_name thrifty-rag-v14-smdp-1e4-p2 \
  --output_dir models/thrifty-rag-v14-smdp-1e4-p2 \
  --resume_from models/thrifty-rag-pub-2e6-p1/step_1000 \
  --datasets hotpot,squad,nq \
  --joule_lambda 1.0e-4 \
  --learning_rate 1.5e-6 \
  --min_lr 5.0e-7 \
  --warmup_updates 12 \
  --kl_coef 0.0015 \
  --gradient_accum 8 \
  --start_step 1000 \
  --total_steps 3000 \
  --save_steps 1500,2000,2500,3000 \
  --no-force-trajectory \
  --use-action-mask \
  --seed 42)

# 2. Medium Penalty / Adaptive Sweet Spot (lambda = 3.0e-4)
JOB_MED=$(sbatch --parsable hpc/run_05_train_grpo.sbatch \
  --run_name thrifty-rag-v14-smdp-3e4-p2 \
  --output_dir models/thrifty-rag-v14-smdp-3e4-p2 \
  --resume_from models/thrifty-rag-pub-2e6-p1/step_1000 \
  --datasets hotpot,squad,nq \
  --joule_lambda 3.0e-4 \
  --learning_rate 1.5e-6 \
  --min_lr 5.0e-7 \
  --warmup_updates 12 \
  --kl_coef 0.0015 \
  --gradient_accum 8 \
  --start_step 1000 \
  --total_steps 3000 \
  --save_steps 1500,2000,2500,3000 \
  --no-force-trajectory \
  --use-action-mask \
  --seed 42)

# 3. High Penalty / Thrifty Operating Point (lambda = 1.8e-3)
JOB_HIGH=$(sbatch --parsable hpc/run_05_train_grpo.sbatch \
  --run_name thrifty-rag-v14-smdp-18e4-p2 \
  --output_dir models/thrifty-rag-v14-smdp-18e4-p2 \
  --resume_from models/thrifty-rag-pub-2e6-p1/step_1000 \
  --datasets hotpot,squad,nq \
  --joule_lambda 1.8e-3 \
  --learning_rate 1.5e-6 \
  --min_lr 5.0e-7 \
  --warmup_updates 12 \
  --kl_coef 0.0015 \
  --gradient_accum 8 \
  --start_step 1000 \
  --total_steps 3000 \
  --save_steps 1500,2000,2500,3000 \
  --no-force-trajectory \
  --use-action-mask \
  --seed 42)

# 4. Final Live-CodeCarbon N=200 Pareto Evaluation (depends on all 3 Stage 2 runs)
sbatch --time=36:00:00 --dependency=afterok:${JOB_LOW}:${JOB_MED}:${JOB_HIGH} \
  hpc/run_06_eval_checkpoints.sbatch \
  --datasets hotpot squad nq \
  --num_samples 200 \
  --seed 42 \
  --use-action-mask \
  --output_json results/eval_thrifty_rag_v14_pareto.json \
  --checkpoints \
    models/thrifty-rag-pub-2e6-p1/step_1000 \
    models/thrifty-rag-v14-smdp-1e4-p2/step_2000 \
    models/thrifty-rag-v14-smdp-1e4-p2/step_3000 \
    models/thrifty-rag-v14-smdp-1e4-p2/best \
    models/thrifty-rag-v14-smdp-3e4-p2/step_2000 \
    models/thrifty-rag-v14-smdp-3e4-p2/step_3000 \
    models/thrifty-rag-v14-smdp-3e4-p2/best \
    models/thrifty-rag-v14-smdp-18e4-p2/step_2000 \
    models/thrifty-rag-v14-smdp-18e4-p2/step_3000 \
    models/thrifty-rag-v14-smdp-18e4-p2/best
```

### Phase 14b Follow-Up: Narrowing the Adaptive Cliff & Unlocking `[2 -> 0]` (Jobs `71322`–`71324`)
* **Phase 14a Mid-Run Findings (`71194`–`71196`):**
  * `71195` (`3.0e-4`, completed in `9h 08m`) and `71196` (`1.8e-3`, step `2645/3000`) both converged to `100% [2 -> 1]` (`268.8 J`, `0%` multi-hop, `0–3` timeouts). `3.0e-4` was just past the multi-hop phase-transition cliff, while `1.8e-3` remained below the `[2 -> 0]` break-even under $e^{-\lambda E}$ and inherited Stage 1's pruned `<4%` `2 -> 0` prior.
  * `71194` (`1.0e-4`, step `1746/3000`) confirmed genuine **query-/dataset-aware routing** during transition (`step 1700`: Hotpot `6/10` MH > NQ `2/4` MH > SQuAD `1/6` MH, matching `70401/best` @ step `1750`), but is still climbing toward `3 -> 3 -> 3` spam.
* **Proactive Follow-Up Jobs Submitted (replacing `71197`):**
  * **`71322` (`thrifty-rag-v14-smdp-18e5-p2`, $\lambda_J = 1.8\text{e-4}$ from `2e6-p1/step_1000`):** Splits the exact `[1.0e-4, 3.0e-4]` cliff so IRCoT wins on Hotpot/NQ while `[2 -> 1]` wins on SQuAD and `3`-spam loses on all 3 datasets (`save_steps=1500,1750,2000,2500,3000`).
  * **`71323` (`thrifty-rag-v14-smdp-4e3-sft`, $\lambda_J = 4.0\text{e-3}$ from `models/green-rag-sft-v1`, steps `0 -> 2000`):** True ultra-thrifty point where `[2 -> 0]` (`~140 J`) beats `[2 -> 1]` on SQuAD and easy queries while keeping `[0]` Direct SLM strictly negative (zero cowardice), starting from SFT so `2 -> 0` has live exploration probability.
  * **`71324` (`06_eval_checkpoints`, `36h`, `afterok:71194:71322:71323`):** Evaluates all 7 static baselines + SFT + 9 checkpoints across the full spectrum (`4e3-sft/step_2000,best`, `3e4-p2/step_3000`, `18e5-p2/step_2000,3000,best`, `1e4-p2/step_2000,3000`, `5e5-p2/best`) into `results/eval_thrifty_rag_v14_pareto.json`.
* **Completed `71324` Live-CodeCarbon `N=600` (`200 × 3`) Macro-Average Summary:**
  * Static baselines (`0 J` router): `[2->0]` `21.83% @ 110.7 J` | `[2->1]` `36.00% @ 292.9 J` | `[3->1]` `36.33% @ 398.5 J` | **Fixed IRCoT** `41.17% (F1 48.55%) @ 677.2 J` | Fixed Decompose `34.50% @ 6,816.9 J` | Offline Optimal `57.67% @ 360.6 J`.
  * Learned policies (incl. live router J): `4.0e-3/step_2000` `24.67% @ 198.5 J (rtr 60 J)` | `3.0e-4/step_3000` `36.17% @ 316.9 J (rtr 62 J)` | `1.8e-4/step_2000` `36.50% @ 351.8 J (rtr 67 J)` | `1.8e-4/best` **`43.00% (EM 39.83%, F1 50.13%) @ 1,652.2 J (rtr 426 J)`** | `1.0e-4/step_3000` **`43.67% (F1 51.12%) @ 1,874.3 J (rtr 461 J)`**.
  * **Key diagnosis:** Learned multi-hop policies beat Fixed IRCoT on all 3 datasets (`+1.83%` to `+2.50%` macro Acc), but live router energy exploded from `30 J/step` (2-step) to `65 J/step` (7-step) due to full re-prefill of 30+ docs on every turn while offline `cost_table.json` priced steps flat—creating a gap between `352 J` and `1,652 J`.

---

## Phase 15 (v15): Append-Only KV-Cache Router, Context-Length-Aware Offline Energy, Minimal Structural Mask & Unified GRPO-Zero / GRPO-SFT Core

### Architecture & Code Refactors
1. **Append-Only Lossless Prompt + Prefix KV-Cache Reuse (`src/agent/prompts.py`, `src/rl/grpo_core.py`, `scripts/06_eval_checkpoints.py`):**
   * Rewrote `format_state_for_prompt` as a strict append-only multi-turn serialization (action menu + `Goal` emitted once; each retrieved document emitted in full exactly once on the step it was added) paired with token-prefix-verified `KVCachedRouterSession` (`past_key_values` reuse). Preserves 100% of retrieved evidence while eliminating quadratic multi-step router re-prefill (~2–2.6× lower multi-hop router energy).
2. **Context-Length-Aware Offline Energy (`src/env/cost_table.py`, `src/env/engine.py`):**
   * Scaled offline worker prefill energy above the 5-doc calibration baseline (`+2.5%/doc` LLM, `+1.5%/doc` SLM) and KV-cached router step energy (`0.35 + 0.34*new_docs + 0.025*total_docs`), calibrated directly from `71324`'s live single-GPU telemetry.
3. **Minimal Structural & Horizon Execution Mask (`src/agent/actions.py`):**
   * Consolidated the 3 duplicated copies into `src/agent/actions.py` and trimmed it to 4 minimal rules: (1) mask reserved `8` (`FAIL`), (2) force `[0, 1]` when `steps_remaining <= unanswered_subqueries + 1`, (3) mask `[6, 7]` when `steps_remaining <= 2`, and (4) mask `[6, 7]` while an active subquery plan exists (prevents overwriting `state["subqueries"]`). Post-subquery reasoning and `4 -> 5` / `5 -> 4` reasoning escalation remain fully unlocked.
4. **Unified GRPO Core (`src/rl/grpo_core.py`):**
   * Unified `05_train_grpo.py` (SFT warm-start) and `05b_train_grpo_zero.py` (SFT-free base Instruct) on one shared engine so GRPO-Zero vs. GRPO-SFT ablations are guaranteed bit-for-bit identical in reward, energy model, mask, KL, LR schedule, and eval metrics.

### Launch Plan: Compute-Matched 3,000-Step GRPO-Zero Smoke Test (`hpc/run_05b_train_grpo_zero.sbatch`)
* **Smoke Test v15a (`72167`, cancelled after 12h):** LM-head GRPO-Zero without zero-init head (`lr=2.5e-6`, `grad_accum=8`). Ran cleanly (confirming zero bugs in KV-cache, doc-scaled energy, and unified `grpo_core`), but base `Qwen2.5-3B-Instruct`'s LM head exhibited a `~90%` zero-shot prior for `[6] DECOMPOSE_LLM` (`3,400 J`, `35` steps/hr, `KL=0.011` at step 414).
* **Smoke Test v15b (`72252`, commit `7e4c2f9`, PASSED at step `533 / 3,000`, `5h 46m`, then cancelled for Tier-1 Decompose upgrade):**
  * Ported the **zero-initialized 9-action linear head** (`action_head.pt`, `weight=0`, `bias=0`, exact uniform `1/8` start, bypassing the 152k LM head inside `KVCachedRouterSession`) and full GRPO-Zero optimizer hyperparameters from `origin/feat/grpo-zero-hyperparams` (`6d70eb5`): `lr=1.0e-5`, `head_lr_mult=5.0` (`5.0e-5`), cosine → `min_lr=1.0e-6`, `warmup=5%` (`37` updates), `kl_coef=0.001` vs exact uniform over valid actions (decoupled on all-pass groups), `clip_eps=0.2`, `temp=1.0`, `G=4`, `grad_accum=4`, `AdamW(betas=(0.9,0.999))`, `max_norm=0.5`, LoRA `r=16, α=32`.
  * **Verified results at step 533:** Throughput reached `~200 steps/hr` (`~16–18h` for 3,000 steps), train `Acc` jumped `25.2% → 46.0%`, `Mean J` dropped `2,621 J → 488–635 J`, `KL` stabilized at `0.50–0.56` (`70–80%` active groups), greedy eval broke out of early warmup loops (`15.00 → 2.65–3.70` steps, `best/` @ step 450: `Eval R=+0.1983`, `Acc=30.0%` (`hotpot=50%`, `nq=25%`), `521 J`, `75%` MH), and `step_500/action_head.pt` saved cleanly.
* **v15c Upgrade (Before Launching Full 4-Point Sweep):**
  * **Tier 1 Decomposition Fixes (`src/agent/workers.py`, `src/env/engine.py`, `src/env/state.py`):** Injected filtered `Resolved Sub-Tasks` into both `RET_KEY` and `RET_VEC` query generators for bridge-entity substitution (`#1`), updated `generate_plan` to emit minimal 1–3 bridge-aware sub-questions (capped at `<=3` in `engine.py`, skipping facts already in retrieved docs), filtered refusal sub-answers out of `### COMPLETED SUB-TASKS`, and tagged retrieved docs with `subquery_id` for focused sub-query extraction.
  * **KV-Cache-Safe Step-Header State Cues (`src/agent/prompts.py`, `src/env/engine.py`):** Emitted frozen monotonic cues on each append-only step header (`[Step k/15 | Docs: N]` and `| Sub-task i/m: ...` / `| Sub-tasks: m/m done — synthesize final answer`) while preserving the 100% strict prefix KV-cache invariant (`23/23` unit tests passing).
  * **Next Steps:** Run a 5-min 30-query HPC decomposition benchmark comparing `[6->3->5->1...]`, `[6->3->1...]`, and `[6->2->1...]`, re-calibrate `01c_calibrate.py` (~15 min), and launch the 4-point GRPO-Zero sweep (`8e-5`, `2.5e-4`, `1e-3`, `4e-3`) + append-only `03_train_sft`.
```bash
# GRPO-Zero Smoke Test & Mid-Pareto Run v15b (Job 72252)
sbatch hpc/run_05b_train_grpo_zero.sbatch \
  --run_name thrifty-rag-v15-grpo-zero-head-25e5 \
  --output_dir models/thrifty-rag-v15-grpo-zero-head-25e5 \
  --datasets hotpot,squad,nq \
  --joule_lambda 2.5e-4 \
  --learning_rate 1.0e-5 \
  --head_lr_mult 5.0 \
  --min_lr 1.0e-6 \
  --kl_coef 0.001 \
  --clip_eps 0.2 \
  --temperature 1.0 \
  --gradient_accum 4 \
  --start_step 0 \
  --total_steps 3000 \
  --save_steps 500,1000,1500,2000,2500,3000 \
  --no-force-trajectory \
  --use-action-mask \
  --seed 42
```
*(Note: Once `72252` passes the step 300–500 green light, launch the remaining GRPO-Zero $\lambda_J$ points in parallel and run `hpc/run_03_train_sft.sbatch --latest-run-only` (~30 min on existing `02_generate` trajectories) to produce an append-only SFT adapter for the matched GRPO-SFT ablation.)*

---

### Phase 15c / 15d Completed Sweep & Live Single-GPU Pareto Evaluation (Commits `78f9d02`, `f45aaf8` | Jobs `72359`–`72828`)

#### Supporting Runs & Ablations
* **`72377` (`01c_calibrate`, `00:16:22`, COMPLETED `0:0`):** Refreshed `data/meta/cost_table.json` under Tier-1 Decomposition (`GEN_SLM` `48–79 J`, `GEN_LLM` `152–212 J`, `RET_KEY` `47–50 J`, `RET_VEC` `141–174 J`, `RSN_SLM` `88–94 J`, `RSN_LLM` `999–1,256 J`, `DEC_LLM` `341–433 J`, `DEC_RSN` `1,160–1,273 J`).
* **`72360` (`03_train_sft`, `00:16:34`, COMPLETED `0:0`):** Trained append-only KV-cache SFT warm-start (`88.0%` token acc) → `models/thrifty-rag-sft-v15`.
* **`72359` & `72452` (Decomposition Pilot & Prompt Ablations, `N=30` / `N=45`):** Validated lean `[6 -> 3 -> 1 ...]` (dropping redundant per-subquery `[5] RSN_LLM`) as the strongest decomposition baseline (`5.1×` cheaper than v14's `6,817 J`); updated `rollout_fixed_policy("fixed_decompose")` in `scripts/06_eval_checkpoints.py` (commit `f45aaf8`).
* **Vanilla GRPO-Zero (`72378`–`72381`, commit `78f9d02`):**
  * `72379` (`2.5e-4`, `09:20:00`) collapsed to `100% [2 -> 1]`; `72380` (`1.0e-3`, `06:10:00`) and `72381` (`4.0e-3`, `04:14:00`) collapsed to `100% [2 -> 0]`; `72378` (`8.0e-5`, cancelled @ step `908`) fell into 14-step `[2]` retrieval spam.
* **DAPO GRPO-Zero Salvage (`72522`–`72523`, commit `f45aaf8` — `B=1, G=8, accum=8, head_lr_mult=2.0, kl_coef=0.0, ent_coef=0.005, clip_eps=0.2, clip_eps_high=0.28`):**
  * `72523` (`2.5e-4`, `30:07:12`, COMPLETED `0:0`): Cured entropy collapse (`61%` active groups, `Ent=0.57`) and recovered adaptive routing, but never learned `[4] RSN_SLM` and looped on `17.7%` of eval queries (`5.80` avg steps). `72522` (`1.0e-4`) cancelled @ step `1,463` (`14.45`-step retrieval loops).
* **v15c GRPO-SFT Main Sweep (`72524`–`72527`, commit `f45aaf8`, from `models/thrifty-rag-sft-v15`, Dr. GRPO `lr=1.5e-6`, `kl_coef=0.0015`, `clip_eps=0.1`, `accum=8`, `3,000` steps):**
  * `72527` (`3.0e-3`, `07:16:00`), `72526` (`6.0e-4`, `13:18:00`), `72524` (`2.5e-4`, `16:49:00`), `72525` (`1.0e-4`, `25:17:10`) — **all 4 COMPLETED `0:0`** with `0.0%` eval timeouts.

#### Completed `72828` (`06_eval_v15c_pareto`, `06:55:32`, COMPLETED `0:0`) Live Single-GPU CodeCarbon Summary (`N = 600 = 200 × 3`, `seed = 42`)
Output: `results/eval_thrifty_rag_v15c_pareto.json` | Publication Figures: `results/advisor_plots/01_pareto_macro_v15c.png`–`05_ablation_sft_vs_zero_dapo_v15c.png`.

| Policy (Strictly Final `step_3000` Checkpoints) | Macro Acc | EM | F1 | Total J | Router J (% tot) | Worker J | Avg Steps | MH% | Hotpot | SQuAD | NQ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Direct SLM `[0]` | 8.83% | 8.50% | 10.97% | 35.7 J | 0.0 J (0%) | 35.7 J | 1.00 | 0.0% | 13.0% | 3.5% | 10.0% |
| Direct LLM `[1]` | 18.50% | 17.83% | 23.50% | 91.4 J | 0.0 J (0%) | 91.4 J | 1.00 | 0.0% | 26.5% | 10.0% | 19.0% |
| Fixed `[2 -> 0]` (Key→SLM) | 21.67% | 19.50% | 26.84% | 104.2 J | 0.0 J (0%) | 104.2 J | 2.00 | 0.0% | 27.0% | 22.0% | 16.0% |
| Fixed `[2 -> 1]` (Key→LLM) | 35.67% | 32.67% | 42.40% | 279.6 J | 0.0 J (0%) | 279.6 J | 2.00 | 0.0% | 48.0% | 32.0% | 27.0% |
| Fixed `[3 -> 1]` (Vec→LLM) | 36.00% | 33.50% | 42.75% | 392.3 J | 0.0 J (0%) | 392.3 J | 2.00 | 0.0% | 44.0% | 28.0% | 36.0% |
| Iterative Multi-Hop (`Fixed IRCoT`) | 41.17% | 37.33% | 48.63% | 654.6 J | 0.0 J (0%) | 654.6 J | 4.00 | 100.0% | 51.5% | 32.5% | 39.5% |
| Lean `Fixed Decompose` `[6->3->1...]` | 36.67% | 33.33% | 44.00% | 1,493.8 J | 0.0 J (0%) | 1,493.8 J | 5.80 | 100.0% | 45.5% | 23.0% | 41.5% |
| **Offline Optimal (Waterfall Oracle)** | **57.50%** | **52.67%** | **57.81%** | **169.3 J** | 0.0 J (0%) | 169.3 J | 1.57 | 6.8% | 66.0% | 48.0% | 58.5% |
| SFT Warm-Start (`thrifty-rag-sft-v15`) | 21.67% | 19.50% | 26.84% | 144.3 J | 44.2 J (31%) | 100.1 J | 2.00 | 0.0% | 27.0% | 22.0% | 16.0% |
| **v15c GRPO-SFT `λ=3.0e-3` (`step_3000`)** | **36.00%** | 33.00% | 42.92% | **304.2 J** | 50.7 J (17%) | 253.5 J | 2.00 | 0.0% | 48.0% | 32.0% | 28.0% |
| **v15c GRPO-SFT `λ=6.0e-4` (`step_3000`)** | **39.50%** | 35.67% | 47.30% | **584.0 J** | 80.2 J (14%) | 503.8 J | 3.20 | 61.2% | 48.0% | **34.0%** | 36.5% |
| **v15c GRPO-SFT `λ=2.5e-4` (`step_3000`)** | **41.17%** | 37.33% | 48.70% | **764.2 J** | 98.3 J (13%) | 666.0 J | 4.08 | 100.0% | **51.5%** | 32.5% | 39.5% |
| **v15c GRPO-SFT `λ=1.0e-4` (`step_3000`)** | **42.67%** | **39.00%** | **49.72%** | **1,224.7 J** | 148.3 J (12%) | 1,076.4 J | 6.53 | 100.0% | 50.5% | **34.5%** | **43.0%** |
| Vanilla GRPO-Zero `λ=4.0e-3` (`step_3000`) | 21.50% | 19.33% | 26.78% | 145.4 J | 46.2 J (32%) | 99.3 J | 2.00 | 0.0% | 27.0% | 22.0% | 15.5% |
| Vanilla GRPO-Zero `λ=2.5e-4` (`step_3000`) | 36.17% | 33.00% | 43.11% | 295.6 J | 46.9 J (16%) | 248.7 J | 2.00 | 0.0% | 49.0% | 32.0% | 27.5% |
| **DAPO GRPO-Zero `λ=2.5e-4` (`step_3000`)** | **40.67%** | 37.67% | 48.36% | **753.9 J** | 132.1 J (18%) | 621.8 J | 5.80 | 59.2% | 48.0% | **38.0%** | 36.0% |

#### Key Scientific Findings (`72828`)
1. **Prefix KV-Cache Slashed Live Router Energy `3.1×–4.5×`:** Compared to Phase 14 (`71324`), multi-hop router overhead fell from `439.8 J → 98.3 J` (`-77.6%`, `4.5×` cut) at 4-step multi-hop and `461.3 J → 148.3 J` (`-67.9%`, `3.1×` cut) at 6.5-step multi-hop — closing v14's `317 J → 1,726 J` dead zone cleanly.
2. **Tier-1 Decomposition + Lean `[6->3->1...]` Cut `Fixed Decompose` Energy `4.56×` & Boosted Accuracy:** `34.50% @ 6,817 J` (v14) → `36.67% @ 1,494 J` (v15c, NQ `41.5%`). Still, on full `N=600`, `Fixed Decompose` trails `Fixed IRCoT` (`41.17% @ 655 J`) on HotpotQA and SQuAD-Open, explaining why RL policies rationally favor iterative `[2->4->3->...]` reasoning over unconditional splitting.
3. **Strictly Monotonic, Zero-Timeout Final-Checkpoint Frontier:** All 4 final `step_3000` GRPO-SFT checkpoints (`304 J → 584 J → 764 J → 1,225 J`; `36.0% → 39.5% → 41.2% → 42.7%`) outperform mid-training `best` checkpoints (`25e5/best`: `41.0% @ 872 J`, `1e4/best`: `41.7% @ 968 J`). `λ=1.0e-4` achieves the highest accuracy of any non-oracle policy (`42.67%`, NQ `43.0%`), wins expected SMDP reward outright at low $\lambda_J$ (`0.344` vs IRCoT `0.340` at $\lambda=5\text{e-5}$), and strictly Pareto-dominates `Fixed Decompose` on every dataset (`+6.0 pp` Acc, `-18%` total energy). `λ=6.0e-4` achieves genuine per-query adaptive gating (`39.50% @ 584 J`, `-11%` cheaper than IRCoT, `40.0%` SQuAD / `39.5%` NQ accuracy on early-stopped `[2->1]` queries).
4. **3-Way RL Ablation at Matched $\lambda_J=2.5\text{e-4}$:** Vanilla GRPO-Zero collapses to `[2->1]` (`36.17%`, `0%` MH). Steelmanned DAPO GRPO-Zero rescues adaptive routing (`40.67% @ 754 J`, standout `38.0%` on SQuAD with `84.9%` escalation precision), proving RL from scratch can learn query-conditional gating—but without SFT priors it fails to discover `[4] RSN_SLM` bridge reasoning (`-3.5 pp` Hotpot, `-3.5 pp` NQ), loops on `17.7%` of queries (`5.80` steps, `132 J` router), and costs `1.8×` more GPU-hours (`30.1h` vs `16.8h`).
5. **Remaining Bottleneck (3B Router Tax):** Even with KV-cache, the `3B` Director costs `51–148 J/query`, which explains why static `0 J`-router baselines narrowly edge `GRPO-SFT` in live total `E[R]` at $\lambda=2.5\text{e-4}$ (`0.291` vs `0.281`) and $\lambda=6.0\text{e-4}$ (`0.237` vs `0.218`) despite `GRPO-SFT` being strictly competitive on worker-only energy (`504 J` vs `655 J` for `6e-4`). Distilling the router to a `0.5B–1.5B` backbone is the highest-leverage next step.

---

## Phase 16 (v16): Multi-Backbone Director Scaling (`0.5B` vs `1.5B` vs `3B`) & DAPO + SFT (`2×2` RL Ablation) (Commit `356ded8` | Jobs `72962`–`72969`)

### Architecture & Infrastructure Changes (`356ded8`)
* **Dynamic Per-Backbone Cost Tables (`src/env/cost_table.py`, `scripts/05_train_grpo.py`):** Resolved `COST_TABLE_PATH` dynamically (`--cost_table_path`) so `0.5B`, `1.5B`, and `3B` runs train in parallel against their own calibrated router costs without file collisions.
* **Fast Router-Only Calibration (`src/oracle/calibrator.py`, `scripts/01c_calibrate.py`):** Added `--router-only`, `--director-model`, `--sft-adapter`, and `--base-cost-table` to reuse calibrated worker costs from `data/meta/cost_table.json` and profile only the new Director forward pass (~1–4 min per backbone).
* **Automatic Multi-Backbone Loading (`scripts/05_train_grpo.py`, `scripts/06_eval_checkpoints.py`):** Auto-detects `base_model_name_or_path` from `<ckpt>/adapter_config.json` and swaps Director backbones/tokenizers cleanly inside a single evaluation job (`25/25` unit tests passing).

### Prep Runs & Calibrated Director Scaling (`72963`, `72964`, `72966`, `72967`)
* **`72963` (`03_train_sft` `1.5B`, `00:12:07`, COMPLETED `0:0`):** Trained append-only SFT on `Qwen/Qwen2.5-1.5B-Instruct` (`~87%` token acc) → `models/thrifty-rag-sft-v15-1.5b`.
* **`72964` (`01c_calibrate --router-only` `1.5B`, `00:04:25`, COMPLETED `0:0`):** `router_decision = 8.24 J` (`35.1 ms`, `234.5 W`, **`1.86×` cheaper** than `3B`'s `15.30 J`) → `data/meta/cost_table_1.5b.json`.
* **`72966` (`03_train_sft` `0.5B`, `00:05:07`, COMPLETED `0:0`):** Trained append-only SFT on `Qwen/Qwen2.5-0.5B-Instruct` → `models/thrifty-rag-sft-v15-0.5b`.
* **`72967` (`01c_calibrate --router-only` `0.5B`, `00:00:45`, COMPLETED `0:0`):** `router_decision = 5.86 J` (`39.9 ms`, `146.9 W`, **`2.61×` cheaper** than `3B`) → `data/meta/cost_table_0.5b.json`.

### Matched `λ = 2.5e-4` DAPO + SFT Scaling Runs & Live `N = 600` Evaluation (`72962`, `72965`, `72968`, `72969`)
All 3 backbones trained with identical DAPO-style hyperparameters: `--joule_lambda 2.5e-4`, `--batch_size 1 --num_generations 8 --gradient_accum 8`, `--clip_eps 0.2 --clip_eps_high 0.28`, `--ent_coef 0.003`, `--kl_coef 0.0005`, `--learning_rate 1.5e-6 --min_lr 5.0e-7`, `3,000` steps, `--no-force-trajectory --use-action-mask --seed 42`.
* **`72962` (`3B`, `18:27:59`), `72965` (`1.5B`, `12:48:20`), `72968` (`0.5B`, `07:21:09`):** All COMPLETED `0:0`.
* **`72969` (`06_eval_v16_scaling`, `03:11:03`, COMPLETED `0:0`):** Output `results/eval_thrifty_rag_v16_dapo_sft_scaling.json` (identical `N=600 = 200 × 3`, `seed=42`, `0.0%` timeouts across all policies).

| Policy (`step_3000` Final, matched `λ=2.5e-4`) | Macro Acc | EM | F1 | Total J | Router J | Worker J | Steps | MH% | HP / SQ / NQ | **`E[R(2.5e-4)]`** | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed `[2 -> 1]` (`0 J` rtr, ref `72828`) | 35.67% | 32.67% | 42.40% | 279.6 J | 0.0 J | 279.6 J | 2.00 | 0.0% | 48.0 / 32.0 / 27.0 | `0.2683` | — |
| Fixed IRCoT (`0 J` rtr, ref `72828`) | 41.17% | 37.33% | 48.63% | 654.6 J | 0.0 J | 654.6 J | 4.00 | 100.0% | 51.5 / 32.5 / 39.5 | `0.2907` | — |
| SFT `1.5B` (`thrifty-rag-sft-v15-1.5b`) | 22.83% | 20.83% | 27.93% | 154.5 J | 34.7 J | 119.8 J | 1.91 | 0.0% | 30.0 / 22.5 / 16.0 | `0.1425` | 0.2h |
| SFT `0.5B` (`thrifty-rag-sft-v15-0.5b`) | 25.00% | 22.67% | 30.83% | 179.0 J | 32.6 J | 146.4 J | 2.00 | 0.0% | 30.0 / 27.5 / 17.5 | `0.1641` | 0.1h |
| v15c Dr. GRPO-SFT `3B` (`72524`) | 41.17% | 37.33% | 48.70% | 764.2 J | 98.3 J | 666.0 J | 4.08 | 100.0% | **51.5** / 32.5 / 39.5 | `0.2812` | 16.8h |
| **v16 DAPO-SFT `0.5B` (`72968`)** | 35.83% | 32.67% | 42.93% | **277.5 J** | **30.7 J** | 246.7 J | 2.00 | 0.2% | 49.0 / 31.5 / 27.0 | `0.2702` | **7.4h** |
| **v16 DAPO-SFT `1.5B` (`72965`) ★** | **40.33%** | **37.00%** | **47.49%** | **539.4 J** | **54.3 J** | **485.0 J** | **3.16** | **57.8%** | **50.5 / 32.0 / 38.5** | **`0.2928` (BEST)** | **12.8h** |
| **v16 DAPO-SFT `3B` (`72962`)** | **41.67%** | **37.50%** | **48.64%** | 814.3 J | 96.3 J | 718.0 J | 4.45 | 100.0% | 50.0 / **34.0** / **41.0** | `0.2816` | 18.5h |

#### Key Scientific Findings (`72969`)
1. **First Learned Policy to Strictly Beat ALL Static Baselines on Live Total `E[R]` at Mid-$\lambda$:** `v16 DAPO-SFT 1.5B` achieves **`E[R(2.5e-4)] = 0.2928`** > `Fixed IRCoT` (`0.2907`) > `3B DAPO-SFT` (`0.2816`) > `3B Dr. GRPO-SFT` (`0.2812`) > `Fixed [2->1]` (`0.2683`), cutting total live energy **`-17.6%` vs `Fixed IRCoT`** (`539.4 J` vs `654.6 J`, `-27.2%` on HotpotQA) even after paying `54.3 J` of live router overhead, and strictly Pareto-dominating `v15c 3B 6e-4` (`39.50% @ 584.0 J`).
2. **Genuine 4-Tool Query- & Dataset-Conditional Routing (`1.5B`):** Learned `[1]`, `[2->1]`, `[3->1]`, and `[2->4->3->1]` with `+9.3 pp` to `+19.5 pp` early-exit accuracy (`57.3%` Hotpot, `51.5%` SQuAD, `38.7%` NQ on single-hop exits), autonomously discovered dataset-specific dense retrieval `[3->1]` (`15.5%` NQ vs `8.5%` SQuAD vs `0.5%` Hotpot, matching where `[3->1]` beats `[2->1]` by `+9 pp`), and stayed completely loop-free (`3.16` steps, `0.0%` timeouts).
3. **Inverted-U Director Scaling Law (`0.5B` < `3B` < `1.5B` in `E[R]`):** `0.5B` is under-capacity and collapses to `[2->1]` (`0.2%` MH); `3B` gets highest raw accuracy (`41.67%`, `+0.50 pp` over `v15c 3B` and `Fixed IRCoT`) but loses adaptivity (`100%` MH) and pays `96.3 J` router tax; **`1.5B`** hits the Pareto-optimal sweet spot (`54.3 J` router, `57.8%` adaptive MH, `12.8h` training).

---

## Phase 17 (v17): Intrinsic Exploration Ablation (`UCB`, `PBRS`, `UCB + PBRS`) on `1.5B` Director & Final Pareto Sweep (Commit `1aeddbf` | Jobs `74222`–`74225`+)

### Algorithmic Additions (`1aeddbf`)
* **Option 1 — Annealed Tool-Signature Count UCB (`src/rl/grpo_core.py: ToolSignatureUCB`):** Computes $\beta(t)/\sqrt{N_w(\text{sig}(\tau))+1}$ over a sliding window (`256`) of deduplicated canonical action signatures (collapsing consecutive repeats and capping length at `6` so retrieval loops cannot farm novelty), zeroed on timeouts and linearly annealed to `0.0` by `--ucb_anneal_steps 1500`.
* **Option 2 — SMDP Potential-Based Evidence-Gain Shaping (`compute_evidence_potential`, `compute_causal_returns`):** Applies Ng et al. (1999) energy-discounted PBRS $\Delta G^{\text{PBRS}}_{i,t} = \beta(e^{-\lambda_J J_{t:T-1}} \Phi_{\text{eff}}(s_{\text{final}}) - \Phi(s_t))$ with training-only whole-word evidence potential $\Phi(s) \in \{0,1\}$ (ignoring `yes/no`), setting $\Phi_{\text{eff}}=1.0$ on solved trajectories (preserving exact parametric `[0]` > `[2->1]` energy ordering) and `0.0` on timeouts, with a timeout-safe all-failed advantage bound (`26/26` unit tests passing).

### 4-Way Intrinsic Exploration Ablation (`1.5B DAPO-SFT`, Matched `λ = 2.5e-4`, Jobs `74222`–`74225`)
* **`74222` (`UCB 0.04`, `14:16:01`), `74223` (`PBRS 0.08`, `14:24:35`), `74224` (`UCB 0.04 + PBRS 0.08`, `15:03:37`), `74225` (Live `N=600` Eval, `02:57:19`):** All COMPLETED `0:0` (`0.0%` timeouts). Output: `results/eval_thrifty_rag_v17_intrinsic_1.5b.json`.

| Policy (`1.5B step_3000`, `λ=2.5e-4`, `N=600`) | Macro Acc | EM | F1 | Total J | Router J | Worker J | Steps | MH% | HP / SQ / NQ | **`E[R(2.5e-4)]`** | **`E[R(1e-4)]`** | **`E[R(5e-5)]`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed IRCoT (`0 J` rtr, ref `72828`) | 41.17% | 37.33% | 48.63% | 654.6 J | 0.0 J | 654.6 J | 4.00 | 100.0% | 51.5 / 32.5 / 39.5 | `0.2907` | `0.3267` | `0.3396` |
| v16 `1.5B` None (`72965`) | 40.33% | 37.00% | 47.49% | **539.4 J** | 54.3 J | **485.0 J** | 3.16 | 57.8% | 50.5 / 32.0 / 38.5 | `0.2928` | `0.3225` | `0.3329` |
| v17 `1.5B` + UCB (`74222`) | 39.33% | 36.00% | 46.13% | 551.2 J | **51.9 J** | 499.3 J | 2.92 | 43.8% | 50.5 / 30.0 / 37.5 | `0.2820` | `0.3116` | `0.3220` |
| v17 `1.5B` + PBRS (`74223`) | 41.33% | 37.50% | 48.40% | 708.9 J | 76.4 J | 632.5 J | 3.77 | 88.0% | 51.5 / 32.5 / 40.0 | `0.2875` | `0.3264` | `0.3403` |
| **v17 `1.5B` + UCB + PBRS (`74224`) ★** | **42.33%** | **38.33%** | **49.17%** | **665.3 J** | 71.8 J | **593.5 J** | **3.57** | **78.7%** | **52.5 / 33.0 / 41.5** | **`0.3008`** | **`0.3384`** | **`0.3518`** |

#### Key Scientific Findings (`74225`)
1. **Super-Additive `UCB + PBRS` Synergy Breaks `E[R] > 0.300` & Beats `Fixed IRCoT` on All 3 Datasets:** `v17 1.5B + UCB + PBRS` (`step_3000`) beats `Fixed IRCoT` on HotpotQA (`52.5%` vs `51.5%`, **and strictly cheaper**: `547.7 J` vs `561.5 J`, with **`72.0%`** early-exit accuracy on 50 `[2->1]` queries!), SQuAD-Open (`33.0%` vs `32.5%`), and NQ-Open (`41.5%` vs `39.5%`, routing `21.5%` to `[3->1]` and tying `Fixed Decompose` at `2.07×` less energy). It achieves **`+2.00 pp`** over `None`, **`+3.00 pp`** over `UCB` alone, **`+1.00 pp` & `-44 J`** over `PBRS` alone, and matches `v15c 3B 1e-4` accuracy (`42.33%` vs `42.67%`) at **`-45.7%` lower live energy (`665 J` vs `1,225 J`)**.
2. **Mechanistic Complementarity:** `UCB` alone expands `[3->1]` exploration broadly (`36.5%` NQ, `19.5%` SQuAD) without evidence filtering (`-1.0 pp`); `PBRS` alone boosts accuracy (`+1.0 pp`) but over-commits to multi-hop (`88%` MH, `709 J`). Combined, `UCB` keeps `[3->1]` and early-exit `[2->1]` alive while `PBRS` filters them by genuine evidence discovery.

### Phase 17b: `1.5B` `UCB + PBRS` Pareto Sweep & `1.5B` GRPO-Zero + `UCB + PBRS` Ablation (Jobs `74844`–`74848`)
* **Training Runs (all COMPLETED `0:0`, `3,000` steps, `0.0%` eval timeouts):**
  * **`74844`** (`1.5B` SFT + UCB + PBRS, `λ = 1.0e-4`, `20:02:32`), **`74845`** (`λ = 6.0e-4`, `12:38:03`), **`74846`** (`λ = 3.0e-3`, `09:51:08`).
  * **`74847`** (`1.5B` **GRPO-Zero** + UCB + PBRS, `λ = 2.5e-4`, zero-init 9-action head, `kl=0.0`, `ent=0.005`, `31:22:36`).
* **`74848` (`06_eval_v17_pareto`, `03:01:40`, COMPLETED `0:0`):** Live single-GPU CodeCarbon `N=600` (`200 × 3`, `seed=42`) evaluation → `results/eval_thrifty_rag_v17_1.5b_pareto_and_zero.json` (with exact per-query `E[R(λ)]` below):

| Policy (`1.5B step_3000`, `N=600`) | Macro Acc | EM | F1 | Total J | Router J | Worker J | Steps | MH% | HP / SQ / NQ | Exact `E[R(2.5e-4)]` | Exact `E[R(1e-4)]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed `[2 -> 1]` (`0 J` rtr, ref `72828`) | 35.67% | 32.67% | 42.40% | 279.6 J | 0.0 J | 279.6 J | 2.00 | 0.0% | 48.0 / 32.0 / 27.0 | `0.2707` | `0.2835` |
| Fixed IRCoT (`0 J` rtr, ref `72828`) | 41.17% | 37.33% | 48.63% | 654.6 J | 0.0 J | 654.6 J | 4.00 | 100.0% | 51.5 / 32.5 / 39.5 | `0.2927` | `0.3276` |
| v17 `1.5B` SFT + U+P `λ=3.0e-3` (`74846`) | 35.00% | 31.83% | 41.77% | 277.2 J | 35.4 J | 241.9 J | 1.97 | 0.0% | 46.5 / 31.5 / 27.0 | `0.2637` | `0.2763` |
| v17 `1.5B` SFT + U+P `λ=6.0e-4` (`74845`) | 36.17% | 33.00% | 42.93% | 284.4 J | 36.5 J | 247.9 J | 2.00 | 0.0% | 48.0 / 31.5 / 29.0 | `0.2746` | `0.2884` |
| **v17 `1.5B` SFT + U+P `λ=2.5e-4` (`74224`) ★** | **42.33%** | 38.33% | 49.17% | 665.3 J | 71.8 J | 593.5 J | 3.57 | 78.7% | **52.5** / 33.0 / 41.5 | **`0.3045`** | **`0.3399`** |
| v17 `1.5B` SFT + U+P `λ=1.0e-4` (`74844`) | 42.17% | 38.33% | **49.36%** | 760.4 J | 74.2 J | 686.2 J | 3.97 | 94.5% | 52.0 / 32.0 / **42.5** | `0.2940` | `0.3337` |
| **v17 `1.5B` GRPO-Zero + U+P `λ=2.5e-4` (`74847`) ★** | **41.67%** | **39.00%** | **49.32%** | **589.5 J** | **54.9 J** | **534.5 J** | **3.12** | 100.0% | 50.5 / **35.5** / 39.0 | **`0.3025`** | **`0.3350`** |

#### Key Scientific Findings (`74848`)
1. **Breakthrough SFT-Free Discovery (`74847` Strictly Dominates `Fixed IRCoT`):** With zero SFT demonstrations, `1.5B GRPO-Zero + UCB + PBRS` (`step_3000`) cured `v15d 3B`'s `17.7%` looping (`0.8%` step-15 hits, `0.0%` timeouts) and autonomously invented **`[3 -> 2 -> 1]` (`RET_VEC → RET_KEY → GEN_LLM`)** on `582/600` (`97%`) queries — a 3-step Dense-then-Sparse hybrid chain absent from the Waterfall Oracle. It strictly Pareto-dominates `Fixed IRCoT` on **Accuracy (`+0.50 pp`), EM (`+1.67 pp`, `39.00%` best on `1.5B`), F1 (`+0.69 pp`), and live Total Energy (`589.5 J` vs `654.6 J`, `-10.0%`, paired bootstrap `p < 0.0001`)**, achieving standout SQuAD-Open performance (`35.5%` Acc / `34.0%` EM) and exact `E[R(2.5e-4)] = 0.3025` (`-75.8 J` cheaper than `74224` at `-0.0020` `E[R]`).
2. **SFT vs. GRPO-Zero Mechanistic Split:** SFT warm-start (`74224`) enables **query-adaptive multi-tool routing** (`[2->1]`, `[3->1]`, `[2->4->3->1]`, `78.7%` MH, `72%` early-exit precision on HotpotQA) by seeding `[4] RSN_SLM` bridge reasoning; SFT-free RL (`74847`) bypasses `[4] RSN_SLM` (`2.4%` tail actions) and converges onto a lean 3-step hybrid retrieval chain (`[3->2->1]`).
3. **Sharp `1.5B + UCB + PBRS` Phase Transition:** `λ=6.0e-4` (`74845`) crossed past the adaptive cliff (`0%` MH, `284.4 J`, `36.17%`), `λ=3.0e-3` (`74846`) pruned 18 HotpotQA queries to `[1]` without reaching `[2->0]` (`35.00% @ 277.2 J`), and `λ=1.0e-4` (`74844`) achieved the highest NQ accuracy (`42.5%`) but over-escalated SQuAD (`95%` MH, `835 J`). A single fill-in run at `λ=4.0e-4` is queued to capture the `~450–500 J` adaptive knee on `1.5B + UCB + PBRS`.

---

## Phase 18 (v18): Stack-Matched Adaptive/Proxy Baselines & `1.5B` Mid-Knee Fill-In (Commit `dd29a9e` | Jobs `75745`–`75748`)

### Jobs Completed (All `COMPLETED 0:0`, `0.0%` Timeouts)
* **`75745` (`v18_step_proxy`, `27:16:24`):** Bit-for-bit matched to `74224` (`1.5B` SFT + DAPO + UCB + PBRS, `λ=2.5e-4`, `seed=42`) with `--step-cost-proxy 150.0` replacing physical Joules with a flat per-step hop penalty (`1.8×` slower training due to `RSN_LLM` spam).
* **`75746` (`v18_adaptive_rag`, `00:39:00`):** Pre-Execution Complexity Router (Adaptive-RAG-style, `1.5B` LoRA + 3-class head, `511` train / `89` val silver labels across `hotpot,squad,nq`, `59.6%` val acc, `0.533` macro-F1).
* **`75747` (`v17_1.5b_up_4e4`, `13:43:34`):** `1.5B` SFT + UCB + PBRS mid-knee fill-in at `λ = 4.0e-4`.
* **`75748` (`06_eval_v18_base`, `02:26:19`):** Live single-GPU CodeCarbon `N=600` (`200 × 3`, `seed=42`) evaluation → `results/eval_thrifty_rag_v18_baselines.json`:

| Policy (`N=600`, `seed=42`) | Macro Acc | EM | F1 | Total J | Router J | Steps | MH% | HP / SQ / NQ | Exact `E[R(1e-4)]` | Exact `E[R(2.5e-4)]` | Exact `E[R(4e-4)]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Heuristic Cascade (`[2->1] -> IRCoT`, synth.) | 35.67% | 32.67% | 42.47% | 283.9 J | 0.0 J | 2.03 | 0.7% | 48.0 / 32.0 / 27.0 | `0.2835` | `0.2707` | `0.2584` |
| Pre-Exec Complexity Router (`1.5B`, `75746`) | 35.33% | 32.83% | 41.93% | 310.1 J | 16.5 J | 2.14 | 15.8% | 46.5 / 33.5 / 26.0 | `0.2780` | `0.2629` | `0.2486` |
| Zero-Shot SLM Cascade (CRAG-Style) | 40.67% | 37.00% | 47.81% | 716.6 J | 51.9 J | 3.74 | 94.2% | 51.5 / 33.0 / 37.5 | `0.3209` | `0.2847` | `0.2521` |
| Step-Count Proxy RL (`150/step`, `75745`) | 42.00% | 38.50% | **49.41%** | **1,836.9 J** | 89.1 J | 5.06 | 73.7% | **53.0** / 33.5 / 39.5 | `0.3000` | `0.2376` | `0.1941` |
| `v17` `1.5B` SFT + U+P `λ=4.0e-4` (`75747`) | 36.83% | 33.83% | 44.32% | 375.7 J | 35.8 J | 2.42 | 21.0% | 48.0 / 31.0 / 31.5 | `0.2935` | `0.2768` | `0.2610` |
| **`v17` `1.5B` SFT + U+P `λ=2.5e-4` (`74224`) ★** | **42.33%** | 38.33% | 49.17% | **665.3 J** | 71.8 J | 3.57 | 78.7% | 52.5 / 33.0 / **41.5** | **`0.3399`** | **`0.3045`** | `0.2727` |
| **`v17` `1.5B` Zero + U+P `λ=2.5e-4` (`74847`) ★** | 41.67% | **39.00%** | 49.32% | **589.5 J** | 54.9 J | 3.12 | 100.0% | 50.5 / **35.5** / 39.0 | `0.3350` | `0.3025` | `0.2728` |

#### Key Scientific Findings (`75748`) & Baseline Audit
1. **Direct Proof of Hardware-Energy Grounding (`74224` vs. `75745`):** Replacing physical Joules with a scale-matched hop-count proxy (`150/step`) causes energy to explode **`2.76×` (`1,836.9 J` vs. `665.3 J`, `-1,171.6 J`, paired bootstrap `p < 0.0001`)** at *lower* macro accuracy (`42.00%` vs. `42.33%`, `ΔE[R] = +0.0669`, `p < 0.0001`). Because a hop proxy prices `[5] RSN_LLM` (`~1,100 J`) identically to `[4] RSN_SLM` (`~90 J`), the proxy router invoked `[5]` on `14.0%` of all actions (`89/200` SQuAD and `73/200` NQ queries on `[2->4->3->5->3->1]`).
2. **Pre-Execution Complexity Router (`75746`) & Zero-Shot SLM Cascade Audit:** `74224` beats `75746` by `+7.00 pp` (`McNemar z=+3.97`, `ΔE[R]=+0.0417`, `p=0.005`) and strictly dominates the Zero-Shot SLM Cascade (`+1.67 pp`, `-51.3 J`, `p < 0.0001`, `ΔE[R]=+0.0198`, `p=0.024`). Baseline audit also flagged two steelmanning opportunities before the untouched `N=1,500` held-out test run: (a) retrain the Pre-Execution Router on `1,500` train queries (`500/dataset`) with unweighted CE (removing inverse-frequency Class-0 over-routing), and (b) add a **Supervised `1.5B` CRAG-Style Retrieval-Sufficiency Evaluator** (`05d_train_crag_evaluator.py`, single-forward-pass `~12–18 J` with dev-calibrated `(t_low, t_high)` thresholds) alongside the zero-shot SLM grader.
3. **Smooth 5-Point `1.5B + UCB + PBRS` Sweep:** `75747` (`λ=4.0e-4`: `36.83% @ 375.7 J`, `21.0%` MH) bridges `6e-4` (`284 J`) and `2.5e-4` (`665 J`) cleanly and strictly Pareto-dominates `Fixed [3->1]` (`36.00% @ 392.3 J`).







