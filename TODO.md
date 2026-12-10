Okay, let's make my to-do list first.
A) Oracle Classifier
1) Be critical about the new trajectories I have. The last one failed in all cases. We can probably get rid of it. We should go back to my other green search trajectory pool (bigger) and see if there are some other paradigms we can use. We should be critical about what trajectories we put in. This is a crucial choice.
2) Increase the time limit. This is trivial.
B) GRPO Convergence
1) Increase MAX STEPS [done]
2) Fix the document deduplication
3) Review the reward shaping

C) Post-Eval (`71324`) Refactoring & Publication Polish
1) [DONE] Refactor action masking (`get_valid_action_mask` / `build_action_mask`):
   - Consolidated into `src/agent/actions.py` with 4 minimal rules: mask reserved `8`, horizon force `[0, 1]` when `steps_remaining <= unanswered + 1`, horizon mask `[6, 7]` when `steps_remaining <= 2`, and mask `[6, 7]` while an active subquery plan exists.
2) [DONE] Context-length-aware offline energy (`src/env/cost_table.py`, `src/env/engine.py`) + Append-Only KV-Cache Router (`src/agent/prompts.py`, `src/rl/grpo_core.py`, `scripts/06_eval_checkpoints.py`):
   - Lossless append-only prompt format with token-verified `KVCachedRouterSession` reuse (`past_key_values`), calibrated offline per-doc prefill scaling from `71324`, and unified `src/rl/grpo_core.py` powering both `05_train_grpo.py` and `05b_train_grpo_zero.py`.
3) [IN PROGRESS] 3,000-step zero-init-head GRPO-Zero smoke test (`72252`, `hpc/run_05b_train_grpo_zero.sbatch`, `λ = 2.5e-4`), then re-run `03_train_sft` on the append-only prompt format before launching matched GRPO-SFT vs. GRPO-Zero sweeps.

D) Maybe
1) Lightweight GRPO exploration upgrades (only if `72252` shows premature entropy/path collapse by step 300–500):
   - Shift compute from batch to group (`BATCH_SIZE = 1, G = 8` instead of `BATCH_SIZE = 2, G = 4`) for 2x counterfactual paths per query at identical rollout compute.
   - Add DAPO "Clip-Higher" asymmetric PPO clipping (`clip_eps_low = 0.2`, `clip_eps_high = 0.28`) so rare exploratory actions can gain probability faster on surprise wins.
   - Add a tiny always-on entropy floor (`ent_coef ≈ 0.003–0.005`, or avoid decoupling uniform-prior KL on GRPO-Zero all-pass groups) so minority tools (`[0]`, `[4]`, `[5]`, `[6]`) don't get permanently pruned.
   - Avoid intrinsic curiosity / RND (rewards `[3 -> 3 -> 3]` doc-spam), ε-greedy noise, and critic-based UCB/ensembles.
2) KL-free GRPO cleanup (Dr. GRPO / DAPO formulation):
   - Set `kl_coef = 0.0` across both GRPO-Zero (`05b`) and GRPO-SFT (`05`), replacing KL + conditional all-pass KL decoupling with PPO clipping (`clip_eps`) + an explicit tiny entropy bonus (`ent_coef ≈ 0.001–0.003`).
   - Short-circuit the reference-model forward pass in `src/rl/grpo_core.py` when `kl_coef == 0.0` (~30–40% faster backward updates for GRPO-SFT).
