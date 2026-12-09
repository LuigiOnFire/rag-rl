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
   - Consolidated into `src/agent/actions.py` with the 3 pure structural invariants (no plan-overwrite `{6, 7}`, no deterministic `4/5 -> 4/5` no-ops, `[0, 1]` on plan completion; reserved `8` masked).
2) [DONE] Context-length-aware offline energy (`src/env/cost_table.py`, `src/env/engine.py`) + Append-Only KV-Cache Router (`src/agent/prompts.py`, `src/rl/grpo_core.py`, `scripts/06_eval_checkpoints.py`):
   - Lossless append-only prompt format with token-verified `KVCachedRouterSession` reuse (`past_key_values`), calibrated offline per-doc prefill scaling from `71324`, and unified `src/rl/grpo_core.py` powering both `05_train_grpo.py` and `05b_train_grpo_zero.py`.
3) [NEXT] Launch 3,000-step GRPO-Zero smoke test (`hpc/run_05b_train_grpo_zero.sbatch`), then re-run `03_train_sft` on the append-only prompt format before launching matched GRPO-SFT vs. GRPO-Zero sweeps.
