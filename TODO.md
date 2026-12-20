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

D) Maybe (NOW IMPLEMENTED FOR GRPO-ZERO SALVAGE)
1) [DONE] Lightweight GRPO exploration upgrades (`src/rl/grpo_core.py`, `scripts/05b_train_grpo_zero.py`, `hpc/run_05b_train_grpo_zero.sbatch`):
   - Shift compute from batch to group (`--batch_size 1 --num_generations 8 --gradient_accum 8` = 64 rollouts / 8 prompts per update) for 2x counterfactual paths per query at identical rollout compute per step, plus lowered `--head_lr_mult 2.0` to prevent premature head-bias lock-in.
   - Added DAPO "Clip-Higher" asymmetric PPO clipping (`--clip_eps 0.2 --clip_eps_high 0.28`) so rare exploratory actions can gain probability faster on surprise wins.
   - Added always-on Shannon entropy floor (`--ent_coef 0.005`) over valid actions so minority tools (`[0]`, `[4]`, `[5]`, `[6]`) don't get permanently pruned (logged as `train/entropy`).
   - Avoided intrinsic curiosity / RND, ε-greedy noise, and critic-based UCB/ensembles.
2) [DONE] KL-free GRPO cleanup (Dr. GRPO / DAPO formulation):
   - Set `--kl_coef 0.0` default on GRPO-Zero (`05b`), supported `--kl_coef 0.0` + `--ent_coef` + `--sft_model_path` on GRPO-SFT (`05`).
   - Short-circuited the reference-model forward pass in `src/rl/grpo_core.py` when `effective_kl_coef <= 0.0` (~30–40% faster backward updates for KL-free GRPO-SFT).

E) Stack-Matched Paper Baselines (Implemented — Ready to Launch on HPC)
1) [IMPLEMENTED] Proxy-Optimized RL Baseline (`Step-Count` Penalty instead of Physical Joules):
   - Added `--step-cost-proxy` (default `150.0` when enabled) to `src/rl/grpo_core.py`, `scripts/05_train_grpo.py`, and `scripts/05b_train_grpo_zero.py`, replacing physical `step_joules` with a flat per-step constant (hop-count proxy, analogous to DeepRAG).
   - Ready to train one matched `1.5B DAPO-SFT + UCB + PBRS` run and evaluate live with CodeCarbon in `06_eval_checkpoints.py` to prove hardware-grounded Joule optimization outperforms software hop-count proxies on identical workers and corpora.
2) [IMPLEMENTED] Stack-Matched `Adaptive-RAG` Baseline (Pre-Execution Query-Only Complexity Router):
   - Implemented `src/baselines/adaptive_rag.py`, `scripts/05c_train_adaptive_rag.py`, and `hpc/run_05c_train_adaptive_rag.sbatch` to silver-label `train` splits (zero overlap with `validation`) and fine-tune a `Qwen/Qwen2.5-1.5B-Instruct` LoRA + 3-class complexity head predicting *No Retrieval (`[1]`)* vs. *Single-Hop (`[2->1]`)* vs. *Multi-Hop (`Fixed IRCoT`)*.
   - Integrated `--adaptive-rag-ckpt` into `scripts/06_eval_checkpoints.py` to profile classifier inference + routed pipeline end-to-end under live CodeCarbon.
3) [IMPLEMENTED] Abstention / CRAG-Style Confidence-Gated Cascade:
   - Added `grade_retrieval_sufficiency` / `parse_crag_grade` (`src/agent/workers.py`), live `--eval-crag` (`rollout_crag_cascade` in `scripts/06_eval_checkpoints.py`: `[2]` -> SLM sufficiency grader -> `[1]` / `[3->1]` / `[4->3->1]` with abstention fallback and live CodeCarbon evaluator energy accounting), and upgraded zero-overhead `Heuristic Cascade ([2->1] -> IRCoT)`.

F) Future Work / Post-Submission Extensions
1) [FUTURE] Integrate CRAG-Style Retrieval-Evaluation & Corrective Primitives into the Main Director Action Space:
   - Promote the new CRAG retrieval sufficiency grader (`grade_retrieval_sufficiency`) and corrective evidence filtering/refinement into first-class atomic actions selectable by the RL Director (calibrated in `cost_table.json` and included in SFT/GRPO action masking & rollout transitions), letting the learned policy decide dynamically when spending SLM grading energy saves downstream LLM/retrieval Joules.
