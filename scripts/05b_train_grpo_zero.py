"""
05b_train_grpo_zero.py — Direct GRPO Training from Base Model (No SFT Warm-Start)
with Live TensorBoard Logging
"""

import os
import sys
import json
import math
import time
import copy
import shutil
import signal
import logging
import random
import argparse
import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Set

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import wandb

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

sys.path.append(os.getcwd())

from src.data.loader import MixedStreamer
from src.env.state import GreenState, create_initial_state, get_active_subquery

from src.env.retriever import GlobalRetriever
from src.env.engine import GreenEngine, MultiCorpusEngine, corpus_type_for_dataset
from src.agent import actions
from src.agent.prompts import format_state_for_prompt
from src.oracle.judge import SoftJudge

from concurrent.futures import ThreadPoolExecutor

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────

# Director backbone is explicitly decoupled from Ollama's SLM_MODEL worker env var.
BASE_MODEL_ID        = os.getenv("DIRECTOR_MODEL", "Qwen/Qwen2.5-3B-Instruct")

NUM_GENERATIONS      = 4       # Rollouts per prompt (G); configurable via --num_generations
BATCH_SIZE           = 2       # Questions per gradient step
MAX_STEPS_PER_TRAJ   = 15      
CLIP_EPS             = 0.2     # Standard GRPO/Dr. GRPO/Search-R1 PPO clipping epsilon
ROLLOUT_TEMPERATURE  = 1.0     # On-policy RL-Zero sampling temperature (DeepSeek-R1-Zero / Dr. GRPO)

SAVE_EVERY           = 50
EVAL_EVERY           = 50
EVAL_SAMPLES         = 20
USE_WANDB            = True
WANDB_PROJECT        = os.getenv("WANDB_PROJECT", "thrifty-rag-grpo")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

_judge = SoftJudge()
_ACTION_TOKEN_TENSOR = None
ACTION_HEAD_FILENAME = "action_head.pt"

def create_zero_action_head(hidden_size: int, device: torch.device) -> torch.nn.Linear:
    """Zero-initialized 9-action linear head so Step 0 starts at exact uniform random selection."""
    head = torch.nn.Linear(hidden_size, 9, bias=True, device=device, dtype=torch.float32)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    return head


def forward_action_logits(
    model,
    action_head: torch.nn.Linear,
    inputs: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Computes [B, 9] action logits from final hidden state via zero-init linear head."""
    transformer = model.get_base_model().model
    outputs = transformer(**inputs, use_cache=False)
    last_hidden = outputs.last_hidden_state[:, -1, :].float()
    return action_head(last_hidden)


def load_action_head_if_present(
    action_head: torch.nn.Linear,
    ckpt_dir: str,
    device: torch.device,
) -> bool:
    candidates = [
        os.path.join(ckpt_dir, ACTION_HEAD_FILENAME),
        os.path.join(os.path.dirname(os.path.abspath(ckpt_dir)), ACTION_HEAD_FILENAME),
    ]
    for path in candidates:
        if os.path.isfile(path):
            state_dict = torch.load(path, map_location=device, weights_only=True)
            action_head.load_state_dict(state_dict)
            logger.info("Loaded action head weights from: %s", path)
            return True
    return False

# ── Action Category Sets ──
_GENERATE_IDS   = {actions.ACTION_GEN_SLM, actions.ACTION_GEN_LLM}
_DECOMPOSE_IDS  = {actions.ACTION_DEC_LLM, actions.ACTION_DEC_RSN}
_REASON_IDS     = {actions.ACTION_RSN_SLM, actions.ACTION_RSN_LLM}
_KEYWORD_IDS    = {actions.ACTION_RET_KEY}
_DENSE_IDS      = {actions.ACTION_RET_VEC}

def get_action_token_tensor(tokenizer, device) -> torch.Tensor:
    global _ACTION_TOKEN_TENSOR
    if _ACTION_TOKEN_TENSOR is None or _ACTION_TOKEN_TENSOR.device != device:
        token_ids = [
            tokenizer.encode(str(a), add_special_tokens=False)[-1]
            for a in range(9)
        ]
        _ACTION_TOKEN_TENSOR = torch.tensor(token_ids, dtype=torch.long, device=device)
    return _ACTION_TOKEN_TENSOR


def compute_reward(final_state, ground_truth, question, format_valid, joule_lambda, **kwargs) -> Tuple[float, bool]:
    if final_state is None or not format_valid:
        return -0.10, False
    
    # Did the agent actually attempt an answer?
    final_answer = (final_state.get("answer") or "").strip()
    status = final_state.get("status")

    # If it looped out without generating an answer, penalize harder than an honest miss
    if not final_answer or status not in ("SOLVED", "FAILED"):
        return -0.25, False

    total_joules = float(final_state.get("total_joules", 0.0))
    joule_penalty = total_joules * joule_lambda
    final_answer = final_state.get("answer") or ""
    is_correct, reason = _judge.judge(final_answer, ground_truth, question)

    if is_correct:
        reward = 1.0 - joule_penalty
        return reward, True
    else:
        # Equal flat penalty for all failures: prevents cowardice incentive
        return -0.10, False


def compute_causal_returns(
    traj: List[Dict[str, Any]],
    root_reward: float,
    is_correct: bool,
    joule_lambda: float,
) -> List[float]:
    """
    Computes Bellman causal return-to-go G_{i,t} for each step t in a trajectory.
    For solved trajectories, G_{i,t} = 1.0 - joule_lambda * sum_{k=t}^{T-1} J_{i,k},
    stripping out sunk energy costs J_{<t} incurred prior to step t.
    """
    n_steps = len(traj)
    if n_steps == 0:
        return []
    if not is_correct:
        return [root_reward] * n_steps

    returns = [0.0] * n_steps
    remaining_joules = 0.0
    for t in range(n_steps - 1, -1, -1):
        remaining_joules += float(traj[t].get("step_joules", 0.0))
        returns[t] = 1.0 - joule_lambda * remaining_joules
    return returns


def compute_step_advantages(
    trajectories: List[List[Dict[str, Any]]],
    rewards: List[float],
    correct_flags: List[bool],
    joule_lambda: float,
    no_force_trajectory: bool,
    uniform_returns: bool = False,
) -> Tuple[Optional[List[List[float]]], bool]:
    """
    Computes depth-aligned Dr. GRPO advantages A_{i,t} = G_{i,t} - mean(G_{.,t}).
    At depth t, the comparison cohort includes rollouts still active at step t
    plus rollouts already absorbed into a successful terminal state (G^abs = 1.0).
    When `uniform_returns=True`, broadcasts full-trajectory return G_{i,0} to all steps (ablation).
    """
    if uniform_returns:
        step_returns = [[r] * len(traj) for traj, r in zip(trajectories, rewards)]
    else:
        step_returns = [
            compute_causal_returns(traj, r, corr, joule_lambda)
            for traj, r, corr in zip(trajectories, rewards, correct_flags)
        ]

    if no_force_trajectory:
        active_indices = [i for i, traj in enumerate(trajectories) if len(traj) > 0]
    else:
        # g=0 is forced root exploration (ACTION_DEC_LLM).
        # Include g=0 in the baseline only when it outperforms organic rollouts.
        organic_rewards = rewards[1:]
        organic_mean = float(np.mean(organic_rewards)) if organic_rewards else 0.0
        if len(trajectories[0]) > 0 and rewards[0] > organic_mean + 1e-6:
            active_indices = [i for i, traj in enumerate(trajectories) if len(traj) > 0]
        else:
            active_indices = [i for i in range(1, len(trajectories)) if len(trajectories[i]) > 0]

    if len(active_indices) < 2:
        return None, False

    root_vals = [step_returns[i][0] for i in active_indices]
    root_mean = sum(root_vals) / len(root_vals)
    max_len = max(len(trajectories[i]) for i in active_indices)

    step_advantages = [[0.0] * len(traj) for traj in trajectories]
    any_nonzero = False

    if uniform_returns:
        all_failed_root = max(root_vals) <= 0.0
        for i in active_indices:
            adv = step_returns[i][0] - root_mean
            if all_failed_root:
                adv = min(0.0, adv)
            step_advantages[i] = [adv] * len(trajectories[i])
            if abs(adv) >= 1e-8:
                any_nonzero = True
    else:
        for t in range(max_len):
            cohort_vals = []
            for i in active_indices:
                if t < len(trajectories[i]):
                    cohort_vals.append(step_returns[i][t])
                elif correct_flags[i]:
                    # Absorbed into a solved terminal state prior to step t (0 future Joules)
                    cohort_vals.append(1.0)

            if len(cohort_vals) >= 2:
                baseline_t = sum(cohort_vals) / len(cohort_vals)
                all_failed_t = max(cohort_vals) <= 0.0
            else:
                baseline_t = root_mean
                all_failed_t = max(root_vals) <= 0.0

            for i in active_indices:
                if t < len(trajectories[i]):
                    adv = step_returns[i][t] - baseline_t
                    if all_failed_t:
                        adv = min(0.0, adv)
                    step_advantages[i][t] = adv
                    if abs(adv) >= 1e-8:
                        any_nonzero = True

    if not any_nonzero:
        return None, False

    all_passed = all(correct_flags[i] for i in active_indices)
    return step_advantages, all_passed


def build_action_mask(
    state: GreenState,
    device: torch.device,
    use_action_mask: bool = False,
) -> torch.Tensor:
    if use_action_mask:
        return get_valid_action_mask(state, device)
    return torch.ones(9, dtype=torch.bool, device=device)


def get_valid_action_mask(
    state: GreenState,
    device: torch.device,
    max_steps: int = MAX_STEPS_PER_TRAJ,
) -> torch.Tensor:
    """
    Returns a boolean mask of shape [9] masking ONLY transitions that are
    mathematically guaranteed to fail (100% failure):
      1. Action 8 (ACTION_FAIL): always terminates with status="FAILED" and empty answer.
      2. Non-GEN actions when steps_remaining <= unanswered_subqueries + 1:
         answering each remaining subquery plus the main query requires at least
         (unanswered_subqueries + 1) GEN (0/1) steps; any other action guarantees timeout.
      3. DEC actions (6, 7) when steps_remaining <= 2:
         decomposing consumes 1 step and creates >=1 pending subquery, leaving <=1 step
         for >=2 required GEN calls, which guarantees timeout.
    """
    mask = torch.ones(9, dtype=torch.bool, device=device)
    history = state.get("history", [])
    subqueries = state.get("subqueries", [])

    # 1. ACTION_FAIL (8) always terminates in failure with no answer.
    mask[actions.ACTION_FAIL] = False

    steps_remaining = max(0, max_steps - len(history))
    unanswered_subqueries = sum(
        1 for sq in subqueries if sq.get("status") != "ANSWERED"
    )

    # 2. Must spend remaining steps on GEN (0/1) to finish all subqueries + main answer.
    if steps_remaining <= unanswered_subqueries + 1:
        mask[:] = False
        mask[[actions.ACTION_GEN_SLM, actions.ACTION_GEN_LLM]] = True
        return mask

    # 3. Decomposing with <=2 steps left leaves <=1 step for >=2 required GEN calls.
    if steps_remaining <= 2:
        mask[[actions.ACTION_DEC_LLM, actions.ACTION_DEC_RSN]] = False

    return mask


def sample_action(
    model,
    action_head: torch.nn.Linear,
    tokenizer, 
    prompt: str, 
    device: torch.device, 
    valid_mask: torch.Tensor,
    temperature: float = 1.0, 
    forced_action_id: Optional[int] = None
) -> Tuple[int, int, torch.Tensor]:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        action_tokens = get_action_token_tensor(tokenizer, device)
        action_logits = forward_action_logits(model, action_head, inputs)[0]  # Shape: [9]
        action_logits = action_logits.masked_fill(~valid_mask, -1e9)

        # Log-probability strictly in the masked 9-action space for exact KL match
        action_log_probs = F.log_softmax(action_logits, dim=-1)

        if forced_action_id is not None:
            action_idx = forced_action_id
        elif temperature <= 0.0:
            action_idx = torch.argmax(action_logits).item()
        else:
            scaled_logits = action_logits / temperature
            probs = torch.softmax(scaled_logits, dim=-1)
            action_idx = torch.multinomial(probs, num_samples=1).item()
        
        old_logp = action_log_probs[action_idx].detach()

    return action_idx, action_tokens[action_idx].item(), old_logp


def rollout_one_trajectory(
    model,
    action_head: torch.nn.Linear,
    tokenizer,
    engine,
    initial_state: GreenState,
    device: torch.device,
    temperature: float = 1.0,
    forced_root_action: Optional[int] = None,
    use_action_mask: bool = False,
) -> Tuple[List[Dict[str, Any]], Optional[GreenState], bool]:
    model.set_adapter("active_rl")
    model.eval()
    action_head.eval()

    state = copy.deepcopy(initial_state)
    trajectory_steps = []
    format_valid = False

    for step_i in range(MAX_STEPS_PER_TRAJ):
        prompt = format_state_for_prompt(state, max_steps=MAX_STEPS_PER_TRAJ) + " Action: "
        valid_mask = build_action_mask(state, device, use_action_mask=use_action_mask)
        
        # Apply forced action override only at the root decision (Step 0)
        current_force = forced_root_action if step_i == 0 else None
        action_id, token_id, old_logp = sample_action(
            model, action_head, tokenizer, prompt, device, valid_mask,
            temperature=temperature, forced_action_id=current_force
        )

        prev_joules = float(state.get("total_joules", 0.0))
        trajectory_steps.append({
            "prompt": prompt,
            "action_id": action_id,
            "target_token_id": token_id,
            "old_logprob": old_logp,
            "valid_mask": valid_mask.detach(),
            "step_i": step_i,
            "step_joules": 0.0,
        })

        try:
            new_state = engine.step(state, action_id)
            format_valid = True
        except Exception as exc:
            logger.warning("Engine step error: %s", exc)
            break

        curr_joules = float(new_state.get("total_joules", prev_joules))
        trajectory_steps[-1]["step_joules"] = max(0.0, curr_joules - prev_joules)

        state = new_state
        if state.get("status") in ("SOLVED", "FAILED"):
            break

    return trajectory_steps, state, format_valid

def rollout_batch_parallel(
    model,
    action_head: torch.nn.Linear,
    tokenizer,
    engine,
    initial_states: List[GreenState],
    forced_root_actions: List[Optional[int]],
    device: torch.device,
    temperature: float = 1.0,
    max_workers: int = 8,
    use_action_mask: bool = False,
):
    model.set_adapter("active_rl")
    model.eval()
    action_head.eval()
    tokenizer.padding_side = "left"

    n = len(initial_states)
    states = [copy.deepcopy(s) for s in initial_states]
    trajs = [[] for _ in range(n)]
    format_valids = [False] * n
    active = [True] * n

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for step_i in range(MAX_STEPS_PER_TRAJ):
            active_idxs = [i for i in range(n) if active[i]]
            if not active_idxs:
                break

            prompts = [format_state_for_prompt(states[i], max_steps=MAX_STEPS_PER_TRAJ) + " Action: " for i in active_idxs]
            masks = torch.stack([build_action_mask(states[i], device, use_action_mask=use_action_mask) for i in active_idxs])
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)

            # 1. Single batched forward pass on GPU for all active rollouts (zero-init 9-action head)
            with torch.no_grad():
                action_tokens = get_action_token_tensor(tokenizer, device)
                action_logits = forward_action_logits(model, action_head, inputs)
                action_logits = action_logits.masked_fill(~masks, -1e9)
                log_probs = F.log_softmax(action_logits, dim=-1)

                if temperature <= 0.0:
                    sampled = torch.argmax(action_logits, dim=-1)
                else:
                    scaled = action_logits / max(temperature, 1e-4)
                    probs = torch.softmax(scaled, dim=-1)
                    sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)

            # 2. Dispatch environment transitions (Ollama + retrieval) concurrently
            futures = {}
            for row, idx in enumerate(active_idxs):
                forced = forced_root_actions[idx] if step_i == 0 else None
                act_id = forced if forced is not None else int(sampled[row].item())
                old_logp = log_probs[row, act_id].detach()

                trajs[idx].append({
                    "step_i": step_i,
                    "prompt": prompts[row],
                    "action_id": act_id,
                    "target_token_id": int(action_tokens[act_id].item()),
                    "old_logprob": old_logp,
                    "valid_mask": masks[row].cpu(),
                    "prev_joules": float(states[idx].get("total_joules", 0.0)),
                })
                futures[idx] = pool.submit(engine.step, states[idx], act_id)

            for idx, fut in futures.items():
                try:
                    new_state = fut.result()
                    format_valids[idx] = True
                    states[idx] = new_state
                    step_j = max(0.0, float(new_state.get("total_joules", 0.0)) - trajs[idx][-1]["prev_joules"])
                    trajs[idx][-1]["step_joules"] = step_j
                    if new_state.get("status") in ("SOLVED", "FAILED"):
                        active[idx] = False
                except Exception as exc:
                    logger.warning("Engine step error on rollout %d: %s", idx, exc)
                    trajs[idx][-1]["step_joules"] = 0.0
                    active[idx] = False

    return trajs, states, format_valids


def grpo_loss(
    model,
    action_head: torch.nn.Linear,
    tokenizer,
    trajectories: List[List[Dict[str, Any]]],
    rewards: List[float],
    correct_flags: List[bool],
    joule_lambda: float,
    device: torch.device,
    batch_scale: float = 1.0,
    kl_coef: float = 0.001,
    clip_eps: float = CLIP_EPS,
    no_force_trajectory: bool = True,
    uniform_returns: bool = False,
    no_kl_decoupling: bool = False,
) -> Tuple[float, float, bool]:
    step_advantages, all_passed = compute_step_advantages(
        trajectories=trajectories,
        rewards=rewards,
        correct_flags=correct_flags,
        joule_lambda=joule_lambda,
        no_force_trajectory=no_force_trajectory,
        uniform_returns=uniform_returns,
    )
    if step_advantages is None:
        return 0.0, 0.0, False

    # Conditionally decouple reference KL tether on all-pass batches (unless ablated)
    effective_kl_coef = 0.0 if (all_passed and not no_kl_decoupling) else kl_coef

    num_valid = sum(1 for t in trajectories if len(t) > 0)
    if num_valid == 0:
        return 0.0, 0.0, False

    total_loss = 0.0
    total_kl = 0.0
    had_backward = False

    for traj, step_advs, raw_r, is_corr in zip(
        trajectories, step_advantages, rewards, correct_flags
    ):
        if not traj:
            continue
        traj_norm = float(len(traj))

        is_timeout = (raw_r <= -0.20)
        in_subquery_loop = False

        for step_data, adv_val in zip(traj, step_advs):
            step_i = step_data.get("step_i", 0)
            act_id = step_data["action_id"]

            if abs(adv_val) < 1e-8:
                if act_id in _DECOMPOSE_IDS:
                    in_subquery_loop = True
                continue

            # 1. If a multi-step trajectory timed out, punish downstream loop steps (step_i > 0), not root.
            if is_timeout and step_i == 0 and len(traj) > 1:
                continue

            # 2. If trajectory PASSED but got negative step advantage due to energy cost,
            # penalize the routing decision that triggered decomposition, NOT internal subquery solver steps
            if not no_force_trajectory and is_corr and adv_val < 0.0 and in_subquery_loop:
                continue
            if act_id in _DECOMPOSE_IDS:
                in_subquery_loop = True

            advantage = torch.tensor(adv_val, dtype=torch.float32, device=device)
            prompt = step_data["prompt"]
            old_logp = step_data["old_logprob"].to(device)
            valid_mask = step_data["valid_mask"].to(device)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            # 1. Reference Policy Log-probs: exact uniform over valid actions (initial zero-head prior)
            ref_logits = torch.zeros(9, dtype=torch.float32, device=device).masked_fill(~valid_mask, -1e9)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

            # 2. Active Model Log-probs (Trainable LoRA + 9-Action Linear Head)
            model.set_adapter("active_rl")
            model.train()
            action_head.train()
            active_logits = forward_action_logits(model, action_head, inputs)[0]
            active_logits = active_logits.masked_fill(~valid_mask, -1e9)
            active_log_probs = F.log_softmax(active_logits, dim=-1)
            active_probs = F.softmax(active_logits, dim=-1)

            # 3. PPO Clipped Surrogate Loss
            active_logp = active_log_probs[act_id]
            ratio = torch.exp(active_logp - old_logp)
            surr1 = -advantage * ratio
            surr2 = -advantage * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            pg_loss = torch.max(surr1, surr2)

            # 4. EXACT Analytic Categorical KL over valid actions
            kl = (active_probs * (active_log_probs - ref_log_probs)).sum()
            kl_loss = effective_kl_coef * kl

            step_loss = (pg_loss + kl_loss) * (1.0 / (traj_norm * num_valid * batch_scale))
            step_loss.backward()
            had_backward = True

            total_loss += (pg_loss.item() + kl_loss.item()) / len(traj)
            total_kl += kl.item() / len(traj)

    return total_loss / num_valid, total_kl / num_valid, had_backward

def save_adapter_checkpoint(
    model,
    action_head: torch.nn.Linear,
    dest_dir: str,
    meta: Dict[str, Any],
) -> None:
    """Crash-safe replacement of an adapter + action head checkpoint directory with metadata."""
    abs_dest = os.path.abspath(dest_dir)
    parent_dir = os.path.dirname(abs_dest)
    base_name = os.path.basename(abs_dest)
    os.makedirs(parent_dir, exist_ok=True)

    tmp_dir = os.path.join(parent_dir, f".tmp_{base_name}_{os.getpid()}")
    backup_dir = os.path.join(parent_dir, f".bak_{base_name}_{os.getpid()}")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)

    os.makedirs(tmp_dir, exist_ok=True)
    model.save_pretrained(tmp_dir, selected_adapters=["active_rl"])
    torch.save(action_head.state_dict(), os.path.join(tmp_dir, ACTION_HEAD_FILENAME))
    with open(os.path.join(tmp_dir, "checkpoint_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if os.path.exists(abs_dest):
        os.replace(abs_dest, backup_dir)
    os.replace(tmp_dir, abs_dest)
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)


def parse_save_steps(raw: str) -> Set[int]:
    steps: Set[int] = set()
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val > 0:
            steps.add(val)
    return steps


def build_lr_scheduler(
    optimizer,
    total_steps: int,
    gradient_accum: int,
    start_step: int = 0,
    lr_schedule: str = "cosine",
    warmup_updates: Optional[int] = None,
    min_lr_ratio: float = 0.1,
    min_lr: Optional[float] = None,
    peak_lr: Optional[float] = None,
) -> LambdaLR:
    """
    Linear warmup followed by cosine decay (or constant LR) indexed by optimizer updates
    within the active stage (`total_steps - start_step`).
    When `min_lr` and `peak_lr` are provided, `min_lr / peak_lr` overrides `min_lr_ratio`.
    """
    stage_steps = max(1, int(total_steps) - max(0, int(start_step)))
    run_updates = max(1, stage_steps // max(1, int(gradient_accum)))
    warm = (
        max(0, int(warmup_updates))
        if warmup_updates is not None
        else min(40, max(1, int(0.05 * run_updates)))
    )
    if min_lr is not None and peak_lr is not None and peak_lr > 0.0:
        floor_ratio = min(1.0, max(0.0, float(min_lr) / float(peak_lr)))
    else:
        floor_ratio = min(1.0, max(0.0, float(min_lr_ratio)))

    def lr_lambda(update_idx: int) -> float:
        cur = max(0, int(update_idx))
        if warm > 0 and cur < warm:
            return float(cur + 1) / float(warm)
        if lr_schedule == "constant" or run_updates <= warm:
            return 1.0
        progress = min(1.0, max(0.0, float(cur - warm) / float(max(1, run_updates - warm))))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(floor_ratio + (1.0 - floor_ratio) * cosine)

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def build_training_engine(
    dataset_list: List[str],
    corpus_override: Optional[str] = None,
    index_type: str = "hnsw",
) -> MultiCorpusEngine:
    if corpus_override:
        retriever = GlobalRetriever.get_instance(corpus_type=corpus_override, index_type=index_type)
        eng = GreenEngine(retriever=retriever, offline_energy=True)
        return MultiCorpusEngine(
            {corpus_override: eng},
            default_corpus=corpus_override,
            override_corpus=corpus_override,
        )

    needed_corpora = sorted({corpus_type_for_dataset(d) for d in dataset_list})
    engines_by_corpus: Dict[str, GreenEngine] = {}
    for ctype in needed_corpora:
        retriever = GlobalRetriever.get_instance(corpus_type=ctype, index_type=index_type)
        engines_by_corpus[ctype] = GreenEngine(retriever=retriever, offline_energy=True)
    logger.info("Initialized MultiCorpusEngine for corpora: %s", needed_corpora)
    return MultiCorpusEngine(engines_by_corpus, default_corpus=needed_corpora[0])


def main():
    parser = argparse.ArgumentParser(description="Direct GRPO Training from Base Model (No SFT)")
    parser.add_argument("--learning_rate", type=float, default=1.0e-5, help="Peak LoRA learning rate after warmup (LoRA GRPO-Zero default: 1.0e-5)")
    parser.add_argument("--head_lr_mult", type=float, default=5.0, help="LR multiplier for the freshly zero-initialized 9-action linear head (default: 5.0)")
    parser.add_argument("--lr_schedule", choices=["cosine", "constant"], default="cosine", help="LR decay schedule after warmup")
    parser.add_argument("--warmup_updates", type=int, default=None, help="Linear warmup optimizer updates (default: 5%% of stage updates)")
    parser.add_argument("--min_lr", type=float, default=1.0e-6, help="Absolute cosine decay floor LR (overrides --min_lr_ratio when set; default: 1.0e-6)")
    parser.add_argument("--min_lr_ratio", type=float, default=0.1, help="Fallback cosine decay floor fraction of peak LR if --min_lr is None")
    parser.add_argument("--kl_coef", type=float, default=0.001, help="KL divergence penalty beta (Search-R1 / RL-Zero default: 0.001)")
    parser.add_argument("--clip_eps", type=float, default=CLIP_EPS, help="PPO clipping epsilon (default: 0.2)")
    parser.add_argument("--temperature", type=float, default=ROLLOUT_TEMPERATURE, help="Rollout sampling temperature (default: 1.0 for on-policy RL-Zero)")
    parser.add_argument("--num_generations", type=int, default=NUM_GENERATIONS, help="Number of GRPO rollouts G per prompt (default: 4)")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="AdamW beta1 momentum parameter")
    parser.add_argument("--run_name", type=str, default="thrifty-rag-grpo-zero")
    parser.add_argument("--output_dir", type=str, default="models/thrifty-rag-grpo-zero")
    parser.add_argument("--gradient_accum", type=int, default=4, help="Gradient accumulation steps (default: 4 => 8 prompts / 32 rollouts per update)")
    parser.add_argument("--joule_lambda", type=float, default=1.5e-5, help="Energy penalty coefficient (default: 1.5e-5)")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument("--resume_from", type=str, default=None, help="Path to checkpoint directory to resume from")
    parser.add_argument("--start_step", type=int, default=0, help="Step number to resume training from")
    parser.add_argument("--datasets", type=str, default="hotpot", help="Comma-separated dataset names, e.g., 'hotpot' or 'hotpot,squad,nq'")
    parser.add_argument(
        "--corpus_type",
        type=str,
        default=None,
        choices=["fullwiki", "squad_wiki", "dpr_wiki"],
        help="Optional single-corpus override (by default each dataset uses its matched corpus)",
    )
    parser.add_argument("--total_steps", type=int, default=1000, help="Total training steps (default: 1000)")
    parser.add_argument("--save_every", type=int, default=SAVE_EVERY, help="Save latest checkpoint every N steps")
    parser.add_argument("--save_steps", type=str, default="", help="Optional comma-separated step numbers to snapshot as step_<N>")
    parser.add_argument("--eval_every", type=int, default=EVAL_EVERY, help="Run validation eval every N steps")
    parser.add_argument("--eval_samples", type=int, default=EVAL_SAMPLES, help="Number of validation samples per eval")
    parser.add_argument(
        "--keep_all_checkpoints",
        action="store_true",
        help="Also retain every step_<N> checkpoint in addition to latest/ and best/",
    )
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--tb_dir", "--tb-dir", dest="tb_dir", type=str, default=None, help="TensorBoard log directory (default: runs/<run_name>)")
    parser.add_argument("--no_tb", "--no-tb", dest="no_tb", action="store_true", help="Disable TensorBoard logging")
    parser.add_argument("--no_wandb", "--no-wandb", dest="no_wandb", action="store_true", help="Disable Weights & Biases logging")
    parser.add_argument("--use-action-mask", "--use_action_mask", dest="use_action_mask", action="store_true", default=False, help="Enable subquery state-machine action masking (default: disabled)")
    parser.add_argument("--no-action-mask", "--no_action_mask", dest="use_action_mask", action="store_false", help="Disable subquery state-machine action masking (default)")
    parser.add_argument("--force-trajectory", "--force_trajectory", dest="no_force_trajectory", action="store_false", default=True, help="Enable forced g=0 decomposition exploration (default: organic)")
    parser.add_argument("--no-force-trajectory", "--no_force_trajectory", dest="no_force_trajectory", action="store_true", help="Organic 4-rollout sampling (default)")
    parser.add_argument("--uniform-returns", "--uniform_returns", dest="uniform_returns", action="store_true", help="Ablation: broadcast G_{i,0} to all steps")
    parser.add_argument("--no-kl-decoupling", "--no_kl_decoupling", dest="no_kl_decoupling", action="store_true", help="Ablation: keep kl_coef active on all-pass groups")

    args = parser.parse_args()
    use_wandb = USE_WANDB and not args.no_wandb
    snapshot_steps = parse_save_steps(args.save_steps)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    tb_writer = None
    if not args.no_tb:
        if SummaryWriter is not None:
            tb_log_dir = args.tb_dir or os.path.join("runs", args.run_name)
            os.makedirs(tb_log_dir, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=tb_log_dir)
            logger.info("TensorBoard logging enabled at: %s", tb_log_dir)
        else:
            logger.warning("TensorBoard requested but torch.utils.tensorboard is unavailable.")

    if use_wandb:
        os.environ.pop("SLURM_JOBID", None)
        os.environ.pop("SLURM_JOB_ID", None)
        wandb.init(project=WANDB_PROJECT, name=args.run_name)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    logger.info("Loading Base Model in native BF16: %s...", BASE_MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    action_head = create_zero_action_head(base_model.config.hidden_size, device)
    if args.resume_from:
        active_adapter_path = args.resume_from
        if os.path.isdir(os.path.join(active_adapter_path, "active_rl")):
            active_adapter_path = os.path.join(active_adapter_path, "active_rl")
        logger.info("Resuming GRPO-Zero active_rl adapter from: %s", active_adapter_path)
        model = PeftModel.from_pretrained(
            base_model, active_adapter_path, adapter_name="active_rl", is_trainable=True
        )
        if not load_action_head_if_present(action_head, args.resume_from, device):
            logger.warning("No %s found in %s; keeping zero-initialized action head.", ACTION_HEAD_FILENAME, args.resume_from)
    else:
        logger.info("Initializing fresh LoRA adapter + zero-initialized 9-action head on base model (uniform random start)...")
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, peft_config, adapter_name="active_rl")
    tokenizer.save_pretrained(args.output_dir)

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    model.set_adapter("active_rl")
    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(action_head.parameters())
    trainable_params = lora_params + head_params
    optimizer = AdamW(
        [
            {"params": lora_params, "lr": args.learning_rate},
            {"params": head_params, "lr": args.learning_rate * args.head_lr_mult},
        ],
        betas=(args.adam_beta1, 0.999),
    )
    warmup_scheduler = build_lr_scheduler(
        optimizer=optimizer,
        total_steps=args.total_steps,
        gradient_accum=args.gradient_accum,
        start_step=args.start_step,
        lr_schedule=args.lr_schedule,
        warmup_updates=args.warmup_updates,
        min_lr_ratio=args.min_lr_ratio,
        min_lr=args.min_lr,
        peak_lr=args.learning_rate,
    )

    # 1. Initialize training data stream & per-dataset retrieval engines
    dataset_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    if not dataset_list:
        raise ValueError("--datasets must specify at least one dataset name.")
    engine = build_training_engine(dataset_list, corpus_override=args.corpus_type, index_type="hnsw")

    configs = {}
    eval_configs = {}
    for d in dataset_list:
        configs[d] = {"setting": "fullwiki", "split": "train"} if d == "hotpot" else {"split": "train"}
        eval_configs[d] = {"setting": "fullwiki", "split": "validation"} if d == "hotpot" else {"split": "validation"}

    streamer = MixedStreamer(
        dataset_names=dataset_list,
        weights=[1.0 / len(dataset_list)] * len(dataset_list),
        shuffle=True,
        seed=args.seed,
        configs=configs,
    )
    data_iter = streamer.stream()

    def _next_train_sample():
        nonlocal data_iter
        try:
            return next(data_iter)
        except StopIteration:
            logger.info("Training dataset stream exhausted; restarting epoch stream...")
            data_iter = streamer.stream()
            return next(data_iter)

    # Pre-load deterministic evaluation samples across active training datasets
    logger.info("Pre-loading %d deterministic evaluation samples across %s...", args.eval_samples, dataset_list)
    eval_streamer = MixedStreamer(
        dataset_names=dataset_list,
        weights=[1.0 / len(dataset_list)] * len(dataset_list),
        shuffle=True,
        seed=42,
        configs=eval_configs,
    )
    eval_iter = eval_streamer.stream()
    fixed_eval_samples = []
    for _ in range(args.eval_samples):
        try:
            fixed_eval_samples.append(next(eval_iter))
        except StopIteration:
            break

    best_eval_score: Optional[Tuple[float, float, float]] = None
    best_meta_path = os.path.join(args.output_dir, "best", "checkpoint_meta.json")
    if os.path.isfile(best_meta_path):
        try:
            with open(best_meta_path, "r", encoding="utf-8") as f:
                prev_best = json.load(f)
            if all(k in prev_best for k in ("eval_reward", "eval_accuracy", "eval_mean_joules")):
                best_eval_score = (
                    float(prev_best["eval_reward"]),
                    float(prev_best["eval_accuracy"]),
                    -float(prev_best["eval_mean_joules"]),
                )
                logger.info(
                    "Loaded existing best checkpoint metadata (step=%s, reward=%.4f, acc=%.4f, joules=%.1f J)",
                    prev_best.get("step"),
                    prev_best["eval_reward"],
                    prev_best["eval_accuracy"],
                    prev_best["eval_mean_joules"],
                )
        except Exception as exc:
            logger.warning("Could not load existing best checkpoint metadata: %s", exc)

    logger.info(
        "Beginning GRPO-Zero training across %d steps (lr=%.2e -> %.2e, kl=%.4f, clip=%.2f, temp=%.2f, G=%d, grad_accum=%d, lambda=%.2e)...",
        args.total_steps,
        args.learning_rate,
        args.min_lr if args.min_lr is not None else args.learning_rate * args.min_lr_ratio,
        args.kl_coef,
        args.clip_eps,
        args.temperature,
        args.num_generations,
        args.gradient_accum,
        args.joule_lambda,
    )
    optimizer.zero_grad()
    active_groups_in_window = 0
    expected_groups_per_window = BATCH_SIZE * args.gradient_accum
    num_gens = max(2, int(args.num_generations))

    try:
        for step in range(args.start_step, args.total_steps):
            batch_samples = [_next_train_sample() for _ in range(BATCH_SIZE)]
            
            batch_rewards = []
            batch_scaled_loss = 0.0
            batch_mean_kl = 0.0

            batch_correct = []
            batch_joules = []
            action_counts = {
                "generate": 0, "keyword": 0, "dense": 0, "decompose": 0, "reason": 0
            }
            total_actions = 0

            lockstep_states = []
            forced_actions = []
            lockstep_samples = []
            for sample in batch_samples:
                question = sample["question"]
                ground_truth = sample.get("answers") or sample["answer"]
                dataset = sample.get("dataset", "hotpot")
                logger.info(f"\n--- Processing Q [{dataset}]: {question[:80]}... ---")
                lockstep_samples.append((question, ground_truth, dataset))
                for g in range(num_gens):
                    lockstep_states.append(create_initial_state(question, sample["answer"], dataset=dataset))
                    forced_actions.append(
                        actions.ACTION_DEC_LLM
                        if g == 0 and not args.no_force_trajectory
                        else None
                    )

            lockstep_trajs, lockstep_final_states, lockstep_format_valid = rollout_batch_parallel(
                model,
                action_head,
                tokenizer,
                engine,
                lockstep_states,
                forced_actions,
                device,
                temperature=args.temperature,
                max_workers=min(16, max(8, len(lockstep_states))),
                use_action_mask=args.use_action_mask,
            )

            for sample_idx, (question, ground_truth, dataset) in enumerate(lockstep_samples):
                start = sample_idx * num_gens
                trajectories = lockstep_trajs[start:start + num_gens]
                rewards = []
                correct_flags = []

                for g, (traj, final_state, format_valid) in enumerate(zip(
                    trajectories,
                    lockstep_final_states[start:start + num_gens],
                    lockstep_format_valid[start:start + num_gens],
                ), start=1):
                    r, is_correct = compute_reward(
                        final_state,
                        ground_truth,
                        question,
                        format_valid,
                        joule_lambda=args.joule_lambda,
                    )
                    rewards.append(r)
                    correct_flags.append(is_correct)
                    batch_correct.append(float(is_correct))
                    batch_joules.append(float(final_state.get("total_joules", 0.0)) if final_state else 0.0)

                    for t_step in traj:
                        total_actions += 1
                        aid = t_step["action_id"]
                        if aid in _GENERATE_IDS: action_counts["generate"] += 1
                        elif aid in _KEYWORD_IDS: action_counts["keyword"] += 1
                        elif aid in _DENSE_IDS: action_counts["dense"] += 1
                        elif aid in _DECOMPOSE_IDS: action_counts["decompose"] += 1
                        elif aid in _REASON_IDS: action_counts["reason"] += 1

                    act_sequence = " -> ".join(str(t["action_id"]) for t in traj)
                    logger.info(f"  Gen {g}/{num_gens} | Path: [{act_sequence}] | Reward: {r:.3f}")

                batch_rewards.extend(rewards)
                sample_scaled_loss, sample_mean_kl, had_backward = grpo_loss(
                    model, action_head, tokenizer, trajectories, rewards, correct_flags,
                    args.joule_lambda, device,
                    batch_scale=expected_groups_per_window,
                    kl_coef=args.kl_coef,
                    clip_eps=args.clip_eps,
                    no_force_trajectory=args.no_force_trajectory,
                    uniform_returns=args.uniform_returns,
                    no_kl_decoupling=args.no_kl_decoupling,
                )
                if had_backward:
                    active_groups_in_window += 1
                batch_scaled_loss += sample_scaled_loss
                batch_mean_kl += sample_mean_kl

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if (step + 1) % args.gradient_accum == 0:
                if active_groups_in_window > 0:
                    # Compensate for zero-variance (all-fail) groups without blowing up variance
                    if active_groups_in_window < expected_groups_per_window:
                        grad_rescale = min(3.0, float(expected_groups_per_window) / float(active_groups_in_window))
                        for p in trainable_params:
                            if p.grad is not None:
                                p.grad.mul_(grad_rescale)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=0.5)
                    optimizer.step()
                    warmup_scheduler.step()
                optimizer.zero_grad()
                active_groups_in_window = 0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            avg_loss = batch_scaled_loss / BATCH_SIZE
            avg_kl = batch_mean_kl / BATCH_SIZE
            safe_total_actions = max(1, total_actions)
            mean_reward = float(np.mean(batch_rewards))
            mean_acc = float(np.mean(batch_correct))
            mean_joules = float(np.mean(batch_joules))
            avg_steps = total_actions / max(1, len(batch_rewards))
            current_lr = float(optimizer.param_groups[0]["lr"])

            logger.info(
                "\nStep [%d/%d] | Mean Batch Reward: %.3f | Acc: %.2f | Mean J: %.1f | Loss: %.4f | KL: %.4f",
                step + 1, args.total_steps, mean_reward, mean_acc, mean_joules, avg_loss, avg_kl
            )

            step_metrics = {
                "train/reward_mean": mean_reward,
                "train/loss": avg_loss,
                "train/kl": avg_kl,
                "train/lr": current_lr,
                "metrics/accuracy": mean_acc,
                "metrics/mean_joules": mean_joules,
                "metrics/avg_steps": avg_steps,
                "tools/generate_pct": action_counts["generate"] / safe_total_actions,
                "tools/keyword_pct": action_counts["keyword"] / safe_total_actions,
                "tools/dense_pct": action_counts["dense"] / safe_total_actions,
                "tools/decompose_pct": action_counts["decompose"] / safe_total_actions,
                "tools/reason_pct": action_counts["reason"] / safe_total_actions,
            }

            if use_wandb:
                wandb.log({**step_metrics, "step": step + 1})

            if tb_writer is not None:
                for tag, val in step_metrics.items():
                    tb_writer.add_scalar(tag, val, step + 1)
                tb_writer.flush()

            if (step + 1) % args.save_every == 0:
                latest_path = os.path.join(args.output_dir, "latest")
                save_adapter_checkpoint(
                    model,
                    action_head,
                    latest_path,
                    {
                        "step": step + 1,
                        "train_reward": mean_reward,
                        "train_accuracy": mean_acc,
                        "train_mean_joules": mean_joules,
                        "joule_lambda": args.joule_lambda,
                    },
                )
                logger.info("Saved latest checkpoint to %s (step %d)", latest_path, step + 1)
                if args.keep_all_checkpoints:
                    ckpt_path = os.path.join(args.output_dir, f"step_{step+1}")
                    os.makedirs(ckpt_path, exist_ok=True)
                    model.save_pretrained(ckpt_path, selected_adapters=["active_rl"])
                    torch.save(action_head.state_dict(), os.path.join(ckpt_path, ACTION_HEAD_FILENAME))
                    logger.info("Saved step checkpoint to %s", ckpt_path)

            if (step + 1) in snapshot_steps and not (
                args.keep_all_checkpoints and (step + 1) % args.save_every == 0
            ):
                ckpt_path = os.path.join(args.output_dir, f"step_{step+1}")
                os.makedirs(ckpt_path, exist_ok=True)
                model.save_pretrained(ckpt_path, selected_adapters=["active_rl"])
                torch.save(action_head.state_dict(), os.path.join(ckpt_path, ACTION_HEAD_FILENAME))
                logger.info("Saved scheduled grid checkpoint to %s", ckpt_path)

            if (step + 1) % args.eval_every == 0:
                logger.info(f"{'='*20} Evaluation Phase (Step {step+1}) {'='*20}")
                model.eval()
                action_head.eval()
                eval_rewards = []
                eval_accuracy = 0.0
                eval_joules = []
                eval_steps = []
                eval_multihop = 0
                eval_ds_correct: Dict[str, List[float]] = {}

                eval_chunk_size = 8
                for chunk_start in range(0, len(fixed_eval_samples), eval_chunk_size):
                    chunk = fixed_eval_samples[chunk_start:chunk_start + eval_chunk_size]
                    chunk_states = [
                        create_initial_state(
                            s["question"],
                            s.get("answer", ""),
                            dataset=s.get("dataset", "hotpot"),
                        )
                        for s in chunk
                    ]
                    chunk_trajs, chunk_final_states, chunk_format_valids = rollout_batch_parallel(
                        model,
                        action_head,
                        tokenizer,
                        engine,
                        chunk_states,
                        [None] * len(chunk_states),
                        device,
                        temperature=0.0,
                        max_workers=len(chunk_states),
                        use_action_mask=args.use_action_mask,
                    )
                    for eval_sample, traj, final_state, format_valid in zip(
                        chunk, chunk_trajs, chunk_final_states, chunk_format_valids
                    ):
                        eval_gt = eval_sample.get("answers") or eval_sample["answer"]
                        eval_r, is_correct = compute_reward(
                            final_state,
                            eval_gt,
                            eval_sample["question"],
                            format_valid,
                            joule_lambda=args.joule_lambda,
                        )
                        eval_rewards.append(eval_r)
                        eval_accuracy += float(is_correct)
                        eval_joules.append(float(final_state.get("total_joules", 0.0)) if final_state else 0.0)
                        eval_steps.append(len(traj))
                        ds_name = eval_sample.get("dataset", "hotpot")
                        eval_ds_correct.setdefault(ds_name, []).append(float(is_correct))
                        traj_aids = [t["action_id"] for t in traj]
                        if len(traj_aids) > 2 or any(a in (_REASON_IDS | _DECOMPOSE_IDS) for a in traj_aids):
                            eval_multihop += 1
                        logger.info(
                            "  [Eval][%s] Q: %s | Path: [%s] | Correct: %s | Reward: %.3f",
                            ds_name,
                            eval_sample["question"][:60],
                            " -> ".join(str(a) for a in traj_aids),
                            is_correct,
                            eval_r,
                        )

                if len(fixed_eval_samples) > 0:
                    mean_eval_reward = float(np.mean(eval_rewards))
                    mean_eval_acc = eval_accuracy / len(fixed_eval_samples)
                    mean_eval_joules = float(np.mean(eval_joules))
                    mean_eval_steps = float(np.mean(eval_steps))
                    mean_eval_multihop = eval_multihop / len(fixed_eval_samples)
                    ds_acc_summary = {
                        f"eval/accuracy_{ds}": float(np.mean(vals))
                        for ds, vals in sorted(eval_ds_correct.items())
                        if vals
                    }
                    ds_acc_str = " | ".join(
                        f"{ds}={100.0 * float(np.mean(vals)):.1f}%"
                        for ds, vals in sorted(eval_ds_correct.items())
                        if vals
                    )
                    logger.info(
                        "  => Mean Eval Reward: %.4f | Acc: %.4f (%s) | Mean Joules: %.1f J | Avg Steps: %.2f | Multi-Hop: %.1f%%",
                        mean_eval_reward, mean_eval_acc, ds_acc_str, mean_eval_joules, mean_eval_steps, 100.0 * mean_eval_multihop,
                    )
                    eval_payload = {
                        "eval/reward_mean": mean_eval_reward,
                        "eval/accuracy": mean_eval_acc,
                        "eval/mean_joules": mean_eval_joules,
                        "eval/avg_steps": mean_eval_steps,
                        "eval/multihop_pct": mean_eval_multihop,
                        **ds_acc_summary,
                    }
                    if use_wandb:
                        wandb.log({**eval_payload, "step": step + 1})
                    if tb_writer is not None:
                        for tag, val in eval_payload.items():
                            tb_writer.add_scalar(tag, val, step + 1)
                        tb_writer.flush()

                    eval_score = (mean_eval_reward, mean_eval_acc, -mean_eval_joules)
                    if best_eval_score is None or eval_score > best_eval_score:
                        best_eval_score = eval_score
                        best_path = os.path.join(args.output_dir, "best")
                        save_adapter_checkpoint(
                            model,
                            action_head,
                            best_path,
                            {
                                "step": step + 1,
                                "eval_reward": mean_eval_reward,
                                "eval_accuracy": mean_eval_acc,
                                "eval_mean_joules": mean_eval_joules,
                                "eval_avg_steps": mean_eval_steps,
                                "eval_samples": len(fixed_eval_samples),
                                "joule_lambda": args.joule_lambda,
                            },
                        )
                        logger.info(
                            "  => New best checkpoint saved to %s (step=%d, reward=%.4f, acc=%.4f, joules=%.1f J)",
                            best_path, step + 1, mean_eval_reward, mean_eval_acc, mean_eval_joules,
                        )

                model.train()
                action_head.train()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.info(f"{'='*60}")
    finally:
        if tb_writer is not None:
            tb_writer.close()
        engine.stop()

if __name__ == "__main__":
    main()