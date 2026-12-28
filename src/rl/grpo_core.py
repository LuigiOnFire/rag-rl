"""
Shared GRPO core for Thrifty RAG (GreenRAG).

Powers both SFT-warm-started GRPO (`scripts/05_train_grpo.py`) and SFT-free
GRPO-Zero (`scripts/05b_train_grpo_zero.py`) as well as KV-cached greedy rollout
in `scripts/06_eval_checkpoints.py`, ensuring apples-to-apples ablation parity.
"""

import collections
import copy
import json
import logging
import math
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

try:
    import wandb
except Exception:
    wandb = None

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

from src.agent import actions
from src.agent.actions import build_action_mask, get_valid_action_mask
from src.agent.prompts import format_state_for_prompt
from src.data.loader import MixedStreamer
from src.env.cost_table import get_router_decision_joules
from src.env.engine import GreenEngine, MultiCorpusEngine, corpus_type_for_dataset
from src.env.retriever import GlobalRetriever
from src.env.state import GreenState, create_initial_state
from src.oracle.judge import SoftJudge

logger = logging.getLogger(__name__)

# ── Shared Defaults ──
NUM_GENERATIONS = 4
BATCH_SIZE = 2
MAX_STEPS_PER_TRAJ = 15
CLIP_EPS = 0.1
SAVE_EVERY = 50
EVAL_EVERY = 50
EVAL_SAMPLES = 20
USE_WANDB = True
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "thrifty-rag-grpo")

_judge = SoftJudge()
_ACTION_TOKEN_TENSOR = None
ACTION_HEAD_FILENAME = "action_head.pt"

# ── Action Category Sets ──
_GENERATE_IDS = {actions.ACTION_GEN_SLM, actions.ACTION_GEN_LLM}
_DECOMPOSE_IDS = {actions.ACTION_DEC_LLM, actions.ACTION_DEC_RSN}
_REASON_IDS = {actions.ACTION_RSN_SLM, actions.ACTION_RSN_LLM}
_KEYWORD_IDS = {actions.ACTION_RET_KEY}
_DENSE_IDS = {actions.ACTION_RET_VEC}


def get_action_token_tensor(tokenizer, device) -> torch.Tensor:
    global _ACTION_TOKEN_TENSOR
    if _ACTION_TOKEN_TENSOR is None or _ACTION_TOKEN_TENSOR.device != device:
        token_ids = [
            tokenizer.encode(str(a), add_special_tokens=False)[-1]
            for a in range(9)
        ]
        _ACTION_TOKEN_TENSOR = torch.tensor(token_ids, dtype=torch.long, device=device)
    return _ACTION_TOKEN_TENSOR


def create_zero_action_head(
    hidden_size: int,
    device: torch.device,
    bias: bool = True,
) -> torch.nn.Linear:
    """Zero-initialized 9-action linear head so GRPO-Zero starts at exact uniform random selection."""
    head = torch.nn.Linear(hidden_size, 9, bias=bias, device=device, dtype=torch.float32)
    torch.nn.init.zeros_(head.weight)
    if head.bias is not None:
        torch.nn.init.zeros_(head.bias)
    return head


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
            logger.info("Loaded 9-action linear head from %s", path)
            return True
    return False


def _get_transformer_backbone(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model if hasattr(base, "model") else base


def forward_action_logits(
    model,
    action_head: torch.nn.Linear,
    inputs: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Computes [B, 9] action logits from final hidden state via zero-init linear head."""
    transformer = _get_transformer_backbone(model)
    outputs = transformer(**inputs, use_cache=False)
    last_hidden = outputs.last_hidden_state[:, -1, :].float()
    return action_head(last_hidden)


class KVCachedRouterSession:
    """
    Lossless prefix KV-cache session for append-only router prompts.

    Supports both standard LM-head routing (`action_head=None`) and zero-initialized
    9-action linear head routing (`action_head` provided, bypassing the 152k LM head).
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: torch.device,
        use_kv_cache: bool = True,
        action_head: Optional[torch.nn.Module] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.use_kv_cache = use_kv_cache
        self.action_head = action_head
        self.cached_input_ids: Optional[List[int]] = None
        self.past_key_values: Any = None
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def reset(self) -> None:
        self.cached_input_ids = None
        self.past_key_values = None

    def _encode_ids(self, prompt: str) -> List[int]:
        encoded = self.tokenizer(prompt, return_tensors="pt")
        raw = encoded["input_ids"]
        if hasattr(raw, "tolist"):
            ids = raw[0].tolist()
        elif isinstance(raw, list):
            ids = raw[0] if raw and isinstance(raw[0], list) else list(raw)
        else:
            ids = list(raw.data[0]) if isinstance(raw.data[0], list) else list(raw.data)
        return [int(x) for x in ids]

    def forward_action_logits(self, prompt: str) -> torch.Tensor:
        """Return [9] float action logits (via action_head if present, else sliced LM logits)."""
        with torch.no_grad():
            if self.action_head is not None:
                transformer = _get_transformer_backbone(self.model)
                if not self.use_kv_cache:
                    inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                    out = transformer(**inputs, use_cache=False)
                    last_hidden = out.last_hidden_state[0, -1, :].float()
                    return self.action_head(last_hidden)

                full_ids = self._encode_ids(prompt)
                can_reuse = (
                    self.past_key_values is not None
                    and self.cached_input_ids is not None
                    and 0 < len(self.cached_input_ids) < len(full_ids)
                    and full_ids[: len(self.cached_input_ids)] == self.cached_input_ids
                )
                if can_reuse:
                    delta_ids = full_ids[len(self.cached_input_ids) :]
                    input_ids = torch.tensor([delta_ids], dtype=torch.long, device=self.device)
                    attention_mask = torch.ones((1, len(full_ids)), dtype=torch.long, device=self.device)
                    out = transformer(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        past_key_values=self.past_key_values,
                        use_cache=True,
                    )
                    self.cache_hits += 1
                else:
                    self.past_key_values = None
                    input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
                    attention_mask = torch.ones((1, len(full_ids)), dtype=torch.long, device=self.device)
                    out = transformer(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=True,
                    )
                    self.cache_misses += 1

                self.past_key_values = getattr(out, "past_key_values", None)
                self.cached_input_ids = full_ids if self.past_key_values is not None else None
                last_hidden = out.last_hidden_state[0, -1, :].float()
                return self.action_head(last_hidden)

            logits = self.forward_last_logits(prompt)
            action_tokens = get_action_token_tensor(self.tokenizer, logits.device)
            return logits[action_tokens].float()

    def forward_last_logits(self, prompt: str) -> torch.Tensor:
        with torch.no_grad():
            if not self.use_kv_cache:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                return self.model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, :]

            full_ids = self._encode_ids(prompt)
            can_reuse = (
                self.past_key_values is not None
                and self.cached_input_ids is not None
                and 0 < len(self.cached_input_ids) < len(full_ids)
                and full_ids[: len(self.cached_input_ids)] == self.cached_input_ids
            )

            if can_reuse:
                delta_ids = full_ids[len(self.cached_input_ids) :]
                input_ids = torch.tensor([delta_ids], dtype=torch.long, device=self.device)
                attention_mask = torch.ones((1, len(full_ids)), dtype=torch.long, device=self.device)
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=self.past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
                self.cache_hits += 1
            else:
                self.past_key_values = None
                input_ids = torch.tensor([full_ids], dtype=torch.long, device=self.device)
                attention_mask = torch.ones((1, len(full_ids)), dtype=torch.long, device=self.device)
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=True,
                    logits_to_keep=1,
                )
                self.cache_misses += 1

            self.past_key_values = getattr(out, "past_key_values", None)
            self.cached_input_ids = full_ids if self.past_key_values is not None else None
            return out.logits[0, -1, :]


def compute_reward(
    final_state,
    ground_truth,
    question,
    format_valid,
    joule_lambda,
    step_cost_proxy: Optional[float] = None,
    num_steps: Optional[int] = None,
    **kwargs,
) -> Tuple[float, bool]:
    if final_state is None or not format_valid:
        return -0.10, False

    final_answer = (final_state.get("answer") or "").strip()
    status = final_state.get("status")

    if not final_answer or status not in ("SOLVED", "FAILED"):
        return -0.25, False

    proxy_val = float(step_cost_proxy) if step_cost_proxy is not None else 0.0
    if proxy_val > 0.0:
        steps = num_steps if num_steps is not None else len(final_state.get("history") or [])
        effective_cost = proxy_val * max(1, int(steps))
    else:
        effective_cost = max(0.0, float(final_state.get("total_joules", 0.0)))

    final_answer = final_state.get("answer") or ""
    is_correct, _reason = _judge.judge(final_answer, ground_truth, question)

    if is_correct:
        # Energy-discounted SMDP terminal return (or uniform hop-count proxy when step_cost_proxy > 0)
        reward = math.exp(-joule_lambda * effective_cost)
        return reward, True
    # Equal flat penalty for all failures: avoids discouraging exploratory multi-hop/decomposition
    return -0.10, False


_NON_EVIDENCE_ANSWERS = {"", "yes", "no", "true", "false", "unknown", "none", "null"}


def canonical_tool_signature(traj: List[Dict[str, Any]], max_len: int = 6) -> Tuple[int, ...]:
    """
    Deduplicated canonical action-path signature for count-based UCB exploration.
    Collapses consecutive duplicate action IDs (e.g., [2, 2, 2, 1] -> (2, 1)) and caps
    length at `max_len` so retrieval spam or long oscillating loops cannot farm novelty.
    """
    sig: List[int] = []
    for step in traj:
        aid = int(step["action_id"])
        if not sig or sig[-1] != aid:
            sig.append(aid)
            if len(sig) >= max_len:
                break
    return tuple(sig)


class ToolSignatureUCB:
    """Sliding-window count-based UCB novelty tracker over deduplicated tool signatures."""

    def __init__(self, window: int = 256):
        self.window = max(1, int(window))
        self._history: collections.deque = collections.deque()
        self._counts: collections.Counter = collections.Counter()

    @staticmethod
    def effective_coef(step: int, ucb_coef: float, anneal_steps: int) -> float:
        base = float(ucb_coef)
        if base <= 0.0:
            return 0.0
        if anneal_steps <= 0:
            return base
        frac = max(0.0, 1.0 - float(step) / float(anneal_steps))
        return base * frac

    def score_and_record_group(
        self,
        trajectories: List[List[Dict[str, Any]]],
        rewards: List[float],
        correct_flags: List[bool],
        step: int,
        ucb_coef: float,
        anneal_steps: int,
    ) -> List[float]:
        beta_t = self.effective_coef(step, ucb_coef, anneal_steps)
        sigs = [canonical_tool_signature(t) for t in trajectories]
        if beta_t <= 0.0:
            return [0.0] * len(trajectories)

        group_counts = collections.Counter(sigs)
        bonuses: List[float] = []
        for sig, raw_r, is_corr in zip(sigs, rewards, correct_flags):
            is_timeout = (not is_corr) and (raw_r <= -0.20)
            if is_timeout or not sig:
                bonuses.append(0.0)
            else:
                count = self._counts[sig] + max(0, group_counts[sig] - 1)
                bonuses.append(beta_t / math.sqrt(float(count) + 1.0))

        for sig in sigs:
            if not sig:
                continue
            self._history.append(sig)
            self._counts[sig] += 1
            while len(self._history) > self.window:
                old = self._history.popleft()
                self._counts[old] -= 1
                if self._counts[old] <= 0:
                    del self._counts[old]

        return bonuses


def _normalize_evidence_text(text: str) -> str:
    s = str(text or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def compute_evidence_potential(state: Optional[GreenState], ground_truth: Any) -> float:
    """
    Training-only state potential Phi(s) in {0.0, 1.0} for Ng et al. (1999) PBRS:
    returns 1.0 if any normalized ground-truth answer appears as a whole-word match
    in the retrieved documents of `state`, else 0.0.
    """
    if not state or ground_truth is None:
        return 0.0
    docs = state.get("documents") or []
    if not docs:
        return 0.0

    gt_list = ground_truth if isinstance(ground_truth, (list, tuple, set)) else [ground_truth]
    norm_gts = []
    for gt in gt_list:
        ng = _normalize_evidence_text(str(gt))
        if ng and ng not in _NON_EVIDENCE_ANSWERS:
            norm_gts.append(ng)
    if not norm_gts:
        return 0.0

    doc_chunks = []
    for d in docs:
        if isinstance(d, dict):
            doc_chunks.append(f"{d.get('title', '')} {d.get('content', '')}")
        else:
            doc_chunks.append(str(d))
    norm_corpus = f" {_normalize_evidence_text(' '.join(doc_chunks))} "
    for ng in norm_gts:
        if f" {ng} " in norm_corpus:
            return 1.0
    return 0.0


def compute_causal_returns(
    traj: List[Dict[str, Any]],
    root_reward: float,
    is_correct: bool,
    joule_lambda: float,
    ucb_bonus: float = 0.0,
    pbrs_coef: float = 0.0,
    final_evidence_phi: float = 0.0,
    step_cost_proxy: Optional[float] = None,
) -> List[float]:
    """
    Computes Energy-Discounted SMDP Bellman causal return-to-go G_{i,t} for each step t:
      - Extrinsic: exp(-joule_lambda * sum_{k=t}^{T-1} c_{i,k}) for solved trajectories
        (where c_{i,k} is physical step_joules, or flat `step_cost_proxy` for the hop-count proxy baseline),
        flat `root_reward` (-0.10 fail / -0.25 timeout) for failed trajectories.
      - Optional intrinsic (non-timeout trajectories only):
          + ucb_bonus  (annealed deduplicated tool-signature count UCB)
          + pbrs_coef * (exp(-joule_lambda * C_{t:T-1}) * Phi_eff(s_final) - Phi(s_t))
        where Phi_eff(s_final) = 1.0 if is_correct else final_evidence_phi so exact
        energy ordering among solved trajectories (including parametric [0]/[1]) is preserved.
    """
    n_steps = len(traj)
    if n_steps == 0:
        return []

    is_timeout = (not is_correct) and (root_reward <= -0.20)
    proxy_val = float(step_cost_proxy) if step_cost_proxy is not None else 0.0
    rem_discounts = [1.0] * n_steps
    remaining_cost = 0.0
    for t in range(n_steps - 1, -1, -1):
        step_c = proxy_val if proxy_val > 0.0 else max(0.0, float(traj[t].get("step_joules", 0.0)))
        remaining_cost += step_c
        rem_discounts[t] = math.exp(-joule_lambda * remaining_cost)

    if is_correct:
        returns = list(rem_discounts)
    else:
        returns = [root_reward] * n_steps

    if not is_timeout:
        ucb_val = max(0.0, float(ucb_bonus))
        pbrs_val = max(0.0, float(pbrs_coef))
        phi_final = 1.0 if is_correct else float(final_evidence_phi)
        for t in range(n_steps):
            if ucb_val > 0.0:
                returns[t] += ucb_val
            if pbrs_val > 0.0:
                phi_t = float(traj[t].get("evidence_phi", 0.0))
                returns[t] += pbrs_val * (rem_discounts[t] * phi_final - phi_t)
    return returns


def effective_pbrs_coef(step: int, pbrs_coef: float, anneal_steps: int = 0) -> float:
    """Linearly anneals PBRS weight beta to 0.0 over `anneal_steps` (0 = constant)."""
    base = max(0.0, float(pbrs_coef))
    if base <= 0.0:
        return 0.0
    if anneal_steps <= 0:
        return base
    frac = max(0.0, 1.0 - float(step) / float(anneal_steps))
    return base * frac


def _compute_rem_discounts(
    traj: List[Dict[str, Any]],
    joule_lambda: float,
    step_cost_proxy: Optional[float] = None,
) -> List[float]:
    n_steps = len(traj)
    if n_steps == 0:
        return []
    proxy_val = float(step_cost_proxy) if step_cost_proxy is not None else 0.0
    rem_discounts = [1.0] * n_steps
    remaining_cost = 0.0
    for t in range(n_steps - 1, -1, -1):
        step_c = proxy_val if proxy_val > 0.0 else max(0.0, float(traj[t].get("step_joules", 0.0)))
        remaining_cost += step_c
        rem_discounts[t] = math.exp(-joule_lambda * remaining_cost)
    return rem_discounts


def compute_step_advantages(
    trajectories: List[List[Dict[str, Any]]],
    rewards: List[float],
    correct_flags: List[bool],
    joule_lambda: float,
    no_force_trajectory: bool,
    uniform_returns: bool = False,
    ucb_bonuses: Optional[List[float]] = None,
    pbrs_coef: float = 0.0,
    final_evidence_phis: Optional[List[float]] = None,
    step_cost_proxy: Optional[float] = None,
    decoupled_advantage: bool = False,
    eff_adv_weight: float = 0.30,
    eff_std_floor: float = 0.05,
) -> Tuple[Optional[List[List[float]]], bool]:
    """
    Computes depth-aligned Dr. GRPO advantages A_{i,t} = G_{i,t} - mean(G_{.,t}).
    At depth t, the comparison cohort includes rollouts still active at step t
    plus rollouts already absorbed into a solved terminal state (G^abs = exp(0) = 1.0).

    When `decoupled_advantage=True` (GDPO / MO-GRPO style), accuracy and energy
    efficiency are separated before advantage computation:
      A_{i,t} = A^{acc}_{i,t} (unnormalized Dr. GRPO)
                + eff_adv_weight * I[correct_i] * (e_it - mu_E) / max(std_E, eff_std_floor)
    preventing high-variance binary accuracy from drowning out energy-saving gradients
    on all-passed easy queries while never inflating penalties on exploratory misses.
    """
    n_trajs = len(trajectories)
    ucb_list = list(ucb_bonuses) if ucb_bonuses is not None else [0.0] * n_trajs
    phi_list = list(final_evidence_phis) if final_evidence_phis is not None else [0.0] * n_trajs
    has_intrinsic = (float(pbrs_coef) > 0.0) or any(float(b) > 0.0 for b in ucb_list)
    proxy_val = float(step_cost_proxy) if step_cost_proxy is not None else 0.0

    rem_discounts_list = [
        _compute_rem_discounts(traj, joule_lambda, step_cost_proxy=step_cost_proxy)
        for traj in trajectories
    ]

    if decoupled_advantage:
        # Accuracy component uses 1.0 on solved trajectories + flat fail/timeout penalty + intrinsic
        step_returns = []
        extrinsic_returns = []
        for traj, r, corr, ub, fp, rems in zip(
            trajectories, rewards, correct_flags, ucb_list, phi_list, rem_discounts_list
        ):
            n_s = len(traj)
            base_acc = 1.0 if corr else float(r)
            is_to = (not corr) and (r <= -0.20)
            ext_vec = [base_acc] * n_s
            ret_vec = list(ext_vec)
            if not is_to:
                ucb_val = max(0.0, float(ub))
                pbrs_val = max(0.0, float(pbrs_coef))
                phi_final = 1.0 if corr else float(fp)
                for t in range(n_s):
                    if ucb_val > 0.0:
                        ret_vec[t] += ucb_val
                    if pbrs_val > 0.0:
                        phi_t = float(traj[t].get("evidence_phi", 0.0))
                        disc_t = rems[0] if uniform_returns else rems[t]
                        ret_vec[t] += pbrs_val * (disc_t * phi_final - phi_t)
            step_returns.append(ret_vec)
            extrinsic_returns.append(ext_vec)
    elif uniform_returns:
        step_returns = []
        extrinsic_returns = []
        for traj, r, corr, ub, fp in zip(trajectories, rewards, correct_flags, ucb_list, phi_list):
            is_to = (not corr) and (r <= -0.20)
            intr = 0.0
            if not is_to:
                intr += max(0.0, float(ub))
                if float(pbrs_coef) > 0.0:
                    tot_c = (
                        proxy_val * len(traj)
                        if proxy_val > 0.0
                        else sum(max(0.0, float(s.get("step_joules", 0.0))) for s in traj)
                    )
                    phi_f = 1.0 if corr else float(fp)
                    intr += float(pbrs_coef) * (math.exp(-joule_lambda * tot_c) * phi_f)
            step_returns.append([r + intr] * len(traj))
            extrinsic_returns.append([r] * len(traj))
    else:
        step_returns = [
            compute_causal_returns(
                traj, r, corr, joule_lambda,
                ucb_bonus=ub, pbrs_coef=pbrs_coef, final_evidence_phi=fp,
                step_cost_proxy=step_cost_proxy,
            )
            for traj, r, corr, ub, fp in zip(trajectories, rewards, correct_flags, ucb_list, phi_list)
        ]
        extrinsic_returns = [
            compute_causal_returns(traj, r, corr, joule_lambda, step_cost_proxy=step_cost_proxy)
            for traj, r, corr in zip(trajectories, rewards, correct_flags)
        ]

    if no_force_trajectory:
        active_indices = [i for i, traj in enumerate(trajectories) if len(traj) > 0]
    else:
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
    is_timeout_flags = [
        (not correct_flags[i]) and (rewards[i] <= -0.20) for i in range(n_trajs)
    ]
    all_failed_extrinsic = not any(correct_flags[i] for i in active_indices)

    step_advantages = [[0.0] * len(traj) for traj in trajectories]
    any_nonzero = False

    if uniform_returns and not decoupled_advantage:
        non_to_intrs = [
            step_returns[i][0] - extrinsic_returns[i][0]
            for i in active_indices
            if not is_timeout_flags[i]
        ]
        mean_non_to_intr = (sum(non_to_intrs) / len(non_to_intrs)) if non_to_intrs else 0.0
        for i in active_indices:
            adv = step_returns[i][0] - root_mean
            if all_failed_extrinsic:
                if is_timeout_flags[i] or not has_intrinsic:
                    adv = min(0.0, adv)
                else:
                    intr_i = step_returns[i][0] - extrinsic_returns[i][0]
                    adv = min(adv, max(0.0, intr_i - mean_non_to_intr))
            step_advantages[i] = [adv] * len(trajectories[i])
            if abs(adv) >= 1e-8:
                any_nonzero = True
    else:
        safe_floor = max(1e-6, float(eff_std_floor))
        eff_w = float(eff_adv_weight)
        for t in range(max_len):
            cohort_vals = []
            non_to_intrs_t = []
            for i in active_indices:
                if t < len(trajectories[i]):
                    cohort_vals.append(step_returns[i][t])
                    if not is_timeout_flags[i]:
                        non_to_intrs_t.append(step_returns[i][t] - extrinsic_returns[i][t])
                elif correct_flags[i]:
                    cohort_vals.append(1.0 + max(0.0, float(ucb_list[i])))

            if len(cohort_vals) >= 2:
                baseline_t = sum(cohort_vals) / len(cohort_vals)
                all_failed_t = all_failed_extrinsic
            else:
                baseline_t = root_mean
                all_failed_t = all_failed_extrinsic

            mean_non_to_intr_t = (sum(non_to_intrs_t) / len(non_to_intrs_t)) if non_to_intrs_t else 0.0

            # Conditioned energy-efficiency stats over solved peers only (GDPO decoupled mode)
            eff_mean_t = 0.0
            eff_denom_t = safe_floor
            has_eff_t = False
            if decoupled_advantage and eff_w > 0.0:
                eff_cohort = []
                for i in active_indices:
                    if not correct_flags[i]:
                        continue
                    if uniform_returns:
                        eff_cohort.append(rem_discounts_list[i][0])
                    elif t < len(trajectories[i]):
                        eff_cohort.append(rem_discounts_list[i][t])
                    else:
                        eff_cohort.append(1.0)
                if len(eff_cohort) >= 2:
                    eff_mean_t = sum(eff_cohort) / len(eff_cohort)
                    eff_var_t = sum((v - eff_mean_t) ** 2 for v in eff_cohort) / len(eff_cohort)
                    eff_denom_t = max(math.sqrt(eff_var_t), safe_floor)
                    has_eff_t = True

            for i in active_indices:
                if t < len(trajectories[i]):
                    adv = step_returns[i][t] - baseline_t
                    if all_failed_t:
                        if is_timeout_flags[i] or not has_intrinsic:
                            adv = min(0.0, adv)
                        else:
                            intr_it = step_returns[i][t] - extrinsic_returns[i][t]
                            adv = min(adv, max(0.0, intr_it - mean_non_to_intr_t))
                    if has_eff_t and correct_flags[i]:
                        e_it = rem_discounts_list[i][0] if uniform_returns else rem_discounts_list[i][t]
                        adv += eff_w * (e_it - eff_mean_t) / eff_denom_t
                    step_advantages[i][t] = adv
                    if abs(adv) >= 1e-8:
                        any_nonzero = True

    if not any_nonzero:
        return None, False

    all_passed = all(correct_flags[i] for i in active_indices)
    return step_advantages, all_passed


def sample_action(
    model,
    tokenizer,
    prompt: str,
    device: torch.device,
    valid_mask: torch.Tensor,
    temperature: float = 0.8,
    forced_action_id: Optional[int] = None,
    kv_session: Optional[KVCachedRouterSession] = None,
    action_head: Optional[torch.nn.Module] = None,
) -> Tuple[int, int, torch.Tensor]:
    with torch.no_grad():
        if kv_session is not None:
            action_logits = kv_session.forward_action_logits(prompt)
            action_tokens = get_action_token_tensor(tokenizer, action_logits.device)
        elif action_head is not None:
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            action_logits = forward_action_logits(model, action_head, inputs)[0]
            action_tokens = get_action_token_tensor(tokenizer, action_logits.device)
        else:
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            logits = model(**inputs, logits_to_keep=1).logits[0, -1, :]
            action_tokens = get_action_token_tensor(tokenizer, logits.device)
            action_logits = logits[action_tokens].float()

        action_logits = action_logits.masked_fill(~valid_mask, -1e9)
        action_log_probs = F.log_softmax(action_logits, dim=-1)

        if forced_action_id is not None:
            action_idx = forced_action_id
        elif temperature <= 0.0:
            action_idx = torch.argmax(action_logits).item()
        else:
            scaled_logits = action_logits / max(temperature, 1e-4)
            probs = torch.softmax(scaled_logits, dim=-1)
            action_idx = torch.multinomial(probs, num_samples=1).item()

        old_logp = action_log_probs[action_idx].detach()

    return int(action_idx), int(action_tokens[action_idx].item()), old_logp


def rollout_one_trajectory(
    model,
    tokenizer,
    engine,
    initial_state: GreenState,
    device: torch.device,
    temperature: float = 0.8,
    forced_root_action: Optional[int] = None,
    use_action_mask: bool = False,
    use_kv_cache: bool = True,
    action_head: Optional[torch.nn.Module] = None,
) -> Tuple[List[Dict[str, Any]], Optional[GreenState], bool]:
    model.set_adapter("active_rl")
    model.eval()
    if action_head is not None:
        action_head.eval()

    state = copy.deepcopy(initial_state)
    trajectory_steps: List[Dict[str, Any]] = []
    format_valid = False
    kv_session = KVCachedRouterSession(
        model, tokenizer, device, use_kv_cache=use_kv_cache, action_head=action_head
    )
    prev_doc_count = len(state.get("documents", []))

    try:
        for step_i in range(MAX_STEPS_PER_TRAJ):
            prompt = format_state_for_prompt(state, max_steps=MAX_STEPS_PER_TRAJ) + " Action: "
            valid_mask = build_action_mask(
                state, device, use_action_mask=use_action_mask, max_steps=MAX_STEPS_PER_TRAJ
            )

            cur_doc_count = len(state.get("documents", []))
            new_docs_for_router = max(0, cur_doc_count - prev_doc_count)
            router_step_j = get_router_decision_joules(
                new_docs=new_docs_for_router,
                total_docs=cur_doc_count,
                step_i=step_i,
                kv_cached=use_kv_cache,
            )
            prev_doc_count = cur_doc_count

            current_force = forced_root_action if step_i == 0 else None
            action_id, token_id, old_logp = sample_action(
                model,
                tokenizer,
                prompt,
                device,
                valid_mask,
                temperature=temperature,
                forced_action_id=current_force,
                kv_session=kv_session,
                action_head=action_head,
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
                if router_step_j > 0.0:
                    new_state["total_joules"] = float(new_state.get("total_joules", prev_joules)) + router_step_j
                format_valid = True
            except Exception as exc:
                logger.warning("Engine step error: %s", exc)
                break

            curr_joules = float(new_state.get("total_joules", prev_joules))
            trajectory_steps[-1]["step_joules"] = max(0.0, curr_joules - prev_joules)

            state = new_state
            if state.get("status") in ("SOLVED", "FAILED"):
                break
    finally:
        kv_session.reset()

    return trajectory_steps, state, format_valid


def rollout_batch_parallel(
    model,
    tokenizer,
    engine,
    initial_states: List[GreenState],
    forced_root_actions: List[Optional[int]],
    device: torch.device,
    temperature: float = 0.8,
    max_workers: int = 8,
    use_action_mask: bool = False,
    use_kv_cache: bool = True,
    action_head: Optional[torch.nn.Module] = None,
    ground_truths: Optional[List[Any]] = None,
):
    model.set_adapter("active_rl")
    model.eval()
    if action_head is not None:
        action_head.eval()
    tokenizer.padding_side = "left"

    n = len(initial_states)
    states = [copy.deepcopy(s) for s in initial_states]
    trajs: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    format_valids = [False] * n
    active = [True] * n
    prev_doc_counts = [len(s.get("documents", [])) for s in states]
    kv_sessions = [
        KVCachedRouterSession(
            model, tokenizer, device, use_kv_cache=use_kv_cache, action_head=action_head
        )
        for _ in range(n)
    ]

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for step_i in range(MAX_STEPS_PER_TRAJ):
                active_idxs = [i for i in range(n) if active[i]]
                if not active_idxs:
                    break

                futures = {}
                router_step_joules: Dict[int, float] = {}

                for idx in active_idxs:
                    prompt = format_state_for_prompt(states[idx], max_steps=MAX_STEPS_PER_TRAJ) + " Action: "
                    valid_mask = build_action_mask(
                        states[idx], device, use_action_mask=use_action_mask, max_steps=MAX_STEPS_PER_TRAJ
                    )

                    cur_docs = len(states[idx].get("documents", []))
                    new_docs = max(0, cur_docs - prev_doc_counts[idx])
                    router_step_joules[idx] = get_router_decision_joules(
                        new_docs=new_docs,
                        total_docs=cur_docs,
                        step_i=step_i,
                        kv_cached=use_kv_cache,
                    )
                    prev_doc_counts[idx] = cur_docs

                    forced = forced_root_actions[idx] if step_i == 0 else None
                    act_id, tok_id, old_logp = sample_action(
                        model,
                        tokenizer,
                        prompt,
                        device,
                        valid_mask,
                        temperature=temperature,
                        forced_action_id=forced,
                        kv_session=kv_sessions[idx],
                        action_head=action_head,
                    )

                    evidence_phi = (
                        compute_evidence_potential(states[idx], ground_truths[idx])
                        if ground_truths is not None
                        else 0.0
                    )
                    trajs[idx].append({
                        "step_i": step_i,
                        "prompt": prompt,
                        "action_id": act_id,
                        "target_token_id": tok_id,
                        "old_logprob": old_logp,
                        "valid_mask": valid_mask.cpu(),
                        "prev_joules": float(states[idx].get("total_joules", 0.0)),
                        "evidence_phi": evidence_phi,
                    })
                    futures[idx] = pool.submit(engine.step, states[idx], act_id)

                for idx, fut in futures.items():
                    try:
                        new_state = fut.result()
                        rj = router_step_joules.get(idx, 0.0)
                        if rj > 0.0:
                            new_state["total_joules"] = float(new_state.get("total_joules", 0.0)) + rj
                        format_valids[idx] = True
                        states[idx] = new_state
                        step_j = max(0.0, float(new_state.get("total_joules", 0.0)) - trajs[idx][-1]["prev_joules"])
                        trajs[idx][-1]["step_joules"] = step_j
                        if new_state.get("status") in ("SOLVED", "FAILED"):
                            active[idx] = False
                            kv_sessions[idx].reset()
                    except Exception as exc:
                        logger.warning("Engine step error on rollout %d: %s", idx, exc)
                        trajs[idx][-1]["step_joules"] = 0.0
                        active[idx] = False
                        kv_sessions[idx].reset()
    finally:
        for sess in kv_sessions:
            sess.reset()

    return trajs, states, format_valids


def grpo_loss(
    model,
    tokenizer,
    trajectories: List[List[Dict[str, Any]]],
    rewards: List[float],
    correct_flags: List[bool],
    joule_lambda: float,
    device: torch.device,
    batch_scale: float = 1.0,
    kl_coef: float = 0.0015,
    clip_eps: float = CLIP_EPS,
    clip_eps_high: Optional[float] = None,
    ent_coef: float = 0.0,
    no_force_trajectory: bool = True,
    uniform_returns: bool = False,
    no_kl_decoupling: bool = False,
    reference_mode: str = "adapter",
    action_head: Optional[torch.nn.Module] = None,
    metrics_out: Optional[Dict[str, float]] = None,
    ucb_bonuses: Optional[List[float]] = None,
    pbrs_coef: float = 0.0,
    final_evidence_phis: Optional[List[float]] = None,
    step_cost_proxy: Optional[float] = None,
    decoupled_advantage: bool = False,
    eff_adv_weight: float = 0.30,
    eff_std_floor: float = 0.05,
) -> Tuple[float, float, bool]:
    """
    Computes clipped Dr. GRPO / DAPO policy-gradient loss with optional categorical KL,
    always-on Shannon entropy regularization, annealed tool-signature UCB novelty,
    Ng et al. (1999) potential-based evidence-gain shaping (PBRS), and optional
    GDPO decoupled accuracy/energy advantage normalization.
    """
    step_advantages, all_passed = compute_step_advantages(
        trajectories=trajectories,
        rewards=rewards,
        correct_flags=correct_flags,
        joule_lambda=joule_lambda,
        no_force_trajectory=no_force_trajectory,
        uniform_returns=uniform_returns,
        ucb_bonuses=ucb_bonuses,
        pbrs_coef=pbrs_coef,
        final_evidence_phis=final_evidence_phis,
        step_cost_proxy=step_cost_proxy,
        decoupled_advantage=decoupled_advantage,
        eff_adv_weight=eff_adv_weight,
        eff_std_floor=eff_std_floor,
    )
    if step_advantages is None:
        if metrics_out is not None:
            metrics_out["entropy"] = 0.0
        return 0.0, 0.0, False

    effective_kl_coef = 0.0 if (all_passed and not no_kl_decoupling) else float(kl_coef)
    eps_low = float(clip_eps)
    eps_high = float(clip_eps_high) if clip_eps_high is not None else eps_low
    ent_weight = float(ent_coef)

    num_valid = sum(1 for t in trajectories if len(t) > 0)
    if num_valid == 0:
        if metrics_out is not None:
            metrics_out["entropy"] = 0.0
        return 0.0, 0.0, False

    total_loss = 0.0
    total_kl = 0.0
    total_entropy = 0.0
    had_backward = False

    for traj, step_advs, raw_r, is_corr in zip(
        trajectories, step_advantages, rewards, correct_flags
    ):
        if not traj:
            continue
        traj_norm = float(len(traj))

        is_timeout = (not is_corr) and (raw_r <= -0.20)
        in_subquery_loop = False

        for step_data, adv_val in zip(traj, step_advs):
            step_i = step_data.get("step_i", 0)
            act_id = step_data["action_id"]

            if abs(adv_val) < 1e-8:
                if act_id in _DECOMPOSE_IDS:
                    in_subquery_loop = True
                continue

            if is_timeout and step_i == 0 and len(traj) > 1:
                continue

            if not no_force_trajectory and is_corr and adv_val < 0.0 and in_subquery_loop:
                continue
            if act_id in _DECOMPOSE_IDS:
                in_subquery_loop = True

            advantage = torch.tensor(adv_val, dtype=torch.float32, device=device)
            prompt = step_data["prompt"]
            old_logp = step_data["old_logprob"].to(device)
            valid_mask = step_data["valid_mask"].to(device)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)

            ref_log_probs = None
            if action_head is not None:
                # 1. Exact uniform reference over valid actions (cheap 9-element vector; zero forward pass)
                ref_logits = torch.zeros(9, dtype=torch.float32, device=device).masked_fill(~valid_mask, -1e9)
                ref_log_probs = F.log_softmax(ref_logits, dim=-1)

                # 2. Active Policy (LoRA + 9-action linear head)
                model.set_adapter("active_rl")
                model.train()
                action_head.train()
                active_logits = forward_action_logits(model, action_head, inputs)[0]
                active_logits = active_logits.masked_fill(~valid_mask, -1e9)
                active_log_probs = F.log_softmax(active_logits, dim=-1)
                active_probs = F.softmax(active_logits, dim=-1)
            else:
                # 1. Reference Model Log-probs (short-circuited when KL-free to save ~30-40% update time)
                if effective_kl_coef > 0.0:
                    if reference_mode == "disable_adapter":
                        model.eval()
                        with model.disable_adapter(), torch.no_grad():
                            ref_out = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, :]
                            action_tokens = get_action_token_tensor(tokenizer, ref_out.device)
                            ref_logits = ref_out[action_tokens].float()
                            ref_logits = ref_logits.masked_fill(~valid_mask, -1e9)
                            ref_log_probs = F.log_softmax(ref_logits, dim=-1)
                    else:
                        model.set_adapter("reference")
                        model.eval()
                        with torch.no_grad():
                            ref_out = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, :]
                            action_tokens = get_action_token_tensor(tokenizer, ref_out.device)
                            ref_logits = ref_out[action_tokens].float()
                            ref_logits = ref_logits.masked_fill(~valid_mask, -1e9)
                            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

                # 2. Active Model Log-probs (Trainable Policy)
                model.set_adapter("active_rl")
                model.train()
                active_out = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, :]
                action_tokens = get_action_token_tensor(tokenizer, active_out.device)
                active_logits = active_out[action_tokens].float()
                active_logits = active_logits.masked_fill(~valid_mask, -1e9)
                active_log_probs = F.log_softmax(active_logits, dim=-1)
                active_probs = F.softmax(active_logits, dim=-1)

            # 3. PPO / DAPO Asymmetric Clipped Surrogate Loss (Clip-Higher)
            active_logp = active_log_probs[act_id]
            ratio = torch.exp(active_logp - old_logp)
            surr1 = -advantage * ratio
            surr2 = -advantage * torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            pg_loss = torch.max(surr1, surr2)

            # 4. Exact Analytic Categorical KL (when reference computed) & Shannon Entropy over valid actions
            masked_logp = active_log_probs.masked_fill(~valid_mask, 0.0)
            entropy = -(active_probs * masked_logp).sum()
            if ref_log_probs is not None:
                kl = (active_probs * (masked_logp - ref_log_probs.masked_fill(~valid_mask, 0.0))).sum()
                kl_val = float(kl.item())
                kl_loss = effective_kl_coef * kl if effective_kl_coef > 0.0 else 0.0
            else:
                kl_val = 0.0
                kl_loss = 0.0

            ent_loss = -ent_weight * entropy if ent_weight > 0.0 else 0.0

            step_loss = (pg_loss + kl_loss + ent_loss) * (1.0 / (traj_norm * num_valid * batch_scale))
            step_loss.backward()
            had_backward = True

            kl_item = float(kl_loss.item()) if isinstance(kl_loss, torch.Tensor) else float(kl_loss)
            ent_item = float(ent_loss.item()) if isinstance(ent_loss, torch.Tensor) else float(ent_loss)
            total_loss += (pg_loss.item() + kl_item + ent_item) / len(traj)
            total_kl += kl_val / len(traj)
            total_entropy += float(entropy.item()) / len(traj)

    if metrics_out is not None:
        metrics_out["entropy"] = total_entropy / num_valid
    return total_loss / num_valid, total_kl / num_valid, had_backward


def save_adapter_checkpoint(
    model,
    dest_dir: str,
    meta: Dict[str, Any],
    action_head: Optional[torch.nn.Module] = None,
) -> None:
    """Crash-safe replacement of an adapter (+ optional action head) checkpoint directory."""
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
    if action_head is not None:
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


def run_grpo_training_loop(
    model,
    tokenizer,
    args,
    device: torch.device,
    reference_mode: str = "adapter",
    action_head: Optional[torch.nn.Module] = None,
) -> None:
    """Shared training + periodic greedy evaluation loop for GRPO-SFT and GRPO-Zero."""
    use_wandb = USE_WANDB and not args.no_wandb and wandb is not None
    snapshot_steps = parse_save_steps(args.save_steps)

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

    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0

    model.set_adapter("active_rl")
    lora_params = [p for p in model.parameters() if p.requires_grad]
    if action_head is not None:
        head_params = list(action_head.parameters())
        trainable_params = lora_params + head_params
        head_lr_mult = float(getattr(args, "head_lr_mult", 5.0))
        optimizer = AdamW(
            [
                {"params": lora_params, "lr": args.learning_rate},
                {"params": head_params, "lr": args.learning_rate * head_lr_mult},
            ],
            betas=(args.adam_beta1, 0.999),
        )
    else:
        trainable_params = lora_params
        optimizer = AdamW(
            lora_params,
            lr=args.learning_rate,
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

    use_kv_cache = not getattr(args, "no_kv_cache", False)
    rollout_temp = float(getattr(args, "temperature", 0.8))
    batch_size = max(1, int(getattr(args, "batch_size", BATCH_SIZE)))
    num_gens = max(2, int(getattr(args, "num_generations", NUM_GENERATIONS)))
    clip_eps_high = getattr(args, "clip_eps_high", None)
    ent_coef = float(getattr(args, "ent_coef", 0.0))
    ucb_coef = float(getattr(args, "ucb_coef", 0.0))
    ucb_window = int(getattr(args, "ucb_window", 256))
    ucb_anneal_steps = int(getattr(args, "ucb_anneal_steps", 1500))
    pbrs_coef = float(getattr(args, "pbrs_coef", 0.0))
    pbrs_anneal_steps = int(getattr(args, "pbrs_anneal_steps", 0))
    decoupled_adv = bool(getattr(args, "decoupled_advantage", False))
    eff_adv_weight = float(getattr(args, "eff_adv_weight", 0.30))
    eff_std_floor = float(getattr(args, "eff_std_floor", 0.05))
    step_cost_proxy_raw = float(getattr(args, "step_cost_proxy", 0.0) or 0.0)
    step_cost_proxy = step_cost_proxy_raw if step_cost_proxy_raw > 0.0 else None
    ucb_tracker = ToolSignatureUCB(window=ucb_window) if ucb_coef > 0.0 else None
    logger.info(
        "Beginning GRPO training (%s | action_head=%s(bias=%s) | kv_cache=%s | action_mask=%s | force_traj=%s | "
        "temp=%.2f | B=%d | G=%d | accum=%d | clip=[%.2f,%.2f] | kl=%.4f | ent=%.4f | "
        "ucb=%.4f(win=%d,ann=%d) | pbrs=%.4f(ann=%d) | decoupled_adv=%s(w=%.2f,fl=%.3f) | step_proxy=%s) across steps %d..%d...",
        reference_mode, action_head is not None,
        (action_head.bias is not None) if action_head is not None else False,
        use_kv_cache, args.use_action_mask,
        not args.no_force_trajectory, rollout_temp, batch_size, num_gens, args.gradient_accum,
        float(args.clip_eps), float(clip_eps_high if clip_eps_high is not None else args.clip_eps),
        float(args.kl_coef), ent_coef, ucb_coef, ucb_window, ucb_anneal_steps,
        pbrs_coef, pbrs_anneal_steps, decoupled_adv, eff_adv_weight, eff_std_floor,
        f"{step_cost_proxy:.1f}" if step_cost_proxy is not None else "off(physical_J)",
        args.start_step, args.total_steps,
    )
    optimizer.zero_grad()
    active_groups_in_window = 0
    expected_groups_per_window = batch_size * args.gradient_accum

    try:
        for step in range(args.start_step, args.total_steps):
            batch_samples = [_next_train_sample() for _ in range(batch_size)]

            batch_rewards = []
            batch_scaled_loss = 0.0
            batch_mean_kl = 0.0
            batch_mean_ent = 0.0
            batch_correct = []
            batch_joules = []
            batch_ucb_bonuses = []
            batch_evidence_hits = []
            action_counts = {
                "generate": 0, "keyword": 0, "dense": 0, "decompose": 0, "reason": 0
            }
            total_actions = 0

            lockstep_states = []
            forced_actions = []
            lockstep_samples = []
            lockstep_gts = []
            for sample in batch_samples:
                question = sample["question"]
                ground_truth = sample.get("answers") or sample["answer"]
                dataset = sample.get("dataset", "hotpot")
                logger.info(f"\n--- Processing Q [{dataset}]: {question[:80]}... ---")
                lockstep_samples.append((question, ground_truth, dataset))
                for g in range(num_gens):
                    lockstep_states.append(create_initial_state(question, sample["answer"], dataset=dataset))
                    lockstep_gts.append(ground_truth)
                    forced_actions.append(
                        actions.ACTION_DEC_LLM
                        if g == 0 and not args.no_force_trajectory
                        else None
                    )

            cur_pbrs_coef = effective_pbrs_coef(step, pbrs_coef, pbrs_anneal_steps)
            lockstep_trajs, lockstep_final_states, lockstep_format_valid = rollout_batch_parallel(
                model,
                tokenizer,
                engine,
                lockstep_states,
                forced_actions,
                device,
                temperature=rollout_temp,
                max_workers=min(16, max(8, len(lockstep_states))),
                use_action_mask=args.use_action_mask,
                use_kv_cache=use_kv_cache,
                action_head=action_head,
                ground_truths=lockstep_gts if cur_pbrs_coef > 0.0 else None,
            )

            for sample_idx, (question, ground_truth, dataset) in enumerate(lockstep_samples):
                start = sample_idx * num_gens
                trajectories = lockstep_trajs[start : start + num_gens]
                sample_final_states = lockstep_final_states[start : start + num_gens]
                rewards = []
                correct_flags = []
                final_evidence_phis = []

                for g, (traj, final_state, format_valid) in enumerate(
                    zip(
                        trajectories,
                        sample_final_states,
                        lockstep_format_valid[start : start + num_gens],
                    ),
                    start=1,
                ):
                    r, is_correct = compute_reward(
                        final_state,
                        ground_truth,
                        question,
                        format_valid,
                        joule_lambda=args.joule_lambda,
                        step_cost_proxy=step_cost_proxy,
                        num_steps=len(traj),
                    )
                    ev_phi = compute_evidence_potential(final_state, ground_truth) if cur_pbrs_coef > 0.0 else 0.0
                    rewards.append(r)
                    correct_flags.append(is_correct)
                    final_evidence_phis.append(ev_phi)
                    batch_correct.append(float(is_correct))
                    batch_evidence_hits.append(ev_phi)
                    batch_joules.append(float(final_state.get("total_joules", 0.0)) if final_state else 0.0)

                    for t_step in traj:
                        total_actions += 1
                        aid = t_step["action_id"]
                        if aid in _GENERATE_IDS:
                            action_counts["generate"] += 1
                        elif aid in _KEYWORD_IDS:
                            action_counts["keyword"] += 1
                        elif aid in _DENSE_IDS:
                            action_counts["dense"] += 1
                        elif aid in _DECOMPOSE_IDS:
                            action_counts["decompose"] += 1
                        elif aid in _REASON_IDS:
                            action_counts["reason"] += 1

                    act_sequence = " -> ".join(str(t["action_id"]) for t in traj)
                    logger.info(f"  Gen {g}/{num_gens} | Path: [{act_sequence}] | Reward: {r:.3f}")

                ucb_bonuses = (
                    ucb_tracker.score_and_record_group(
                        trajectories, rewards, correct_flags, step, ucb_coef, ucb_anneal_steps
                    )
                    if ucb_tracker is not None
                    else [0.0] * len(trajectories)
                )
                batch_ucb_bonuses.extend(ucb_bonuses)

                batch_rewards.extend(rewards)
                loss_metrics: Dict[str, float] = {}
                sample_scaled_loss, sample_mean_kl, had_backward = grpo_loss(
                    model,
                    tokenizer,
                    trajectories,
                    rewards,
                    correct_flags,
                    args.joule_lambda,
                    device,
                    batch_scale=expected_groups_per_window,
                    kl_coef=args.kl_coef,
                    clip_eps=args.clip_eps,
                    clip_eps_high=clip_eps_high,
                    ent_coef=ent_coef,
                    no_force_trajectory=args.no_force_trajectory,
                    uniform_returns=args.uniform_returns,
                    no_kl_decoupling=args.no_kl_decoupling,
                    reference_mode=reference_mode,
                    action_head=action_head,
                    metrics_out=loss_metrics,
                    ucb_bonuses=ucb_bonuses,
                    pbrs_coef=cur_pbrs_coef,
                    final_evidence_phis=final_evidence_phis,
                    step_cost_proxy=step_cost_proxy,
                    decoupled_advantage=decoupled_adv,
                    eff_adv_weight=eff_adv_weight,
                    eff_std_floor=eff_std_floor,
                )
                if had_backward:
                    active_groups_in_window += 1
                batch_scaled_loss += sample_scaled_loss
                batch_mean_kl += sample_mean_kl
                batch_mean_ent += float(loss_metrics.get("entropy", 0.0))

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if (step + 1) % args.gradient_accum == 0:
                if active_groups_in_window > 0:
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

            avg_loss = batch_scaled_loss / batch_size
            avg_kl = batch_mean_kl / batch_size
            avg_ent = batch_mean_ent / batch_size
            safe_total_actions = max(1, total_actions)
            mean_reward = float(np.mean(batch_rewards))
            mean_acc = float(np.mean(batch_correct))
            mean_joules = float(np.mean(batch_joules))
            avg_steps = total_actions / max(1, len(batch_rewards))
            current_lr = float(optimizer.param_groups[0]["lr"])

            mean_ucb = float(np.mean(batch_ucb_bonuses)) if batch_ucb_bonuses else 0.0
            mean_ev_hit = float(np.mean(batch_evidence_hits)) if batch_evidence_hits else 0.0

            logger.info(
                "\nStep [%d/%d] | Mean Batch Reward: %.3f | Acc: %.2f | Mean J: %.1f | Loss: %.4f | KL: %.4f | Ent: %.3f",
                step + 1, args.total_steps, mean_reward, mean_acc, mean_joules, avg_loss, avg_kl, avg_ent,
            )

            step_metrics = {
                "train/reward_mean": mean_reward,
                "train/loss": avg_loss,
                "train/kl": avg_kl,
                "train/entropy": avg_ent,
                "train/ucb_bonus_mean": mean_ucb,
                "train/pbrs_coef_eff": cur_pbrs_coef,
                "train/pbrs_evidence_hit": mean_ev_hit,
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
                    latest_path,
                    {
                        "step": step + 1,
                        "train_reward": mean_reward,
                        "train_accuracy": mean_acc,
                        "train_mean_joules": mean_joules,
                        "joule_lambda": args.joule_lambda,
                    },
                    action_head=action_head,
                )
                logger.info("Saved latest checkpoint to %s (step %d)", latest_path, step + 1)
                if args.keep_all_checkpoints:
                    ckpt_path = os.path.join(args.output_dir, f"step_{step + 1}")
                    os.makedirs(ckpt_path, exist_ok=True)
                    model.save_pretrained(ckpt_path, selected_adapters=["active_rl"])
                    if action_head is not None:
                        torch.save(action_head.state_dict(), os.path.join(ckpt_path, ACTION_HEAD_FILENAME))
                    logger.info("Saved step checkpoint to %s", ckpt_path)

            if (step + 1) in snapshot_steps and not (
                args.keep_all_checkpoints and (step + 1) % args.save_every == 0
            ):
                ckpt_path = os.path.join(args.output_dir, f"step_{step + 1}")
                os.makedirs(ckpt_path, exist_ok=True)
                model.save_pretrained(ckpt_path, selected_adapters=["active_rl"])
                if action_head is not None:
                    torch.save(action_head.state_dict(), os.path.join(ckpt_path, ACTION_HEAD_FILENAME))
                logger.info("Saved scheduled grid checkpoint to %s", ckpt_path)

            if (step + 1) % args.eval_every == 0:
                logger.info(f"{'=' * 20} Evaluation Phase (Step {step + 1}) {'=' * 20}")
                model.eval()
                if action_head is not None:
                    action_head.eval()
                eval_rewards = []
                eval_accuracy = 0.0
                eval_joules = []
                eval_steps = []
                eval_multihop = 0
                eval_ds_correct: Dict[str, List[float]] = {}

                eval_chunk_size = 8
                for chunk_start in range(0, len(fixed_eval_samples), eval_chunk_size):
                    chunk = fixed_eval_samples[chunk_start : chunk_start + eval_chunk_size]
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
                        tokenizer,
                        engine,
                        chunk_states,
                        [None] * len(chunk_states),
                        device,
                        temperature=0.0,
                        max_workers=len(chunk_states),
                        use_action_mask=args.use_action_mask,
                        use_kv_cache=use_kv_cache,
                        action_head=action_head,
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
                            step_cost_proxy=step_cost_proxy,
                            num_steps=len(traj),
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
                        mean_eval_reward,
                        mean_eval_acc,
                        ds_acc_str,
                        mean_eval_joules,
                        mean_eval_steps,
                        100.0 * mean_eval_multihop,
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
                            action_head=action_head,
                        )
                        logger.info(
                            "  => New best checkpoint saved to %s (step=%d, reward=%.4f, acc=%.4f, joules=%.1f J)",
                            best_path,
                            step + 1,
                            mean_eval_reward,
                            mean_eval_acc,
                            mean_eval_joules,
                        )

                model.train()
                if action_head is not None:
                    action_head.train()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.info(f"{'=' * 60}")
    finally:
        if tb_writer is not None:
            tb_writer.close()
        engine.stop()
