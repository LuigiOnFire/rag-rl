"""
06_eval_checkpoints.py — Standardized Cross-Dataset Pareto, Stratification & Rescue Evaluation

Usage:
  python scripts/06_eval_checkpoints.py \
    --datasets hotpot squad \
    --num_samples 200 \
    --seed 42 \
    --output_json results/eval_v9_cross_dataset.json \
    --checkpoints \
      models/greenrag-grpo-v9-cond-5e5/step_350 \
      models/greenrag-grpo-v9-cond-5e5/step_800 \
      models/greenrag-grpo-v9-cond-5e5/step_500 \
      models/greenrag-grpo-v9-cond-5e6/step_350 \
      models/greenrag-grpo-v9-cond-5e6/step_650
"""

import os
import re
import sys
import json
import copy
import time
import string
import logging
import argparse
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional, Sequence, Union

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

sys.path.append(os.getcwd())

from src.data.loader import MixedStreamer
from src.env.state import GreenState, create_initial_state, get_active_subquery
from src.env.retriever import GlobalRetriever
from src.env.engine import GreenEngine, corpus_type_for_dataset
from src.env.cost_table import get_offline_step_joules, get_router_decision_joules
from src.agent import actions
from src.agent.actions import build_action_mask, get_valid_action_mask
from src.agent.prompts import format_state_for_prompt
from src.agent.workers import grade_retrieval_sufficiency
from src.baselines.adaptive_rag import (
    ADAPTIVE_HEAD_FILENAME,
    ADAPTIVE_TIERS,
    create_adaptive_classifier_head,
    load_adaptive_classifier_meta,
    predict_adaptive_tier,
)
from src.baselines.crag_evaluator import (
    CRAG_HEAD_FILENAME,
    DEFAULT_CRAG_T_HIGH,
    DEFAULT_CRAG_T_LOW,
    create_crag_evaluator_head,
    load_crag_evaluator_meta,
    predict_crag_sufficiency,
)
from src.oracle.judge import SoftJudge
from src.rl.grpo_core import (
    ACTION_HEAD_FILENAME,
    KVCachedRouterSession,
    forward_action_logits,
    get_action_token_tensor,
)

SFT_MODEL_PATH     = "models/green-rag-sft-v1"
# Director backbone is explicitly decoupled from Ollama's SLM_MODEL worker env var.
BASE_MODEL_ID      = os.getenv("DIRECTOR_MODEL", "Qwen/Qwen2.5-3B-Instruct")

MAX_STEPS_PER_TRAJ = 15

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

_judge = SoftJudge()
_ACTION_TOKEN_TENSOR = None

_GENERATE_IDS  = {actions.ACTION_GEN_SLM, actions.ACTION_GEN_LLM}
_DECOMPOSE_IDS = {actions.ACTION_DEC_LLM, actions.ACTION_DEC_RSN}
_REASON_IDS    = {actions.ACTION_RSN_SLM, actions.ACTION_RSN_LLM}
_KEYWORD_IDS   = {actions.ACTION_RET_KEY}
_DENSE_IDS     = {actions.ACTION_RET_VEC}

_ABSTENTION_PHRASES = (
    "no relevant",
    "not provided",
    "not mentioned",
    "cannot determine",
    "can't determine",
    "insufficient information",
    "does not contain",
    "do not have enough",
    "unknown",
    "sorry",
)


# ──────────────────────────────────────────────────────────────────────────────
# STANDARD QA METRICS (SQuAD / HotpotQA Normalization)
# ──────────────────────────────────────────────────────────────────────────────

def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def _as_ref_list(ground_truth: Union[str, Sequence[str]]) -> List[str]:
    if isinstance(ground_truth, (list, tuple, set)):
        refs = [str(g) for g in ground_truth if g is not None and str(g).strip()]
        return refs if refs else [""]
    return [str(ground_truth or "")]


def compute_em(prediction: str, ground_truth: Union[str, Sequence[str]]) -> float:
    norm_pred = normalize_answer(prediction)
    return max(float(norm_pred == normalize_answer(gt)) for gt in _as_ref_list(ground_truth))


def compute_f1(prediction: str, ground_truth: Union[str, Sequence[str]]) -> float:
    pred_tokens = normalize_answer(prediction).split()

    def _single_f1(gt: str) -> float:
        gold_tokens = normalize_answer(gt).split()
        if len(pred_tokens) == 0 or len(gold_tokens) == 0:
            return float(pred_tokens == gold_tokens)
        common = Counter(pred_tokens) & Counter(gold_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            return 0.0
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gold_tokens)
        return (2.0 * precision * recall) / (precision + recall)

    return max(_single_f1(gt) for gt in _as_ref_list(ground_truth))


def is_abstention(prediction: str) -> bool:
    norm = prediction.strip().lower()
    if not norm:
        return True
    return any(phrase in norm for phrase in _ABSTENTION_PHRASES)


# ──────────────────────────────────────────────────────────────────────────────
# ACTION MASKING & KV-CACHED ROLLOUTS (shared via src.agent.actions & src.rl.grpo_core)
# ──────────────────────────────────────────────────────────────────────────────

def greedy_action(
    model,
    tokenizer,
    prompt: str,
    valid_mask: torch.Tensor,
    device: torch.device,
    kv_session: Optional[KVCachedRouterSession] = None,
    action_head: Optional[torch.nn.Module] = None,
) -> int:
    with torch.no_grad():
        if kv_session is not None:
            action_logits = kv_session.forward_action_logits(prompt)
        elif action_head is not None:
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            action_logits = forward_action_logits(model, action_head, inputs)[0]
        else:
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, :]
            action_tokens = get_action_token_tensor(tokenizer, logits.device)
            action_logits = logits[action_tokens].float()
        action_logits = action_logits.masked_fill(~valid_mask, -1e9)
        action_idx = torch.argmax(action_logits).item()
    return int(action_idx)


def rollout_greedy(
    model,
    tokenizer,
    engine: GreenEngine,
    initial_state: GreenState,
    device: torch.device,
    use_action_mask: bool = False,
    use_kv_cache: bool = True,
    action_head: Optional[torch.nn.Module] = None,
) -> Tuple[List[int], GreenState, bool]:
    model.eval()
    if action_head is not None:
        action_head.eval()
    state = copy.deepcopy(initial_state)
    state["router_joules"] = 0.0
    action_ids = []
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
            new_docs = max(0, cur_doc_count - prev_doc_count)
            prev_doc_count = cur_doc_count

            if torch.cuda.is_available() and not engine.offline_energy:
                torch.cuda.synchronize()
            with engine.track_energy("ROUTER_DECISION") as router_metrics:
                action_id = greedy_action(
                    model,
                    tokenizer,
                    prompt,
                    valid_mask,
                    device,
                    kv_session=kv_session,
                    action_head=action_head,
                )
                if torch.cuda.is_available() and not engine.offline_energy:
                    torch.cuda.synchronize()

            if engine.offline_energy:
                router_step_j = get_router_decision_joules(
                    new_docs=new_docs,
                    total_docs=cur_doc_count,
                    step_i=step_i,
                    kv_cached=use_kv_cache,
                )
            else:
                router_step_j = float(router_metrics.get("cost", 0.0))

            state["router_joules"] = float(state.get("router_joules", 0.0)) + router_step_j
            state["total_joules"] = float(state.get("total_joules", 0.0)) + router_step_j
            action_ids.append(action_id)

            try:
                state = engine.step(state, action_id)
                format_valid = True
            except Exception as exc:
                logger.warning("Engine step error: %s", exc)
                break

            if state.get("status") in ("SOLVED", "FAILED"):
                break
    finally:
        kv_session.reset()

    return action_ids, state, format_valid


def rollout_fixed_policy(
    policy_type: str,
    engine: GreenEngine,
    initial_state: GreenState,
) -> Tuple[List[int], GreenState, bool]:
    """Executes deterministic static baselines without policy-model inference."""
    state = copy.deepcopy(initial_state)
    action_ids = []
    format_valid = False

    fixed_plans = {
        "direct_slm": [actions.ACTION_GEN_SLM],
        "direct_llm": [actions.ACTION_GEN_LLM],
        "fixed_2_0":  [actions.ACTION_RET_KEY, actions.ACTION_GEN_SLM],
        "fixed_2_1":  [actions.ACTION_RET_KEY, actions.ACTION_GEN_LLM],
        "fixed_3_1":  [actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM],
        "fixed_3_2_1": [actions.ACTION_RET_VEC, actions.ACTION_RET_KEY, actions.ACTION_GEN_LLM],
        "ircot":      [actions.ACTION_RET_KEY, actions.ACTION_RSN_SLM, actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM],
    }

    if policy_type in fixed_plans:
        for aid in fixed_plans[policy_type]:
            action_ids.append(aid)
            try:
                state = engine.step(state, aid)
                format_valid = True
            except Exception as exc:
                logger.warning("Engine step error (%s): %s", policy_type, exc)
                break
            if state.get("status") in ("SOLVED", "FAILED"):
                break
        return action_ids, state, format_valid

    if policy_type == "fixed_decompose":
        # Step 0: Decompose
        for _ in range(MAX_STEPS_PER_TRAJ):
            history = state.get("history", [])
            active_sq = get_active_subquery(state)
            last_act = history[-1].get("action_id") if history else None

            if not history:
                aid = actions.ACTION_DEC_LLM
            elif active_sq is not None:
                # Validated by 72359/72452 (C0_base_vec): [6 -> 3 -> 1 -> ...] matches [6 -> 3 -> 5 -> 1 -> ...]
                # accuracy while cutting energy 2.5x (~1,325 J vs ~3,363 J) by dropping redundant RSN_LLM.
                if last_act in (6, 7, 0, 1):
                    aid = actions.ACTION_RET_VEC
                else:
                    aid = actions.ACTION_GEN_LLM
            else:
                aid = actions.ACTION_GEN_LLM

            action_ids.append(aid)
            try:
                state = engine.step(state, aid)
                format_valid = True
            except Exception as exc:
                logger.warning("Engine step error (%s): %s", policy_type, exc)
                break
            if state.get("status") in ("SOLVED", "FAILED"):
                break
        return action_ids, state, format_valid

    raise ValueError(f"Unknown fixed policy_type: {policy_type}")


def rollout_adaptive_rag(
    model,
    classifier_head: torch.nn.Module,
    tokenizer,
    engine: GreenEngine,
    initial_state: GreenState,
    device: torch.device,
    tier_map: Optional[Dict[int, str]] = None,
) -> Tuple[List[int], GreenState, bool]:
    """
    Stack-matched Adaptive-RAG (Jeong et al., 2024):
      1. Run query-only pre-execution complexity classifier under live CodeCarbon.
      2. Dispatch to the predicted static tier (0=direct_llm, 1=fixed_2_1, 2=ircot).
      3. Charge classifier energy to both router_joules and total_joules.
    """
    model.eval()
    classifier_head.eval()
    question = initial_state["question"]

    if torch.cuda.is_available() and not engine.offline_energy:
        torch.cuda.synchronize()
    with engine.track_energy("ROUTER_DECISION") as router_metrics:
        tier_id, tier_policy = predict_adaptive_tier(
            model=model,
            classifier_head=classifier_head,
            tokenizer=tokenizer,
            question=question,
            device=device,
            tier_map=tier_map or ADAPTIVE_TIERS,
        )
        if torch.cuda.is_available() and not engine.offline_energy:
            torch.cuda.synchronize()

    if engine.offline_energy:
        router_j = get_router_decision_joules(new_docs=0, total_docs=0, step_i=0, kv_cached=True)
    else:
        router_j = float(router_metrics.get("cost", 0.0))

    action_ids, final_state, format_valid = rollout_fixed_policy(
        tier_policy, engine, initial_state
    )
    final_state["router_joules"] = float(final_state.get("router_joules", 0.0)) + router_j
    final_state["total_joules"] = float(final_state.get("total_joules", 0.0)) + router_j
    final_state["adaptive_tier"] = int(tier_id)
    return action_ids, final_state, format_valid


def rollout_crag_cascade(
    engine: GreenEngine,
    initial_state: GreenState,
    abstention_fallback: bool = True,
) -> Tuple[List[int], GreenState, bool]:
    """
    Stack-matched CRAG-style Confidence/Sufficiency-Gated Cascade (Yan et al., 2024):
      1. Execute sparse lexical retrieval [2] RET_KEY.
      2. Grade retrieved passages with lightweight SLM evaluator (charged under live CodeCarbon):
         - CORRECT:   answer directly with [1] GEN_LLM (escalate to [4 -> 3 -> 1] only if abstains).
         - AMBIGUOUS: corrective dense retrieval [3] -> [1] GEN_LLM.
         - INCORRECT: full multi-hop reasoning + dense retrieval [4 -> 3 -> 1] (IRCoT).
    Reuses Step-1 retrieved documents in-place without wasted re-retrieval.
    """
    state = copy.deepcopy(initial_state)
    state["router_joules"] = 0.0
    action_ids: List[int] = []
    format_valid = False

    def _exec(aid: int) -> bool:
        nonlocal state, format_valid
        action_ids.append(aid)
        try:
            state = engine.step(state, aid)
            format_valid = True
            return True
        except Exception as exc:
            logger.warning("CRAG cascade engine step %d failed: %s", aid, exc)
            return False

    # Step 1: Initial sparse lexical lookup
    if not _exec(actions.ACTION_RET_KEY):
        return action_ids, state, format_valid

    # Step 2: Lightweight SLM retrieval sufficiency grading (instrumented end-to-end)
    if torch.cuda.is_available() and not engine.offline_energy:
        torch.cuda.synchronize()
    with engine.track_energy("CRAG_EVALUATOR") as eval_metrics:
        grade, _raw = grade_retrieval_sufficiency(
            state["question"], state.get("documents", [])
        )
        if torch.cuda.is_available() and not engine.offline_energy:
            torch.cuda.synchronize()

    if engine.offline_energy:
        eval_j = float(
            get_offline_step_joules(
                state.get("dataset", "hotpot"),
                actions.ACTION_GEN_SLM,
                num_docs=len(state.get("documents", [])),
            )
        )
    else:
        eval_j = float(eval_metrics.get("cost", 0.0))

    state["router_joules"] = float(state.get("router_joules", 0.0)) + eval_j
    state["total_joules"] = float(state.get("total_joules", 0.0)) + eval_j
    state["crag_grade"] = grade

    # Step 3: Corrective branching in-place
    if grade == "CORRECT":
        if not _exec(actions.ACTION_GEN_LLM):
            return action_ids, state, format_valid
        if abstention_fallback and is_abstention(str(state.get("answer") or "")):
            state["status"] = "ACTIVE"
            state["answer"] = None
            for aid in (actions.ACTION_RSN_SLM, actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM):
                if not _exec(aid):
                    break
                if state.get("status") in ("SOLVED", "FAILED"):
                    break
    elif grade == "AMBIGUOUS":
        for aid in (actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM):
            if not _exec(aid):
                break
            if state.get("status") in ("SOLVED", "FAILED"):
                break
    else:  # INCORRECT
        for aid in (actions.ACTION_RSN_SLM, actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM):
            if not _exec(aid):
                break
            if state.get("status") in ("SOLVED", "FAILED"):
                break

    return action_ids, state, format_valid


def rollout_supervised_crag_cascade(
    model,
    evaluator_head: torch.nn.Module,
    tokenizer,
    engine: GreenEngine,
    initial_state: GreenState,
    device: torch.device,
    t_low: float = DEFAULT_CRAG_T_LOW,
    t_high: float = DEFAULT_CRAG_T_HIGH,
    abstention_fallback: bool = True,
    crag_escalation_mode: str = "ircot",
) -> Tuple[List[int], GreenState, bool]:
    """
    Supervised 1.5B Retrieval-Sufficiency Cascade (CRAG-style, Yan et al. 2024):
      1. Execute sparse lexical retrieval [2] RET_KEY.
      2. Run single-forward-pass calibrated 1.5B sufficiency classifier (~12-18 J) under live CodeCarbon:
         - p >= t_high        (CORRECT):   [1] GEN_LLM (escalate on abstention).
         - t_low <= p < t_high (AMBIGUOUS): [3 -> 1] corrective dense retrieval + LLM synthesis.
         - p < t_low          (INCORRECT):
             * crag_escalation_mode == "ircot":      [4 -> 3 -> 1] iterative multi-hop reasoning + dense retrieval.
             * crag_escalation_mode == "hybrid_231": [3 -> 1] RL-discovered skip-reasoning hybrid ([2 -> 3 -> 1]).
    """
    model.eval()
    evaluator_head.eval()
    state = copy.deepcopy(initial_state)
    state["router_joules"] = 0.0
    action_ids: List[int] = []
    format_valid = False

    def _exec(aid: int) -> bool:
        nonlocal state, format_valid
        action_ids.append(aid)
        try:
            state = engine.step(state, aid)
            format_valid = True
            return True
        except Exception as exc:
            logger.warning("Supervised CRAG engine step %d failed: %s", aid, exc)
            return False

    if not _exec(actions.ACTION_RET_KEY):
        return action_ids, state, format_valid

    docs = state.get("documents", [])
    if torch.cuda.is_available() and not engine.offline_energy:
        torch.cuda.synchronize()
    with engine.track_energy("CRAG_EVALUATOR") as eval_metrics:
        grade, p_suff = predict_crag_sufficiency(
            model=model,
            evaluator_head=evaluator_head,
            tokenizer=tokenizer,
            question=state["question"],
            documents=docs,
            device=device,
            t_low=t_low,
            t_high=t_high,
        )
        if torch.cuda.is_available() and not engine.offline_energy:
            torch.cuda.synchronize()

    if engine.offline_energy:
        eval_j = float(
            get_router_decision_joules(
                new_docs=len(docs),
                total_docs=len(docs),
                step_i=0,
                kv_cached=False,
            )
        )
    else:
        eval_j = float(eval_metrics.get("cost", 0.0))

    state["router_joules"] = float(state.get("router_joules", 0.0)) + eval_j
    state["total_joules"] = float(state.get("total_joules", 0.0)) + eval_j
    state["crag_grade"] = grade
    state["crag_prob"] = float(p_suff)

    escalation_seq = (
        (actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM)
        if crag_escalation_mode == "hybrid_231"
        else (actions.ACTION_RSN_SLM, actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM)
    )

    if grade == "CORRECT":
        if not _exec(actions.ACTION_GEN_LLM):
            return action_ids, state, format_valid
        if abstention_fallback and is_abstention(str(state.get("answer") or "")):
            state["status"] = "ACTIVE"
            state["answer"] = None
            for aid in escalation_seq:
                if not _exec(aid):
                    break
                if state.get("status") in ("SOLVED", "FAILED"):
                    break
    elif grade == "AMBIGUOUS":
        for aid in (actions.ACTION_RET_VEC, actions.ACTION_GEN_LLM):
            if not _exec(aid):
                break
            if state.get("status") in ("SOLVED", "FAILED"):
                break
    else:
        for aid in escalation_seq:
            if not _exec(aid):
                break
            if state.get("status") in ("SOLVED", "FAILED"):
                break

    return action_ids, state, format_valid


# ──────────────────────────────────────────────────────────────────────────────
# AGGREGATION, STRATIFICATION & RESCUE METRICS
# ──────────────────────────────────────────────────────────────────────────────

def summarize_records(
    dataset: str,
    label: str,
    records: List[Dict[str, Any]],
    elapsed_sec: float,
    ref_2_1_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    n = max(1, len(records))
    acc = float(np.mean([r["is_correct"] for r in records]))
    em = float(np.mean([r["em"] for r in records]))
    f1 = float(np.mean([r["f1"] for r in records]))
    mean_joules = float(np.mean([r["joules"] for r in records]))
    median_joules = float(np.median([r["joules"] for r in records]))
    mean_router_joules = float(np.mean([r.get("router_joules", 0.0) for r in records]))
    mean_latency = float(np.mean([r["latency_sec"] for r in records]))
    effective_power_w = mean_joules / max(mean_latency, 1e-6)
    avg_steps = float(np.mean([r["num_steps"] for r in records]))
    timeout_pct = float(np.mean([r["is_timeout"] for r in records])) * 100.0
    multi_step_pct = float(np.mean([r["is_multi_hop"] for r in records])) * 100.0

    # Action shares
    action_counts = {
        "gen_slm": 0, "gen_llm": 0, "generate": 0,
        "keyword": 0, "dense": 0, "decompose": 0, "reason": 0, "fail": 0,
    }
    total_actions = 0
    path_counter = Counter()
    for r in records:
        path_counter[r["path_str"]] += 1
        for aid in r["action_ids"]:
            total_actions += 1
            if aid == actions.ACTION_GEN_SLM:
                action_counts["gen_slm"] += 1
                action_counts["generate"] += 1
            elif aid == actions.ACTION_GEN_LLM:
                action_counts["gen_llm"] += 1
                action_counts["generate"] += 1
            elif aid in _KEYWORD_IDS:
                action_counts["keyword"] += 1
            elif aid in _DENSE_IDS:
                action_counts["dense"] += 1
            elif aid in _DECOMPOSE_IDS:
                action_counts["decompose"] += 1
            elif aid in _REASON_IDS:
                action_counts["reason"] += 1
            elif aid == actions.ACTION_FAIL:
                action_counts["fail"] += 1

    safe_total = max(1, total_actions)
    top_paths = ", ".join(f"`[{p}]` ({c})" for p, c in path_counter.most_common(4))

    # Stratified Accuracy & Energy (Single-Hop vs Multi-Hop vs Decomposed)
    sh_recs = [r for r in records if not r["is_multi_hop"]]
    mh_recs = [r for r in records if r["is_multi_hop"]]
    dec_recs = [r for r in records if r["has_decompose"]]

    sh_acc = float(np.mean([r["is_correct"] for r in sh_recs])) if sh_recs else None
    sh_joules = float(np.mean([r["joules"] for r in sh_recs])) if sh_recs else None
    mh_acc = float(np.mean([r["is_correct"] for r in mh_recs])) if mh_recs else None
    mh_joules = float(np.mean([r["joules"] for r in mh_recs])) if mh_recs else None
    dec_acc = float(np.mean([r["is_correct"] for r in dec_recs])) if dec_recs else None
    dec_joules = float(np.mean([r["joules"] for r in dec_recs])) if dec_recs else None

    # Cross-Policy Rescue & Escalation Precision vs Fixed [2 -> 1]
    rescue_rate_pct = None
    mh_escalation_precision_pct = None
    mh_rescue_success_pct = None
    net_gain_vs_2_1 = None

    if ref_2_1_records is not None and len(ref_2_1_records) == len(records):
        rescued = 0
        broken = 0
        mh_targeted_failures = 0
        mh_rescued_failures = 0

        for r, ref in zip(records, ref_2_1_records):
            ref_ok = bool(ref["is_correct"])
            cur_ok = bool(r["is_correct"])
            if not ref_ok and cur_ok:
                rescued += 1
            elif ref_ok and not cur_ok:
                broken += 1

            if r["is_multi_hop"] and not ref_ok:
                mh_targeted_failures += 1
                if cur_ok:
                    mh_rescued_failures += 1

        rescue_rate_pct = (rescued / n) * 100.0
        net_gain_vs_2_1 = rescued - broken
        if len(mh_recs) > 0:
            mh_escalation_precision_pct = (mh_targeted_failures / len(mh_recs)) * 100.0
        if mh_targeted_failures > 0:
            mh_rescue_success_pct = (mh_rescued_failures / mh_targeted_failures) * 100.0

    return {
        "dataset": dataset,
        "label": label,
        "num_samples": len(records),
        "accuracy": acc,
        "em": em,
        "f1": f1,
        "mean_joules": mean_joules,
        "median_joules": median_joules,
        "mean_router_joules": mean_router_joules,
        "mean_latency_sec": mean_latency,
        "effective_power_watts": effective_power_w,
        "avg_steps": avg_steps,
        "timeout_pct": timeout_pct,
        "multi_step_pct": multi_step_pct,
        "gen_slm_pct": (action_counts["gen_slm"] / safe_total) * 100.0,
        "gen_llm_pct": (action_counts["gen_llm"] / safe_total) * 100.0,
        "keyword_pct": (action_counts["keyword"] / safe_total) * 100.0,
        "dense_pct": (action_counts["dense"] / safe_total) * 100.0,
        "reason_pct": (action_counts["reason"] / safe_total) * 100.0,
        "decompose_pct": (action_counts["decompose"] / safe_total) * 100.0,
        "fail_pct": (action_counts["fail"] / safe_total) * 100.0,
        # Stratification
        "single_hop_count": len(sh_recs),
        "single_hop_acc": sh_acc,
        "single_hop_mean_joules": sh_joules,
        "multi_hop_count": len(mh_recs),
        "multi_hop_acc": mh_acc,
        "multi_hop_mean_joules": mh_joules,
        "decompose_count": len(dec_recs),
        "decompose_acc": dec_acc,
        "decompose_mean_joules": dec_joules,
        # Rescue & Escalation vs Fixed [2 -> 1]
        "rescue_rate_pct": rescue_rate_pct,
        "mh_escalation_precision_pct": mh_escalation_precision_pct,
        "mh_rescue_success_pct": mh_rescue_success_pct,
        "net_gain_vs_2_1": net_gain_vs_2_1,
        "top_paths": top_paths,
        "elapsed_sec": elapsed_sec,
    }


def evaluate_policy(
    dataset: str,
    label: str,
    engine: GreenEngine,
    eval_samples: List[Dict[str, Any]],
    device: torch.device,
    model=None,
    adapter_name: Optional[str] = None,
    tokenizer=None,
    fixed_policy_type: Optional[str] = None,
    ref_2_1_records: Optional[List[Dict[str, Any]]] = None,
    use_action_mask: bool = False,
    use_kv_cache: bool = True,
    action_head: Optional[torch.nn.Module] = None,
    adaptive_head: Optional[torch.nn.Module] = None,
    adaptive_tier_map: Optional[Dict[int, str]] = None,
    crag_head: Optional[torch.nn.Module] = None,
    crag_t_low: float = DEFAULT_CRAG_T_LOW,
    crag_t_high: float = DEFAULT_CRAG_T_HIGH,
    crag_escalation_mode: str = "ircot",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if model is not None and adapter_name is not None:
        model.set_adapter(adapter_name)
        model.eval()
    if action_head is not None:
        action_head.eval()
    if adaptive_head is not None:
        adaptive_head.eval()
    if crag_head is not None:
        crag_head.eval()

    per_query_records: List[Dict[str, Any]] = []
    t0 = time.time()

    for idx, sample in enumerate(eval_samples):
        question = sample["question"]
        ground_truth = sample["answer"]
        gold_refs = sample.get("answers") or [ground_truth]
        init_state = create_initial_state(
            question,
            ground_truth,
            dataset=sample.get("dataset", dataset),
        )

        t_q0 = time.perf_counter()
        if fixed_policy_type == "crag_cascade":
            action_ids, final_state, format_valid = rollout_crag_cascade(
                engine, init_state, abstention_fallback=True
            )
        elif fixed_policy_type is not None:
            action_ids, final_state, format_valid = rollout_fixed_policy(
                fixed_policy_type, engine, init_state
            )
        elif adaptive_head is not None:
            action_ids, final_state, format_valid = rollout_adaptive_rag(
                model=model,
                classifier_head=adaptive_head,
                tokenizer=tokenizer,
                engine=engine,
                initial_state=init_state,
                device=device,
                tier_map=adaptive_tier_map,
            )
        elif crag_head is not None:
            action_ids, final_state, format_valid = rollout_supervised_crag_cascade(
                model=model,
                evaluator_head=crag_head,
                tokenizer=tokenizer,
                engine=engine,
                initial_state=init_state,
                device=device,
                t_low=crag_t_low,
                t_high=crag_t_high,
                abstention_fallback=True,
                crag_escalation_mode=crag_escalation_mode,
            )
        else:
            action_ids, final_state, format_valid = rollout_greedy(
                model,
                tokenizer,
                engine,
                init_state,
                device,
                use_action_mask=use_action_mask,
                use_kv_cache=use_kv_cache,
                action_head=action_head,
            )
        q_latency = time.perf_counter() - t_q0

        final_answer = (final_state.get("answer") or "").strip() if final_state else ""
        status = final_state.get("status") if final_state else "FAILED"
        is_timeout = (not final_answer) or (status not in ("SOLVED", "FAILED"))

        if is_timeout or not format_valid:
            is_correct = False
            em_score = 0.0
            f1_score = 0.0
        else:
            is_correct, _ = _judge.judge(final_answer, gold_refs, question)
            em_score = compute_em(final_answer, gold_refs)
            f1_score = compute_f1(final_answer, gold_refs)

        joules = float(final_state.get("total_joules", 0.0)) if final_state else 0.0
        router_joules = float(final_state.get("router_joules", 0.0)) if final_state else 0.0
        path_str = " -> ".join(str(a) for a in action_ids)
        is_multi_hop = len(action_ids) > 2
        has_decompose = any(a in _DECOMPOSE_IDS for a in action_ids)

        per_query_records.append({
            "q_idx": idx,
            "dataset": dataset,
            "label": label,
            "router_joules": router_joules,
            "question": question,
            "ground_truth": ground_truth,
            "prediction": final_answer,
            "action_ids": action_ids,
            "path_str": path_str,
            "num_steps": len(action_ids),
            "is_multi_hop": is_multi_hop,
            "has_decompose": has_decompose,
            "is_timeout": bool(is_timeout),
            "is_correct": bool(is_correct),
            "em": em_score,
            "f1": f1_score,
            "joules": joules,
            "latency_sec": q_latency,
            "power_watts": joules / max(q_latency, 1e-6),
            "prev_searches": final_state.get("prev_searches", []) if final_state else [],
            "doc_titles": [
                d.get("title", "") for d in final_state.get("documents", [])
            ] if final_state else [],
            "step_args": [
                {"action_id": h.get("action_id"), "arg": h.get("argument", "")}
                for h in final_state.get("history", [])
            ] if final_state else [],
        })

        if (idx + 1) % 25 == 0 or (idx + 1) == len(eval_samples):
            running_acc = np.mean([r["is_correct"] for r in per_query_records])
            running_em = np.mean([r["em"] for r in per_query_records])
            running_j = np.mean([r["joules"] for r in per_query_records])
            logger.info(
                "[%s | %s] %d/%d | Acc: %.4f | EM: %.4f | Mean J: %.1fJ",
                dataset, label, idx + 1, len(eval_samples), running_acc, running_em, running_j
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = time.time() - t0
    summary = summarize_records(
        dataset=dataset,
        label=label,
        records=per_query_records,
        elapsed_sec=elapsed,
        ref_2_1_records=ref_2_1_records,
    )
    logger.info(
        "DONE [%s | %s] => Acc: %.1f%% | EM: %.1f%% | F1: %.1f%% | Joules: %.1fJ | Power: %.1fW | Multi-Hop: %.1f%%",
        dataset, label,
        summary["accuracy"] * 100, summary["em"] * 100, summary["f1"] * 100,
        summary["mean_joules"], summary["effective_power_watts"], summary["multi_step_pct"]
    )
    return summary, per_query_records


def build_abstention_cascade_baseline(
    dataset: str,
    rec_2_1: List[Dict[str, Any]],
    rec_escalation: List[Dict[str, Any]],
    escalation_name: str = "Dec",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Zero-overhead synthesis of a Heuristic Abstention Cascade:
    Runs Fixed [2 -> 1]; if it abstains/returns unknown, escalates to `rec_escalation`
    (e.g., Fixed Decompose or Fixed IRCoT).
    """
    cascade_label = f"Heuristic Cascade ([2->1] -> {escalation_name})"
    cascade_records: List[Dict[str, Any]] = []
    for r1, r2 in zip(rec_2_1, rec_escalation):
        if is_abstention(r1["prediction"]):
            comb_actions = r1["action_ids"] + r2["action_ids"]
            comb_joules = r1["joules"] + r2["joules"]
            comb_latency = r1["latency_sec"] + r2["latency_sec"]
            cascade_records.append({
                "q_idx": r1["q_idx"],
                "dataset": dataset,
                "label": cascade_label,
                "question": r1["question"],
                "ground_truth": r1["ground_truth"],
                "prediction": r2["prediction"],
                "action_ids": comb_actions,
                "path_str": f"{r1['path_str']} || {r2['path_str']}",
                "num_steps": len(comb_actions),
                "is_multi_hop": True,
                "has_decompose": bool(r2.get("has_decompose", False)),
                "is_timeout": r2["is_timeout"],
                "is_correct": r2["is_correct"],
                "em": r2["em"],
                "f1": r2["f1"],
                "joules": comb_joules,
                "latency_sec": comb_latency,
                "power_watts": comb_joules / max(comb_latency, 1e-6),
            })
        else:
            copy_r1 = copy.deepcopy(r1)
            copy_r1["label"] = cascade_label
            cascade_records.append(copy_r1)

    summary = summarize_records(
        dataset=dataset,
        label=cascade_label,
        records=cascade_records,
        elapsed_sec=0.0,
        ref_2_1_records=rec_2_1,
    )
    return summary, cascade_records


def build_offline_oracle_baseline(
    dataset: str,
    candidate_route_records: List[List[Dict[str, Any]]],
    ref_2_1_records: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Post-hoc Offline Optimal (Waterfall Oracle): selects the lowest-energy correct
    static trajectory per query (or lowest-energy candidate if none solved it).
    Sets the theoretical Pareto frontier across the evaluated static route pool.
    """
    if not candidate_route_records:
        raise ValueError("candidate_route_records must be non-empty.")

    n = len(candidate_route_records[0])
    oracle_records: List[Dict[str, Any]] = []
    for i in range(n):
        candidates_i = [route[i] for route in candidate_route_records if i < len(route)]
        solved_i = [r for r in candidates_i if r.get("is_correct")]
        chosen = (
            min(solved_i, key=lambda r: float(r.get("joules", 0.0)))
            if solved_i
            else min(candidates_i, key=lambda r: float(r.get("joules", 0.0)))
        )
        rec = copy.deepcopy(chosen)
        rec["oracle_selected_policy"] = chosen.get("label", "")
        rec["label"] = "Offline Optimal (Waterfall Oracle)"
        oracle_records.append(rec)

    summary = summarize_records(
        dataset=dataset,
        label="Offline Optimal (Waterfall Oracle)",
        records=oracle_records,
        elapsed_sec=0.0,
        ref_2_1_records=ref_2_1_records,
    )
    return summary, oracle_records


def run_cold_start_warmup(retriever: GlobalRetriever, dataset: str, sample: Dict[str, Any]) -> None:
    """
    Execute an untimed throwaway warm-up pass (Lucene + FAISS HNSW + SLM + LLM)
    before live CodeCarbon telemetry capture so cold-start loads do not skew Query 0.
    """
    logger.info("[%s] Running untimed cold-start warm-up query before CodeCarbon profiling...", dataset)
    warmup_engine = GreenEngine(retriever=retriever, offline_energy=True)
    state = create_initial_state(sample["question"], sample.get("answer", ""), dataset=dataset)
    for aid in (
        actions.ACTION_RET_KEY,
        actions.ACTION_RET_VEC,
        actions.ACTION_GEN_SLM,
        actions.ACTION_GEN_LLM,
    ):
        try:
            state = warmup_engine.step(state, aid)
        except Exception as exc:
            logger.warning("Warm-up step %s failed: %s", actions.get_action_name(aid), exc)
        if state.get("status") in ("SOLVED", "FAILED"):
            state = create_initial_state(sample["question"], sample.get("answer", ""), dataset=dataset)


def save_incremental_json(
    summary_results: List[Dict[str, Any]],
    per_query_all: Dict[str, List[Dict[str, Any]]],
    output_json: str,
) -> None:
    if os.path.dirname(output_json):
        os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(summary_results, f, indent=2)

    base, ext = os.path.splitext(output_json)
    pq_path = f"{base}_per_query{ext or '.json'}"
    with open(pq_path, "w", encoding="utf-8") as f:
        json.dump(per_query_all, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Thrifty RAG (GreenRAG) Baselines & Checkpoints")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--offset", type=int, default=0, help="Skip first N shuffled samples (for disjoint held-out test splits)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_sft", action="store_true", help="Skip evaluating SFT step_0 baseline")
    parser.add_argument("--skip_baselines", action="store_true", help="Skip static and heuristic baselines")
    parser.add_argument(
        "--baselines",
        choices=["all", "core"],
        default="all",
        help="Static baseline suite: 'all' (Direct SLM/LLM, [2->0], [2->1], [3->1], IRCoT, Decompose, Cascade, Oracle) or 'core' ([2->1], [3->1], Decompose, Cascade)",
    )
    parser.add_argument("--checkpoints", nargs="*", default=[], help="Optional list of GRPO checkpoint paths")
    parser.add_argument("--output_json", type=str, default="results/eval_thrifty_rag.json")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["hotpot", "squad", "nq", "triviaqa", "popqa", "twowiki", "musique"],
        default=None,
        help="One or more datasets to evaluate on (e.g., --datasets hotpot nq triviaqa popqa twowiki musique)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["hotpot", "squad", "nq", "triviaqa", "popqa", "twowiki", "musique"],
        default="hotpot",
        help="Single dataset alias (kept for backwards compatibility)",
    )
    parser.add_argument(
        "--offline-energy",
        "--offline_energy",
        action="store_true",
        help="Use per-action offline Joule costs instead of live hardware measurements",
    )
    parser.add_argument(
        "--no-warmup",
        "--no_warmup",
        dest="no_warmup",
        action="store_true",
        help="Disable the untimed cold-start warm-up query prior to live CodeCarbon capture",
    )
    parser.add_argument(
        "--use-action-mask",
        "--use_action_mask",
        dest="use_action_mask",
        action="store_true",
        default=False,
        help="Enable subquery state-machine action masking during policy rollouts (default: disabled)",
    )
    parser.add_argument(
        "--no-action-mask",
        "--no_action_mask",
        dest="use_action_mask",
        action="store_false",
        help="Disable structural execution action masking (default)",
    )
    parser.add_argument(
        "--no-kv-cache",
        "--no_kv_cache",
        dest="no_kv_cache",
        action="store_true",
        help="Disable prefix KV-cache reuse during greedy router rollouts",
    )
    parser.add_argument(
        "--base-model",
        "--base_model",
        dest="base_model",
        type=str,
        default=None,
        help="Optional override for initial Director base model ID (auto-detected per checkpoint from adapter_config.json)",
    )
    parser.add_argument(
        "--adaptive-rag-ckpt",
        "--adaptive_rag_ckpt",
        dest="adaptive_rag_ckpt",
        type=str,
        default=None,
        help="Optional trained Adaptive-RAG complexity classifier directory (from scripts/05c_train_adaptive_rag.py)",
    )
    parser.add_argument(
        "--eval-fixed-321",
        "--eval_fixed_321",
        dest="eval_fixed_321",
        action="store_true",
        help="Evaluate zero-router-cost static Fixed [3 -> 2 -> 1] (Dense -> Sparse -> LLM, discovered by GRPO-Zero)",
    )
    parser.add_argument(
        "--eval-crag",
        "--eval_crag",
        dest="eval_crag",
        action="store_true",
        help="Evaluate live zero-shot SLM retrieval-sufficiency cascade (CRAG-style: [2] -> SLM grader -> [1] / [3->1] / [4->3->1])",
    )
    parser.add_argument(
        "--crag-evaluator-ckpt",
        "--crag_evaluator_ckpt",
        dest="crag_evaluator_ckpt",
        type=str,
        default=None,
        help="Optional trained supervised 1.5B CRAG-style retrieval-sufficiency evaluator directory (from scripts/05d_train_crag_evaluator.py)",
    )
    parser.add_argument("--crag-t-low", "--crag_t_low", dest="crag_t_low", type=float, default=None, help="Optional override for supervised CRAG lower threshold")
    parser.add_argument("--crag-t-high", "--crag_t_high", dest="crag_t_high", type=float, default=None, help="Optional override for supervised CRAG upper threshold")
    parser.add_argument(
        "--crag-escalation-mode",
        "--crag_escalation_mode",
        dest="crag_escalation_mode",
        choices=["ircot", "hybrid_231"],
        default="ircot",
        help="Escalation branch for supervised CRAG INCORRECT verdicts: 'ircot' ([2->4->3->1]) or 'hybrid_231' (RL-discovered [2->3->1]).",
    )
    args = parser.parse_args()

    def _detect_checkpoint_base_model(path: str, fallback: str) -> str:
        cfg_path = os.path.join(path, "adapter_config.json")
        if os.path.isfile(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    bm = json.load(f).get("base_model_name_or_path")
                if bm:
                    return str(bm)
            except Exception as exc:
                logger.warning("Could not read base_model_name_or_path from %s: %s", cfg_path, exc)
        return fallback

    target_datasets = args.datasets if args.datasets else [args.dataset]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Lazy-load Director backbone ONLY if SFT, Adaptive-RAG, Supervised CRAG, or GRPO checkpoints will actually be evaluated
    has_sft = os.path.isdir(SFT_MODEL_PATH)
    need_router_model = (
        (not args.skip_sft and has_sft)
        or bool(args.checkpoints)
        or bool(args.adaptive_rag_ckpt)
        or bool(args.crag_evaluator_ckpt)
    )
    tokenizer = None
    base_model = None
    model = None
    current_base_model_id: Optional[str] = None

    def _ensure_base_model(target_base_id: str, tokenizer_hint: Optional[str] = None) -> None:
        nonlocal tokenizer, base_model, model, current_base_model_id
        if current_base_model_id == target_base_id and base_model is not None:
            return
        if model is not None:
            del model
            model = None
        if base_model is not None:
            del base_model
            base_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        tok_src = tokenizer_hint if (tokenizer_hint and os.path.isdir(tokenizer_hint)) else target_base_id
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        logger.info("Loading Director Base Model in BF16: %s...", target_base_id)
        base_model = AutoModelForCausalLM.from_pretrained(
            target_base_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        current_base_model_id = target_base_id

    if need_router_model and (not args.skip_sft and has_sft):
        init_base_id = args.base_model or _detect_checkpoint_base_model(SFT_MODEL_PATH, BASE_MODEL_ID)
        _ensure_base_model(init_base_id, tokenizer_hint=SFT_MODEL_PATH)
        model = PeftModel.from_pretrained(
            base_model, SFT_MODEL_PATH, adapter_name="sft_base", is_trainable=False
        )
    elif not need_router_model:
        logger.info("Baseline-only evaluation mode: skipping Director GPU model load.")

    all_summaries: List[Dict[str, Any]] = []
    all_per_query: Dict[str, List[Dict[str, Any]]] = {}

    for ds in target_datasets:
        logger.info("\n" + "#" * 90)
        logger.info(
            "### STARTING EVALUATION ON DATASET: %s (N=%d, offset=%d, seed=%d)",
            ds.upper(), args.num_samples, args.offset, args.seed,
        )
        logger.info("#" * 90)

        # Clear cached retriever instances when switching corpora to save RAM/VRAM
        GlobalRetriever._instances.clear()
        corpus_type = corpus_type_for_dataset(ds)
        dataset_config = (
            {"setting": "fullwiki", "split": "validation"}
            if ds == "hotpot"
            else {"split": "validation"}
        )

        eval_streamer = MixedStreamer(
            dataset_names=[ds],
            weights=[1.0],
            shuffle=True,
            seed=args.seed,
            configs={ds: dataset_config},
        )
        eval_iter = eval_streamer.stream()
        # Advance past offset for non-overlapping held-out test splits
        for _ in range(max(0, args.offset)):
            try:
                next(eval_iter)
            except StopIteration:
                break
        eval_samples = []
        for _ in range(args.num_samples):
            try:
                eval_samples.append(next(eval_iter))
            except StopIteration:
                break
        logger.info("Loaded %d validation samples for %s (offset=%d).", len(eval_samples), ds, args.offset)

        retriever = GlobalRetriever.get_instance(corpus_type=corpus_type, index_type="hnsw")
        if not args.offline_energy and not args.no_warmup and eval_samples:
            run_cold_start_warmup(retriever, ds, eval_samples[0])
        engine = GreenEngine(retriever=retriever, offline_energy=args.offline_energy)

        try:
            ref_2_1_records: Optional[List[Dict[str, Any]]] = None

            # 1. Deterministic Baselines (Run Fixed [2->1] first so it serves as the Rescue Reference)
            if not args.skip_baselines:
                static_route_records: List[List[Dict[str, Any]]] = []

                logger.info("=== [%s] Evaluating Fixed [2 -> 1] (Lexical -> LLM) ===", ds)
                res_2_1, rec_2_1 = evaluate_policy(
                    dataset=ds,
                    label="Fixed [2 -> 1] (Key->LLM)",
                    engine=engine,
                    eval_samples=eval_samples,
                    device=device,
                    fixed_policy_type="fixed_2_1",
                )
                ref_2_1_records = rec_2_1
                static_route_records.append(rec_2_1)
                all_summaries.append(res_2_1)
                all_per_query[f"{ds}::Fixed [2 -> 1] (Key->LLM)"] = rec_2_1
                save_incremental_json(all_summaries, all_per_query, args.output_json)

                if args.baselines == "all":
                    extra_static = [
                        ("direct_slm", "Direct SLM [0]"),
                        ("direct_llm", "Direct LLM [1]"),
                        ("fixed_2_0",  "Fixed [2 -> 0] (Key->SLM)"),
                    ]
                    for ptype, plabel in extra_static:
                        logger.info("=== [%s] Evaluating %s ===", ds, plabel)
                        res_p, rec_p = evaluate_policy(
                            dataset=ds,
                            label=plabel,
                            engine=engine,
                            eval_samples=eval_samples,
                            device=device,
                            fixed_policy_type=ptype,
                            ref_2_1_records=ref_2_1_records,
                        )
                        static_route_records.append(rec_p)
                        all_summaries.append(res_p)
                        all_per_query[f"{ds}::{plabel}"] = rec_p
                        save_incremental_json(all_summaries, all_per_query, args.output_json)

                logger.info("=== [%s] Evaluating Fixed [3 -> 1] (Dense -> LLM) ===", ds)
                res_3_1, rec_3_1 = evaluate_policy(
                    dataset=ds,
                    label="Fixed [3 -> 1] (Vec->LLM)",
                    engine=engine,
                    eval_samples=eval_samples,
                    device=device,
                    fixed_policy_type="fixed_3_1",
                    ref_2_1_records=ref_2_1_records,
                )
                static_route_records.append(rec_3_1)
                all_summaries.append(res_3_1)
                all_per_query[f"{ds}::Fixed [3 -> 1] (Vec->LLM)"] = rec_3_1
                save_incremental_json(all_summaries, all_per_query, args.output_json)

                if args.baselines == "all":
                    logger.info("=== [%s] Evaluating Iterative Multi-Hop [2->4->3->1] (IRCoT-style) ===", ds)
                    res_ircot, rec_ircot = evaluate_policy(
                        dataset=ds,
                        label="Iterative Multi-Hop [2->4->3->1]",
                        engine=engine,
                        eval_samples=eval_samples,
                        device=device,
                        fixed_policy_type="ircot",
                        ref_2_1_records=ref_2_1_records,
                    )
                    static_route_records.append(rec_ircot)
                    all_summaries.append(res_ircot)
                    all_per_query[f"{ds}::Iterative Multi-Hop [2->4->3->1]"] = rec_ircot
                    save_incremental_json(all_summaries, all_per_query, args.output_json)

                logger.info("=== [%s] Evaluating Fixed Decompose [6 -> (3->5->1)* -> 1] ===", ds)
                res_dec, rec_dec = evaluate_policy(
                    dataset=ds,
                    label="Fixed Decompose (Full Multi-Hop)",
                    engine=engine,
                    eval_samples=eval_samples,
                    device=device,
                    fixed_policy_type="fixed_decompose",
                    ref_2_1_records=ref_2_1_records,
                )
                static_route_records.append(rec_dec)
                all_summaries.append(res_dec)
                all_per_query[f"{ds}::Fixed Decompose (Full Multi-Hop)"] = rec_dec

                # Zero-cost Heuristic Abstention Cascade baselines
                res_casc, rec_casc = build_abstention_cascade_baseline(
                    ds, rec_2_1, rec_dec, escalation_name="Dec"
                )
                all_summaries.append(res_casc)
                all_per_query[f"{ds}::{res_casc['label']}"] = rec_casc

                if args.baselines == "all":
                    res_casc_ircot, rec_casc_ircot = build_abstention_cascade_baseline(
                        ds, rec_2_1, rec_ircot, escalation_name="IRCoT"
                    )
                    all_summaries.append(res_casc_ircot)
                    all_per_query[f"{ds}::{res_casc_ircot['label']}"] = rec_casc_ircot

                # Post-hoc Offline Optimal (Waterfall Oracle) across all static routes
                res_orc, rec_orc = build_offline_oracle_baseline(
                    ds, static_route_records, ref_2_1_records=ref_2_1_records
                )
                all_summaries.append(res_orc)
                all_per_query[f"{ds}::Offline Optimal (Waterfall Oracle)"] = rec_orc
                save_incremental_json(all_summaries, all_per_query, args.output_json)

            # 1a. Optional zero-router-cost Fixed [3 -> 2 -> 1] diagnostic (discovered by GRPO-Zero)
            if args.eval_fixed_321:
                f321_label = "Fixed [3 -> 2 -> 1] (GRPO-Zero Discovered)"
                logger.info("=== [%s] Evaluating %s ===", ds, f321_label)
                res_321, rec_321 = evaluate_policy(
                    dataset=ds,
                    label=f321_label,
                    engine=engine,
                    eval_samples=eval_samples,
                    device=device,
                    fixed_policy_type="fixed_3_2_1",
                    ref_2_1_records=ref_2_1_records,
                )
                all_summaries.append(res_321)
                all_per_query[f"{ds}::{f321_label}"] = rec_321
                save_incremental_json(all_summaries, all_per_query, args.output_json)

            # 1b. Live Zero-Shot SLM Sufficiency-Gated Cascade Baseline (CRAG-style)
            if args.eval_crag:
                crag_label = "Zero-Shot SLM Cascade (CRAG-Style)"
                logger.info("=== [%s] Evaluating %s ===", ds, crag_label)
                res_crag, rec_crag = evaluate_policy(
                    dataset=ds,
                    label=crag_label,
                    engine=engine,
                    eval_samples=eval_samples,
                    device=device,
                    fixed_policy_type="crag_cascade",
                    ref_2_1_records=ref_2_1_records,
                )
                all_summaries.append(res_crag)
                all_per_query[f"{ds}::{crag_label}"] = rec_crag
                save_incremental_json(all_summaries, all_per_query, args.output_json)

            # 1b-ii. Live Supervised 1.5B Retrieval-Sufficiency Cascade Baseline (CRAG-style)
            if args.crag_evaluator_ckpt:
                crag_ckpt = args.crag_evaluator_ckpt
                crag_head_path = os.path.join(crag_ckpt, CRAG_HEAD_FILENAME)
                if not os.path.isdir(crag_ckpt) or not os.path.isfile(crag_head_path):
                    logger.warning("Supervised CRAG evaluator checkpoint or head not found, skipping: %s", crag_ckpt)
                else:
                    crag_meta = load_crag_evaluator_meta(crag_ckpt)
                    crag_base_id = (
                        args.base_model
                        or crag_meta.get("base_model_name_or_path")
                        or _detect_checkpoint_base_model(crag_ckpt, BASE_MODEL_ID)
                    )
                    _ensure_base_model(
                        crag_base_id,
                        tokenizer_hint=crag_ckpt if os.path.isfile(os.path.join(crag_ckpt, "tokenizer_config.json")) else None,
                    )
                    crag_adapter = f"crag_eval_{ds}"
                    if model is None:
                        model = PeftModel.from_pretrained(
                            base_model, crag_ckpt, adapter_name=crag_adapter, is_trainable=False
                        )
                    else:
                        model.load_adapter(crag_ckpt, adapter_name=crag_adapter, is_trainable=False)

                    crag_head = create_crag_evaluator_head(base_model.config.hidden_size, device)
                    crag_head.load_state_dict(
                        torch.load(crag_head_path, map_location=device, weights_only=True)
                    )
                    crag_head.eval()
                    t_low = args.crag_t_low if args.crag_t_low is not None else float(crag_meta.get("t_low", DEFAULT_CRAG_T_LOW))
                    t_high = args.crag_t_high if args.crag_t_high is not None else float(crag_meta.get("t_high", DEFAULT_CRAG_T_HIGH))

                    mode_tag = "CRAG->[2->3->1]" if args.crag_escalation_mode == "hybrid_231" else "CRAG-Style"
                    sup_crag_label = f"Supervised 1.5B Cascade ({mode_tag}, {t_low:.2f}/{t_high:.2f})"
                    logger.info("=== [%s] Evaluating %s ===", ds, sup_crag_label)
                    res_scrag, rec_scrag = evaluate_policy(
                        dataset=ds,
                        label=sup_crag_label,
                        engine=engine,
                        eval_samples=eval_samples,
                        device=device,
                        model=model,
                        adapter_name=crag_adapter,
                        tokenizer=tokenizer,
                        ref_2_1_records=ref_2_1_records,
                        crag_head=crag_head,
                        crag_t_low=t_low,
                        crag_t_high=t_high,
                        crag_escalation_mode=args.crag_escalation_mode,
                    )
                    all_summaries.append(res_scrag)
                    all_per_query[f"{ds}::{sup_crag_label}"] = rec_scrag
                    save_incremental_json(all_summaries, all_per_query, args.output_json)
                    if len(model.peft_config) > 1:
                        model.delete_adapter(crag_adapter)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # 1c. Live Stack-Matched Pre-Execution Complexity Router Baseline (Adaptive-RAG-style)
            if args.adaptive_rag_ckpt:
                adapt_ckpt = args.adaptive_rag_ckpt
                adapt_head_path = os.path.join(adapt_ckpt, ADAPTIVE_HEAD_FILENAME)
                if not os.path.isdir(adapt_ckpt) or not os.path.isfile(adapt_head_path):
                    logger.warning("Adaptive-RAG checkpoint or head not found, skipping: %s", adapt_ckpt)
                else:
                    adapt_meta = load_adaptive_classifier_meta(adapt_ckpt)
                    adapt_base_id = (
                        args.base_model
                        or adapt_meta.get("base_model_name_or_path")
                        or _detect_checkpoint_base_model(adapt_ckpt, BASE_MODEL_ID)
                    )
                    _ensure_base_model(
                        adapt_base_id,
                        tokenizer_hint=adapt_ckpt if os.path.isfile(os.path.join(adapt_ckpt, "tokenizer_config.json")) else None,
                    )
                    adapt_adapter = f"adaptive_rag_{ds}"
                    if model is None:
                        model = PeftModel.from_pretrained(
                            base_model, adapt_ckpt, adapter_name=adapt_adapter, is_trainable=False
                        )
                    else:
                        model.load_adapter(adapt_ckpt, adapter_name=adapt_adapter, is_trainable=False)

                    adapt_head = create_adaptive_classifier_head(base_model.config.hidden_size, device)
                    adapt_head.load_state_dict(
                        torch.load(adapt_head_path, map_location=device, weights_only=True)
                    )
                    adapt_head.eval()
                    raw_tmap = adapt_meta.get("tier_map") or {}
                    tier_map = {int(k): str(v) for k, v in raw_tmap.items()} if raw_tmap else dict(ADAPTIVE_TIERS)

                    adapt_label = f"Pre-Exec Router ({os.path.basename(adapt_ckpt.rstrip('/'))})"
                    logger.info("=== [%s] Evaluating %s ===", ds, adapt_label)
                    res_adapt, rec_adapt = evaluate_policy(
                        dataset=ds,
                        label=adapt_label,
                        engine=engine,
                        eval_samples=eval_samples,
                        device=device,
                        model=model,
                        adapter_name=adapt_adapter,
                        tokenizer=tokenizer,
                        ref_2_1_records=ref_2_1_records,
                        adaptive_head=adapt_head,
                        adaptive_tier_map=tier_map,
                    )
                    all_summaries.append(res_adapt)
                    all_per_query[f"{ds}::{adapt_label}"] = rec_adapt
                    save_incremental_json(all_summaries, all_per_query, args.output_json)
                    if len(model.peft_config) > 1:
                        model.delete_adapter(adapt_adapter)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            # 2. Evaluate SFT Baseline (Step 0)
            if not args.skip_sft and model is not None:
                logger.info("=== [%s] Evaluating SFT Baseline (%s) ===", ds, SFT_MODEL_PATH)
                res_sft, rec_sft = evaluate_policy(
                    dataset=ds,
                    label="SFT (step_0)",
                    engine=engine,
                    eval_samples=eval_samples,
                    device=device,
                    model=model,
                    adapter_name="sft_base",
                    tokenizer=tokenizer,
                    ref_2_1_records=ref_2_1_records,
                    use_action_mask=args.use_action_mask,
                    use_kv_cache=not args.no_kv_cache,
                )
                all_summaries.append(res_sft)
                all_per_query[f"{ds}::SFT (step_0)"] = rec_sft
                save_incremental_json(all_summaries, all_per_query, args.output_json)

            # 3. Evaluate GRPO Checkpoints
            for i, ckpt_path in enumerate(args.checkpoints):
                load_path = ckpt_path
                if os.path.isdir(os.path.join(ckpt_path, "active_rl")):
                    load_path = os.path.join(ckpt_path, "active_rl")

                if not os.path.exists(load_path):
                    logger.warning("Checkpoint path not found, skipping: %s", load_path)
                    continue

                adapter_name = f"ckpt_{ds}_{i}"
                label = "/".join(ckpt_path.strip("/").split("/")[-2:])
                logger.info("=== [%s] Evaluating Checkpoint: %s ===", ds, label)

                ckpt_base_id = args.base_model or _detect_checkpoint_base_model(load_path, BASE_MODEL_ID)
                _ensure_base_model(ckpt_base_id, tokenizer_hint=ckpt_path if os.path.isfile(os.path.join(ckpt_path, "tokenizer_config.json")) else None)

                if model is None:
                    model = PeftModel.from_pretrained(
                        base_model, load_path, adapter_name=adapter_name, is_trainable=False
                    )
                else:
                    model.load_adapter(load_path, adapter_name=adapter_name, is_trainable=False)

                ckpt_action_head = None
                for head_candidate in (
                    os.path.join(ckpt_path, ACTION_HEAD_FILENAME),
                    os.path.join(load_path, ACTION_HEAD_FILENAME),
                ):
                    if os.path.isfile(head_candidate):
                        head_sd = torch.load(head_candidate, map_location=device, weights_only=True)
                        ckpt_action_head = torch.nn.Linear(
                            base_model.config.hidden_size,
                            9,
                            bias=("bias" in head_sd),
                            device=device,
                            dtype=torch.float32,
                        )
                        ckpt_action_head.load_state_dict(head_sd)
                        ckpt_action_head.eval()
                        logger.info(
                            "Loaded 9-action linear head (bias=%s) from %s",
                            "bias" in head_sd,
                            head_candidate,
                        )
                        break

                res, rec = evaluate_policy(
                    dataset=ds,
                    label=label,
                    engine=engine,
                    eval_samples=eval_samples,
                    device=device,
                    model=model,
                    adapter_name=adapter_name,
                    tokenizer=tokenizer,
                    ref_2_1_records=ref_2_1_records,
                    use_action_mask=args.use_action_mask,
                    use_kv_cache=not args.no_kv_cache,
                    action_head=ckpt_action_head,
                )
                all_summaries.append(res)
                all_per_query[f"{ds}::{label}"] = rec
                save_incremental_json(all_summaries, all_per_query, args.output_json)
                if len(model.peft_config) > 1:
                    model.delete_adapter(adapter_name)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            engine.stop()

    # ── PRINT STANDARDIZED MAIN BENCHMARK TABLE ──────────────────────────────
    print("\n" + "=" * 130)
    print(f"### Table 1: Standardized Performance & Hardware Telemetry (N = {args.num_samples}, seed = {args.seed})")
    print("| Dataset | Model / Policy | Judge Acc | EM | F1 | Mean J | Med J | Latency | Power | Multi-Hop % |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in all_summaries:
        print(
            f"| {r['dataset']} | **{r['label']}** | {r['accuracy']*100:.1f}% | {r['em']*100:.1f}% | "
            f"{r['f1']*100:.1f}% | {r['mean_joules']:.1f} J | {r['median_joules']:.1f} J | "
            f"{r['mean_latency_sec']:.2f} s | {r['effective_power_watts']:.1f} W | {r['multi_step_pct']:.1f}% |"
        )
    print("=" * 130 + "\n")

    # ── PRINT STRATIFICATION & RESCUE TABLE ──────────────────────────────────
    print("=" * 130)
    print(f"### Table 2: Query Stratification & Multi-Hop Rescue Diagnostics (vs. Fixed [2 -> 1])")
    print("| Dataset | Model / Policy | 1-Hop Acc (n) | Multi-Hop Acc (n) | Esc. Prec. | Rescue Rate | Net vs [2->1] | Top Action Paths |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    for r in all_summaries:
        sh_str = f"{r['single_hop_acc']*100:.1f}% ({r['single_hop_count']})" if r["single_hop_acc"] is not None else "—"
        mh_str = f"{r['multi_hop_acc']*100:.1f}% ({r['multi_hop_count']})" if r["multi_hop_acc"] is not None else "—"
        ep_str = f"{r['mh_escalation_precision_pct']:.1f}%" if r["mh_escalation_precision_pct"] is not None else "—"
        rr_str = f"{r['rescue_rate_pct']:.1f}%" if r["rescue_rate_pct"] is not None else "—"
        ng_str = f"{r['net_gain_vs_2_1']:+d}" if r["net_gain_vs_2_1"] is not None else "—"
        print(
            f"| {r['dataset']} | **{r['label']}** | {sh_str} | {mh_str} | "
            f"{ep_str} | {rr_str} | {ng_str} | {r['top_paths']} |"
        )
    print("=" * 130 + "\n")


if __name__ == "__main__":
    main()