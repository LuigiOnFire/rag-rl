"""
Supervised 1.5B Retrieval-Sufficiency Evaluator (CRAG-Style Baseline, Yan et al., 2024).

Replaces zero-shot generative SLM grading (~52 J, poorly calibrated) with a fine-tuned
single-forward-pass `Qwen/Qwen2.5-1.5B-Instruct` LoRA + binary sufficiency head (~12-18 J),
directly analogous to Yan et al.'s fine-tuned T5-Large cross-encoder retrieval evaluator.

Given (Question, Step-1 BM25 Passages), outputs calibrated probability p = P(sufficient | Q, docs)
and maps p via two dev-calibrated thresholds (t_low, t_high) into CRAG's 3-way action gate:
  p >= t_high           -> CORRECT   (answer immediately with [1] GEN_LLM)
  t_low <= p < t_high   -> AMBIGUOUS (corrective dense retrieval [3] -> [1])
  p < t_low             -> INCORRECT (multi-hop reasoning + dense retrieval [4 -> 3 -> 1])
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

CRAG_HEAD_FILENAME = "crag_evaluator_head.pt"
CRAG_META_FILENAME = "crag_evaluator_meta.json"

DEFAULT_CRAG_T_LOW = 0.35
DEFAULT_CRAG_T_HIGH = 0.65


def format_crag_evaluator_prompt(
    question: str,
    documents: Sequence[Any],
    max_docs: int = 5,
    max_chars_per_doc: int = 500,
) -> str:
    """Compact single-pass prompt presenting the raw question and Step-1 retrieved passages."""
    q = str(question or "").strip()
    doc_blocks: List[str] = []
    for i, doc in enumerate(list(documents or [])[:max_docs], start=1):
        if isinstance(doc, dict):
            title = str(doc.get("title", "")).strip()
            content = str(doc.get("content", "")).strip()[:max_chars_per_doc]
            doc_blocks.append(f"[{i}] {title}: {content}" if title else f"[{i}] {content}")
        else:
            doc_blocks.append(f"[{i}] {str(doc)[:max_chars_per_doc]}")
    context_str = "\n".join(doc_blocks) if doc_blocks else "(No passages retrieved)"
    return (
        "Judge whether the retrieved passages contain sufficient factual evidence to directly answer the question.\n"
        f"Question: {q}\n"
        f"Passages:\n{context_str}\n"
        "Sufficient:"
    )


def create_crag_evaluator_head(hidden_size: int, device: torch.device) -> torch.nn.Linear:
    """Binary sufficiency classification head [insufficient=0, sufficient=1]."""
    return torch.nn.Linear(hidden_size, 2, bias=True, device=device, dtype=torch.float32)


def _get_transformer_backbone(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model if hasattr(base, "model") else base


def forward_crag_logits(
    model,
    evaluator_head: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute [B, 2] sufficiency logits from the last non-padding token's hidden state."""
    transformer = _get_transformer_backbone(model)
    outputs = transformer(**inputs, use_cache=False)
    hidden = outputs.last_hidden_state
    attn_mask = inputs.get("attention_mask")
    if attn_mask is not None and hidden.shape[0] > 1:
        seq_len = attn_mask.shape[1]
        positions = torch.arange(seq_len, device=attn_mask.device).unsqueeze(0)
        last_idx = (attn_mask.long() * positions).max(dim=1).values
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        last_hidden = hidden[batch_idx, last_idx, :].float()
    else:
        last_hidden = hidden[:, -1, :].float()
    return evaluator_head(last_hidden)


def score_to_crag_grade(
    p_sufficient: float,
    t_low: float = DEFAULT_CRAG_T_LOW,
    t_high: float = DEFAULT_CRAG_T_HIGH,
) -> str:
    """Map continuous sufficiency probability p in [0, 1] to CRAG's 3-way verdict."""
    p = float(p_sufficient)
    if p >= float(t_high):
        return "CORRECT"
    if p >= float(t_low):
        return "AMBIGUOUS"
    return "INCORRECT"


def predict_crag_sufficiency(
    model,
    evaluator_head: torch.nn.Module,
    tokenizer,
    question: str,
    documents: Sequence[Any],
    device: torch.device,
    t_low: float = DEFAULT_CRAG_T_LOW,
    t_high: float = DEFAULT_CRAG_T_HIGH,
) -> Tuple[str, float]:
    """Single-forward-pass calibrated retrieval sufficiency evaluation."""
    if not documents:
        return "INCORRECT", 0.0
    prompt = format_crag_evaluator_prompt(question, documents)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
    with torch.no_grad():
        logits = forward_crag_logits(model, evaluator_head, inputs)[0]
        probs = F.softmax(logits.float(), dim=-1)
        p_suff = float(probs[1].item())
    return score_to_crag_grade(p_suff, t_low=t_low, t_high=t_high), p_suff


def calibrate_crag_thresholds(
    probs: Sequence[float],
    correct_2_1: Sequence[bool],
    correct_2_3_1: Optional[Sequence[bool]] = None,
    correct_ircot: Optional[Sequence[bool]] = None,
    joule_lambda: float = 2.5e-4,
    cost_2_1: float = 285.0,
    cost_2_3_1: float = 475.0,
    cost_ircot: float = 670.0,
) -> Tuple[float, float, float]:
    """
    Grid-search (t_low, t_high) on an internal train-split dev fold to maximize expected
    SMDP reward E[R(joule_lambda)] across the 3 CRAG branches. If multi-hop counterfactual
    outcomes are unavailable, maximizes F1/accuracy proxy for identifying sufficient [2->1] docs.
    """
    n = len(probs)
    if n == 0:
        return DEFAULT_CRAG_T_LOW, DEFAULT_CRAG_T_HIGH, 0.0

    r_2_1 = math.exp(-joule_lambda * cost_2_1)
    r_2_3_1 = math.exp(-joule_lambda * cost_2_3_1)
    r_ircot = math.exp(-joule_lambda * cost_ircot)

    grid = [round(0.15 + 0.05 * k, 2) for k in range(15)]  # 0.15 .. 0.85
    best_score = -1e9
    best_pair = (DEFAULT_CRAG_T_LOW, DEFAULT_CRAG_T_HIGH)

    has_full = (
        correct_2_3_1 is not None
        and correct_ircot is not None
        and len(correct_2_3_1) == n
        and len(correct_ircot) == n
    )

    for tl in grid:
        for th in grid:
            if th < tl + 0.05:
                continue
            if has_full:
                tot = 0.0
                for p, ok1, ok2, ok3 in zip(probs, correct_2_1, correct_2_3_1, correct_ircot):
                    if p >= th:
                        tot += r_2_1 if ok1 else -0.10
                    elif p >= tl:
                        tot += r_2_3_1 if ok2 else -0.10
                    else:
                        tot += r_ircot if ok3 else -0.10
                score = tot / n
            else:
                # Fallback: choose threshold th maximizing precision-weighted F1 for CORRECT,
                # with tl = max(0.15, th - 0.25)
                tp = sum(1 for p, ok in zip(probs, correct_2_1) if p >= th and ok)
                fp = sum(1 for p, ok in zip(probs, correct_2_1) if p >= th and not ok)
                fn = sum(1 for p, ok in zip(probs, correct_2_1) if p < th and ok)
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, tp + fn)
                score = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                if abs((th - tl) - 0.25) > 0.06:
                    continue
            if score > best_score:
                best_score = score
                best_pair = (tl, th)

    return best_pair[0], best_pair[1], float(best_score)


def save_crag_evaluator(
    model,
    evaluator_head: torch.nn.Module,
    tokenizer,
    output_dir: str,
    meta: Dict[str, Any],
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
    torch.save(evaluator_head.state_dict(), os.path.join(output_dir, CRAG_HEAD_FILENAME))
    with open(os.path.join(output_dir, CRAG_META_FILENAME), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_crag_evaluator_meta(ckpt_dir: str) -> Dict[str, Any]:
    meta_path = os.path.join(ckpt_dir, CRAG_META_FILENAME)
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
