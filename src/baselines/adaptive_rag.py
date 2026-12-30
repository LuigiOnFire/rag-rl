"""
Stack-matched Adaptive-RAG (Jeong et al., 2024) pre-execution complexity router helpers.

Maps raw questions (before any retrieval) to three static execution tiers on our
identical Qwen2.5 + Lucene/FAISS HNSW worker stack:
  0 -> direct_llm   (No Retrieval: [1])
  1 -> fixed_2_1    (Single-Hop:   [2 -> 1])
  2 -> ircot        (Multi-Hop:    [2 -> 4 -> 3 -> 1])
"""

import json
import os
from typing import Any, Dict, Mapping, Optional, Tuple

import torch

ADAPTIVE_HEAD_FILENAME = "adaptive_classifier_head.pt"
ADAPTIVE_META_FILENAME = "adaptive_classifier_meta.json"

ADAPTIVE_TIERS: Dict[int, str] = {
    0: "direct_llm",
    1: "fixed_2_1",
    2: "ircot",
}

ADAPTIVE_TIER_NAMES: Dict[int, str] = {
    0: "no_retrieval",
    1: "single_hop",
    2: "multi_hop",
}

DATASET_COMPLEXITY_PRIOR: Dict[str, int] = {
    "squad": 1,
    "nq": 1,
    "triviaqa": 1,
    "popqa": 1,
    "hotpot": 2,
    "musique": 2,
    "2wiki": 2,
    "twowiki": 2,
}


def format_adaptive_rag_prompt(question: str) -> str:
    """Query-only complexity classification prompt (zero retrieved evidence, zero dataset leak)."""
    q = str(question or "").strip()
    return (
        "Classify the retrieval complexity required to answer the question accurately.\n"
        "0 = No Retrieval (parametric knowledge is sufficient)\n"
        "1 = Single-Hop Retrieval (one lexical lookup is sufficient)\n"
        "2 = Multi-Hop Retrieval (iterative retrieval and reasoning is required)\n"
        f"Question: {q}\n"
        "Complexity:"
    )


def select_adaptive_tier_label(
    tier_correct: Mapping[int, bool],
    dataset: str = "hotpot",
    unsolved_policy: str = "prior",
) -> Optional[int]:
    """
    Jeong et al. (2024) silver complexity labeling rule:
      1. Choose the lowest complexity tier (0 < 1 < 2) that answers the training query correctly.
      2. If no tier succeeds:
         - 'prior': fall back to dataset inductive bias (squad/nq -> 1, hotpot -> 2).
         - 'drop':  return None to exclude unsolvable queries from classifier training.
    """
    for tier_id in (0, 1, 2):
        if bool(tier_correct.get(tier_id, False)):
            return tier_id
    if unsolved_policy == "drop":
        return None
    return int(DATASET_COMPLEXITY_PRIOR.get(str(dataset or "").lower(), 2))


def create_adaptive_classifier_head(hidden_size: int, device: torch.device) -> torch.nn.Linear:
    """Create a 3-class linear classification head over the final hidden state."""
    return torch.nn.Linear(hidden_size, len(ADAPTIVE_TIERS), bias=True, device=device, dtype=torch.float32)


def _get_transformer_backbone(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model if hasattr(base, "model") else base


def forward_adaptive_logits(
    model,
    classifier_head: torch.nn.Module,
    inputs: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Compute [B, 3] complexity logits from the last non-padding token's hidden state.
    Works for both left-padded and right-padded batches (with or without attention_mask).
    """
    transformer = _get_transformer_backbone(model)
    outputs = transformer(**inputs, use_cache=False)
    hidden = outputs.last_hidden_state  # [B, L, H]
    attn_mask = inputs.get("attention_mask")
    if attn_mask is not None and hidden.shape[0] > 1:
        # Select last non-pad token index for each sequence (handles right-padding safely)
        seq_len = attn_mask.shape[1]
        positions = torch.arange(seq_len, device=attn_mask.device).unsqueeze(0)
        last_idx = (attn_mask.long() * positions).max(dim=1).values
        batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
        last_hidden = hidden[batch_idx, last_idx, :].float()
    else:
        last_hidden = hidden[:, -1, :].float()
    return classifier_head(last_hidden)


def predict_adaptive_tier(
    model,
    classifier_head: torch.nn.Module,
    tokenizer,
    question: str,
    device: torch.device,
    tier_map: Optional[Mapping[int, str]] = None,
) -> Tuple[int, str]:
    """Greedy pre-execution complexity prediction for a single raw question."""
    prompt = format_adaptive_rag_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        logits = forward_adaptive_logits(model, classifier_head, inputs)[0]
        tier_id = int(torch.argmax(logits).item())
    mapping = tier_map or ADAPTIVE_TIERS
    return tier_id, str(mapping.get(tier_id, ADAPTIVE_TIERS[1]))


def save_adaptive_classifier(
    model,
    classifier_head: torch.nn.Module,
    tokenizer,
    output_dir: str,
    meta: Dict[str, Any],
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
    torch.save(classifier_head.state_dict(), os.path.join(output_dir, ADAPTIVE_HEAD_FILENAME))
    with open(os.path.join(output_dir, ADAPTIVE_META_FILENAME), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def load_adaptive_classifier_meta(ckpt_dir: str) -> Dict[str, Any]:
    meta_path = os.path.join(ckpt_dir, ADAPTIVE_META_FILENAME)
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
