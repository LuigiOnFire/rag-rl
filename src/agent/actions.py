from typing import Any, Dict

# Action IDs
ACTION_GEN_SLM = 0
ACTION_GEN_LLM = 1
ACTION_RET_KEY = 2
ACTION_RET_VEC = 3
ACTION_RSN_SLM = 4
ACTION_RSN_LLM = 5
ACTION_DEC_LLM = 6
ACTION_DEC_RSN = 7
ACTION_FAIL = 8
ACTION_ABORT = ACTION_FAIL

# All 9 action token slots (0-7 active routing/tool actions; 8 reserved FAIL)
ALL_ACTION_IDS = (
    ACTION_GEN_SLM,
    ACTION_GEN_LLM,
    ACTION_RET_KEY,
    ACTION_RET_VEC,
    ACTION_RSN_SLM,
    ACTION_RSN_LLM,
    ACTION_DEC_LLM,
    ACTION_DEC_RSN,
    ACTION_FAIL,
)

ACTIVE_ACTION_IDS = (
    ACTION_GEN_SLM,
    ACTION_GEN_LLM,
    ACTION_RET_KEY,
    ACTION_RET_VEC,
    ACTION_RSN_SLM,
    ACTION_RSN_LLM,
    ACTION_DEC_LLM,
    ACTION_DEC_RSN,
)


def get_action_name(action_id: int) -> str:
    mapping = {
        0: "GEN_SLM",
        1: "GEN_LLM",
        2: "RET_KEY",
        3: "RET_VEC",
        4: "RSN_SLM",
        5: "RSN_LLM",
        6: "DEC_LLM",
        7: "DEC_RSN",
        8: "FAIL",
    }
    return mapping.get(action_id, "UNKNOWN")


def get_valid_action_mask(state: Dict[str, Any], device: Any):
    """
    Minimal 3-invariant structural execution grammar over the 8 active tools (0-7):
      1. Plan completion: once all planned subqueries are ANSWERED, allow only
         final synthesis [0, 1] (GEN_SLM / GEN_LLM).
      2. No plan-overwrite: while subqueries exist (active plan), disallow [6, 7]
         (DEC_LLM / DEC_RSN) to prevent overwriting state['subqueries'].
      3. No deterministic no-ops: immediately after reasoning [4, 5], disallow [4, 5]
         (workers decode greedily at T=0, so repeated reasoning with unchanged
         context produces identical output).

    Action 8 (FAIL) is reserved/masked under the active 8-action execution protocol.
    Non-decomposed retrieval depth and SLM-vs-LLM selection are completely unconstrained.
    """
    import torch
    from src.env.state import get_active_subquery

    mask = torch.zeros(9, dtype=torch.bool, device=device)
    history = state.get("history", [])
    subqueries = state.get("subqueries", [])
    active_sq = get_active_subquery(state) if subqueries else None

    # Invariant 1: All subqueries answered -> synthesize final answer
    if len(subqueries) > 0 and active_sq is None:
        mask[[ACTION_GEN_SLM, ACTION_GEN_LLM]] = True
        return mask

    # Default: all 8 active actions valid (0-7); reserved FAIL (8) masked
    mask[[0, 1, 2, 3, 4, 5, 6, 7]] = True

    # Invariant 2: Active decomposition plan -> prevent overwriting subqueries
    if len(subqueries) > 0:
        mask[[ACTION_DEC_LLM, ACTION_DEC_RSN]] = False

    # Invariant 3: Prevent deterministic consecutive reasoning no-ops (4/5 -> 4/5)
    if history and history[-1].get("action_id") in (ACTION_RSN_SLM, ACTION_RSN_LLM):
        mask[[ACTION_RSN_SLM, ACTION_RSN_LLM]] = False

    return mask


def build_action_mask(
    state: Dict[str, Any],
    device: Any,
    use_action_mask: bool = False,
):
    """
    Returns either the 3-invariant structural execution mask (when `use_action_mask=True`)
    or an unmasked all-True boolean tensor over all 9 action slots.
    """
    import torch

    if use_action_mask:
        return get_valid_action_mask(state, device)
    return torch.ones(9, dtype=torch.bool, device=device)
