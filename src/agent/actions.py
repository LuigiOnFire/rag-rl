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


def get_valid_action_mask(
    state: Dict[str, Any],
    device: Any,
    max_steps: int = 15,
):
    """
    Minimal horizon-feasibility + non-overwrite execution mask over the 8 active tools (0-7):
      1. Reserved FAIL (8): always terminates in failure with no answer.
      2. Horizon feasibility (guaranteed-timeout prevention):
         - When `steps_remaining <= unanswered_subqueries + 1`, only [0, 1] (GEN_SLM / GEN_LLM)
           can finish all remaining subqueries plus the main answer before `max_steps`.
         - When `steps_remaining <= 2`, disallow [6, 7] (decomposing cannot finish in time).
      3. Single decomposition plan: once `subqueries` exist, disallow [6, 7] so the policy
         cannot overwrite `state['subqueries']` mid-plan.

    Reasoning escalation (e.g., 4 -> 5, or post-subquery reasoning), retrieval depth,
    and SLM-vs-LLM selection remain completely unconstrained.
    """
    import torch

    mask = torch.zeros(9, dtype=torch.bool, device=device)
    history = state.get("history", [])
    subqueries = state.get("subqueries", [])

    steps_remaining = max(0, int(max_steps) - len(history))
    unanswered_subqueries = sum(
        1 for sq in subqueries if sq.get("status") != "ANSWERED"
    )

    # Rule 2a: Must spend remaining steps on GEN (0/1) to finish all subqueries + main answer
    if steps_remaining <= unanswered_subqueries + 1:
        mask[[ACTION_GEN_SLM, ACTION_GEN_LLM]] = True
        return mask

    # Default: all 8 active actions valid (0-7); reserved FAIL (8) masked
    mask[[0, 1, 2, 3, 4, 5, 6, 7]] = True

    # Rule 2b & 3: Disallow decomposition if a plan already exists or <=2 steps remain
    if len(subqueries) > 0 or steps_remaining <= 2:
        mask[[ACTION_DEC_LLM, ACTION_DEC_RSN]] = False

    return mask


def build_action_mask(
    state: Dict[str, Any],
    device: Any,
    use_action_mask: bool = False,
    max_steps: int = 15,
):
    """
    Returns either the structural + horizon-feasibility mask (when `use_action_mask=True`)
    or an unmasked all-True boolean tensor over all 9 action slots.
    """
    import torch

    if use_action_mask:
        return get_valid_action_mask(state, device, max_steps=max_steps)
    return torch.ones(9, dtype=torch.bool, device=device)
