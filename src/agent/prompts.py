import re
from typing import Any, Dict, List

_ADDED_DOCS_RE = re.compile(r"Added\s+(\d+)\s+unique\s+docs", re.IGNORECASE)


def _infer_added_docs_count(item: Dict[str, Any]) -> int:
    """Return how many unique docs were appended to state['documents'] by this step."""
    if "added_docs_count" in item and item["added_docs_count"] is not None:
        return max(0, int(item["added_docs_count"]))
    obs = str(item.get("observation") or "")
    match = _ADDED_DOCS_RE.search(obs)
    if match:
        return max(0, int(match.group(1)))
    return 0


def format_initial_prompt(question: str, max_steps: int = 15) -> str:
    """
    Static prefix emitted ONCE at Step 0 so prefix KV-caching can reuse it across all
    subsequent steps of an episode without re-prefilling the action menu or goal.
    """
    return (
        f"Goal: {question}\n"
        f"Max Steps: {max_steps}\n\n"
        "AVAILABLE ACTIONS (output only the action ID 0-7):\n"
        "[0] GEN_SLM - Answer the active sub-task or main question with the small LLM (cheap; best when facts are explicit in context).\n"
        "[1] GEN_LLM - Answer the active sub-task or main question with the large LLM (strong synthesis and extraction).\n"
        "[2] RET_KEY - Keyword BM25 search via SLM query for the active sub-task or main question (cheap; best for exact entities, names, or dates).\n"
        "[3] RET_VEC - Dense vector search via LLM query for the active sub-task or main question (strong semantic/conceptual recall).\n"
        "[4] RSN_SLM - Brief reasoning pass with the small LLM to identify missing facts and plan next step.\n"
        "[5] RSN_LLM - Deep reasoning pass with the large LLM to form a multi-hop strategy.\n"
        "[6] DECOMPOSE_LLM - Break a multi-hop question into 1-3 ordered, bridge-aware sub-tasks.\n"
        "[7] DECOMPOSE_W_REASONING - Perform deep reasoning, then break into 1-3 ordered, bridge-aware sub-tasks.\n\n"
        "Trajectory:\n"
        f"[Step 1/{max_steps} | Docs: 0]"
    )


def format_state_for_prompt(state: Dict[str, Any], max_steps: int = 15) -> str:
    """
    Append-only state serialization for lossless multi-turn KV-cache reuse.

    Invariant:
      For any episode trajectory s_0 -> s_1 -> ... -> s_t,
      `format_state_for_prompt(s_k) + " Action: "` is a STRICT string prefix of
      `format_state_for_prompt(s_{k+1}) + " Action: "`.

    Every retrieved document is emitted in full exactly ONCE on the step it was
    retrieved (zero document truncation, zero redundant re-prefill with KV-caching).
    """
    question = state.get("question", "Unknown")
    history: List[Dict[str, Any]] = state.get("history", []) or []
    documents: List[Dict[str, Any]] = state.get("documents", []) or []
    subqueries: List[Dict[str, Any]] = state.get("subqueries", []) or []

    parts: List[str] = [format_initial_prompt(question, max_steps=max_steps)]
    doc_cursor = 0

    for idx, item in enumerate(history):
        action_id = item.get("action_id", "")
        obs = str(item.get("observation") or "").strip()

        step_lines = [f" Action: {action_id}"]
        if obs:
            step_lines.append(f"Observation: {obs}")

        added_count = _infer_added_docs_count(item)
        if added_count > 0 and doc_cursor < len(documents):
            new_slice = documents[doc_cursor : doc_cursor + added_count]
            if new_slice:
                step_lines.append(f"New Documents ({len(new_slice)}):")
                for doc in new_slice:
                    doc_cursor += 1
                    title = doc.get("title", "Unknown")
                    content = doc.get("content", "")
                    step_lines.append(f"[{doc_cursor}] {title}: {content}")

        next_step = idx + 2
        cue = str(item.get("step_subtask_cue") or "").strip()
        if cue:
            step_lines.append(f"[Step {next_step}/{max_steps} | Docs: {doc_cursor} | {cue}]")
        else:
            step_lines.append(f"[Step {next_step}/{max_steps} | Docs: {doc_cursor}]")
        parts.append("\n".join(step_lines))

    # Fallback: if a synthetic/legacy state had pre-populated docs not accounted for in history,
    # append them once at the current step so no context is ever silently dropped.
    if doc_cursor < len(documents):
        extra_lines = []
        remaining = documents[doc_cursor:]
        extra_lines.append(f"\nContext Documents ({len(remaining)}):")
        for doc in remaining:
            doc_cursor += 1
            title = doc.get("title", "Unknown")
            content = doc.get("content", "")
            extra_lines.append(f"[{doc_cursor}] {title}: {content}")
        parts.append("\n".join(extra_lines))

    # If inside a decomposition plan, remind the router of the currently active sub-task
    # (only appended on the current step header? Wait: keep strict prefix property by
    # relying on Observation from DEC_LLM / Sub-query answered, which already prints the
    # ordered sub-tasks and each completed sub-answer monotonically!)
    _ = subqueries

    return "".join(parts)
