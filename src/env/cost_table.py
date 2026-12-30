import json
import logging
import os
from typing import Dict, Optional, Tuple

from src.agent import actions

logger = logging.getLogger(__name__)

COST_TABLE_PATH = os.getenv("COST_TABLE_PATH", "data/meta/cost_table.json")


def resolve_cost_table_path(cost_table_path: Optional[str] = None) -> str:
    if cost_table_path:
        return cost_table_path
    return os.getenv("COST_TABLE_PATH", COST_TABLE_PATH)

# Legacy mean per-action energy (Joules) from Table III (Qwen2.5-3B/32B + CPU IndexFlatIP).
# Used ONLY as a fallback when data/meta/cost_table.json has not been calibrated yet.
LEGACY_OFFLINE_ACTION_JOULES: Dict[str, Dict[int, float]] = {
    "hotpot": {
        actions.ACTION_GEN_SLM: 347.9,
        actions.ACTION_GEN_LLM: 640.8,
        actions.ACTION_RET_KEY: 342.0,
        actions.ACTION_RET_VEC: 1321.3,
        actions.ACTION_RSN_SLM: 433.7,
        actions.ACTION_RSN_LLM: 1242.5,
        actions.ACTION_DEC_LLM: 1242.5,
        actions.ACTION_DEC_RSN: 2149.7,
        actions.ACTION_ABORT:   0.0,
    },
    "nq": {
        actions.ACTION_GEN_SLM: 261.7,
        actions.ACTION_GEN_LLM: 408.6,
        actions.ACTION_RET_KEY: 255.8,
        actions.ACTION_RET_VEC: 1810.4,
        actions.ACTION_RSN_SLM: 290.8,
        actions.ACTION_RSN_LLM: 697.3,
        actions.ACTION_DEC_LLM: 697.3,
        actions.ACTION_DEC_RSN: 1220.8,
        actions.ACTION_ABORT:   0.0,
    },
    "squad": {
        actions.ACTION_GEN_SLM: 295.1,
        actions.ACTION_GEN_LLM: 570.9,
        actions.ACTION_RET_KEY: 284.6,
        actions.ACTION_RET_VEC: 2379.0,
        actions.ACTION_RSN_SLM: 346.2,
        actions.ACTION_RSN_LLM: 1117.1,
        actions.ACTION_DEC_LLM: 1117.1,
        actions.ACTION_DEC_RSN: 2074.9,
        actions.ACTION_ABORT:   0.0,
    },
}

# Preserve backwards-compatible symbol name
OFFLINE_ACTION_JOULES = LEGACY_OFFLINE_ACTION_JOULES

DEFAULT_ACTION_JOULES: Dict[int, float] = {
    aid: sum(LEGACY_OFFLINE_ACTION_JOULES[ds][aid] for ds in LEGACY_OFFLINE_ACTION_JOULES) / 3.0
    for aid in LEGACY_OFFLINE_ACTION_JOULES["hotpot"]
}

_DATASET_ALIASES = {
    "hotpotqa": "hotpot",
    "natural_questions": "nq",
    "naturalquestion": "nq",
    "natural_question": "nq",
    "nq_open": "nq",
    "squad_v1": "squad",
    "squad_v2": "squad",
    "trivia_qa": "triviaqa",
    "pop_qa": "popqa",
    "2wiki": "twowiki",
    "2wikimultihopqa": "twowiki",
    "musique_ans": "musique",
}

_CACHE: Dict[str, object] = {
    "path": None,
    "mtime": None,
    "datasets": None,
    "default": None,
    "router_decision": None,
}
_WARNED_LEGACY_FALLBACK = False
DEFAULT_ROUTER_DECISION_JOULES = 0.0


def normalize_dataset_key(dataset: Optional[str]) -> str:
    ds_key = (dataset or "hotpot").lower().strip().replace("-", "_").replace(" ", "_")
    return _DATASET_ALIASES.get(ds_key, ds_key)


def _coerce_action_map(raw_map: dict) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for k, v in raw_map.items():
        try:
            aid = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, dict):
            if "mean_joules" in v:
                out[aid] = float(v["mean_joules"])
            elif "joules" in v:
                out[aid] = float(v["joules"])
        else:
            out[aid] = float(v)
    return out


def _parse_cost_table_payload(payload: dict) -> Tuple[Dict[str, Dict[int, float]], Dict[int, float]]:
    """
    Parse data/meta/cost_table.json in either format:
      1. Per-dataset calibrated schema:
         {"datasets": {"hotpot": {"0": ...}, "squad": {...}, "nq": {...}}, "default": {...}, "metadata": {...}}
         or {"hotpot": {"0": ...}, "squad": {...}, "nq": {...}}
      2. Legacy flat schema:
         {"0": 12.3, "1": 45.6, ...}
    """
    datasets_map: Dict[str, Dict[int, float]] = {}
    default_map: Dict[int, float] = {}

    if not isinstance(payload, dict) or not payload:
        return datasets_map, default_map

    if isinstance(payload.get("datasets"), dict):
        for ds_name, raw_tbl in payload["datasets"].items():
            if isinstance(raw_tbl, dict):
                coerced = _coerce_action_map(raw_tbl)
                if coerced:
                    datasets_map[normalize_dataset_key(ds_name)] = coerced
        if isinstance(payload.get("default"), dict):
            default_map = _coerce_action_map(payload["default"])
    else:
        # Check whether keys look like flat action IDs ("0", "1", ...) or dataset names
        flat_attempt = _coerce_action_map(payload)
        if flat_attempt:
            default_map = flat_attempt
        else:
            for ds_name, raw_tbl in payload.items():
                if ds_name == "metadata" or not isinstance(raw_tbl, dict):
                    continue
                coerced = _coerce_action_map(raw_tbl)
                if coerced:
                    if ds_name == "default":
                        default_map = coerced
                    else:
                        datasets_map[normalize_dataset_key(ds_name)] = coerced

    if not default_map and datasets_map:
        all_aids = {aid for tbl in datasets_map.values() for aid in tbl}
        for aid in all_aids:
            vals = [tbl[aid] for tbl in datasets_map.values() if aid in tbl]
            if vals:
                default_map[aid] = sum(vals) / len(vals)

    return datasets_map, default_map


def _parse_router_decision_joules(payload: dict) -> float:
    if not isinstance(payload, dict):
        return DEFAULT_ROUTER_DECISION_JOULES
    raw = payload.get("router_decision")
    if isinstance(raw, dict):
        if "mean_joules" in raw:
            return max(0.0, float(raw["mean_joules"]))
        if "joules" in raw:
            return max(0.0, float(raw["joules"]))
    elif raw is not None:
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            pass
    telem = payload.get("telemetry")
    if isinstance(telem, dict) and isinstance(telem.get("router_decision"), dict):
        rt = telem["router_decision"]
        if "mean_joules" in rt:
            return max(0.0, float(rt["mean_joules"]))
    return DEFAULT_ROUTER_DECISION_JOULES


def reload_cost_table(path: str = COST_TABLE_PATH) -> Tuple[Dict[str, Dict[int, float]], Dict[int, float]]:
    """Load (or reload if file mtime changed) calibrated costs from disk."""
    global _WARNED_LEGACY_FALLBACK

    abs_path = os.path.abspath(path)
    if not os.path.isfile(abs_path):
        _CACHE.update({
            "path": abs_path,
            "mtime": None,
            "datasets": {},
            "default": {},
            "router_decision": DEFAULT_ROUTER_DECISION_JOULES,
        })
        if not _WARNED_LEGACY_FALLBACK:
            logger.warning(
                "Calibrated cost table not found at %s; falling back to legacy Qwen/FlatIP Table III costs. "
                "Run `python scripts/01c_calibrate.py` before RL sweeps.",
                path,
            )
            _WARNED_LEGACY_FALLBACK = True
        return {}, {}

    mtime = os.path.getmtime(abs_path)
    if _CACHE["path"] == abs_path and _CACHE["mtime"] == mtime and _CACHE["datasets"] is not None:
        return _CACHE["datasets"], _CACHE["default"]  # type: ignore[return-value]

    try:
        with open(abs_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        datasets_map, default_map = _parse_cost_table_payload(payload)
        router_j = _parse_router_decision_joules(payload)
        _CACHE.update({
            "path": abs_path,
            "mtime": mtime,
            "datasets": datasets_map,
            "default": default_map,
            "router_decision": router_j,
        })
        return datasets_map, default_map
    except Exception as exc:
        logger.warning("Failed to parse %s (%s); falling back to legacy Table III costs.", path, exc)
        return {}, {}


# Context-length prefill scaling calibrated from live single-GPU CodeCarbon telemetry (Job 71324):
# - 01c_calibrate.py calibrates worker actions at ~5 documents in state['documents'].
# - Ollama workers re-prefill all accumulated documents on every call (+12.5% per 5 extra docs for 32B LLM,
#   +7.5% per 5 extra docs for 3B SLM).
# - Router/Director (Qwen2.5-3B) prefills base_j (~16.2 J) at Step 0; with KV-cache reuse, subsequent
#   turns pay incremental new-doc prefill + small attention growth over total cached docs.
BASELINE_CALIBRATED_DOCS = 5
WORKER_LLM_PER_DOC_SCALE = 0.025
WORKER_SLM_PER_DOC_SCALE = 0.015
ROUTER_PER_NEW_DOC_RATIO = 0.34
ROUTER_KV_STEP_BASE_RATIO = 0.35
ROUTER_KV_CACHE_ATTN_RATIO = 0.025

_CONTEXT_LLM_ACTIONS = {
    actions.ACTION_GEN_LLM,
    actions.ACTION_RET_VEC,
    actions.ACTION_RSN_LLM,
}
_CONTEXT_SLM_ACTIONS = {
    actions.ACTION_GEN_SLM,
    actions.ACTION_RET_KEY,
    actions.ACTION_RSN_SLM,
}


def get_router_decision_joules(
    cost_table_path: Optional[str] = None,
    new_docs: int = 0,
    total_docs: int = 0,
    step_i: int = 0,
    kv_cached: bool = True,
) -> float:
    """
    Return the calibrated per-decision energy cost (Joules) of a single Director/Router
    forward pass, scaled for accumulated document context:
      - Step 0 (0 docs): returns base calibrated `router_decision` (~16.2 J on L40S).
      - Step > 0 with KV-cache reuse (`kv_cached=True`): incremental new-doc prefill +
        small attention overhead over total cached docs.
      - Uncached (`kv_cached=False`): full re-prefill scaling with `total_docs`.
    """
    reload_cost_table(resolve_cost_table_path(cost_table_path))
    val = _CACHE.get("router_decision")
    base_j = float(val) if val is not None else DEFAULT_ROUTER_DECISION_JOULES
    if base_j <= 0.0:
        return 0.0

    new_d = max(0, int(new_docs))
    tot_d = max(0, int(total_docs))

    if step_i <= 0 and new_d == 0 and tot_d == 0:
        return base_j

    if kv_cached and step_i > 0:
        mult = (
            ROUTER_KV_STEP_BASE_RATIO
            + ROUTER_PER_NEW_DOC_RATIO * new_d
            + ROUTER_KV_CACHE_ATTN_RATIO * tot_d
        )
        return base_j * mult

    return base_j * (1.0 + ROUTER_PER_NEW_DOC_RATIO * tot_d)


def get_offline_step_joules(
    dataset: str,
    action_id: int,
    cost_table_path: Optional[str] = None,
    num_docs: int = 0,
) -> float:
    ds_key = normalize_dataset_key(dataset)
    cal_datasets, cal_default = reload_cost_table(resolve_cost_table_path(cost_table_path))

    if ds_key in cal_datasets and action_id in cal_datasets[ds_key]:
        base_j = float(cal_datasets[ds_key][action_id])
    elif action_id in cal_default:
        base_j = float(cal_default[action_id])
    else:
        table = LEGACY_OFFLINE_ACTION_JOULES.get(ds_key, DEFAULT_ACTION_JOULES)
        base_j = float(table.get(action_id, 0.0))

    extra_docs = max(0, int(num_docs) - BASELINE_CALIBRATED_DOCS)
    if extra_docs > 0:
        if action_id in _CONTEXT_LLM_ACTIONS:
            return base_j * (1.0 + WORKER_LLM_PER_DOC_SCALE * extra_docs)
        if action_id in _CONTEXT_SLM_ACTIONS:
            return base_j * (1.0 + WORKER_SLM_PER_DOC_SCALE * extra_docs)
    return base_j
