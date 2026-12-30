from collections import defaultdict
from typing import Any, Dict, List, Optional, Set
import random
import json
import logging
from datasets import Dataset
from src.agent import actions
from src.agent.prompts import format_state_for_prompt

logger = logging.getLogger(__name__)


def _strategy_key_for_episode(episode: Dict[str, Any]) -> str:
    strat = episode.get("strategy")
    if strat:
        return str(strat)
    steps = episode.get("steps") or []
    return str([int(s["action_id"]) for s in steps if "action_id" in s])


def balance_episodes_by_strategy(
    episodes: List[Dict[str, Any]],
    max_per_strategy: Optional[int] = None,
    min_per_strategy: Optional[int] = None,
    max_repeat_factor: int = 3,
    rng: Optional[random.Random] = None,
) -> List[Dict[str, Any]]:
    """
    Rebalance Oracle episodes across trajectory strategies so dominant cheap
    strategies (e.g. [2 -> 0]) cannot drown out parametric ([1]), hybrid
    ([2 -> 3 -> 1]), reasoning (IRCoT), or decomposition ([6 -> ...]) priors.

    Downsampling is round-robin stratified across datasets to preserve full
    cross-dataset coverage. Upsampling is capped at `max_repeat_factor` so
    rare strategies are never over-memorized.
    """
    if not episodes or (not max_per_strategy and not min_per_strategy):
        return list(episodes)

    rng = rng or random.Random(0)
    by_strat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ep in episodes:
        by_strat[_strategy_key_for_episode(ep)].append(ep)

    balanced: List[Dict[str, Any]] = []
    for strat_key in sorted(by_strat.keys()):
        group = list(by_strat[strat_key])
        n_orig = len(group)

        if max_per_strategy and n_orig > max_per_strategy:
            # Round-robin stratified sample across datasets
            by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for ep in group:
                by_ds[str(ep.get("dataset", "unknown"))].append(ep)
            for ds_eps in by_ds.values():
                rng.shuffle(ds_eps)
            picked: List[Dict[str, Any]] = []
            ds_keys = sorted(by_ds.keys())
            while len(picked) < max_per_strategy:
                progressed = False
                for dk in ds_keys:
                    if by_ds[dk] and len(picked) < max_per_strategy:
                        picked.append(by_ds[dk].pop())
                        progressed = True
                if not progressed:
                    break
            group = picked
        elif min_per_strategy and 0 < n_orig < min_per_strategy:
            target = min(min_per_strategy, n_orig * max(1, int(max_repeat_factor)))
            if target > n_orig:
                extra = target - n_orig
                pool = list(group)
                rng.shuffle(pool)
                for i in range(extra):
                    group.append(pool[i % len(pool)])

        logger.info("SFT strategy balance | %-36s : %4d -> %4d episodes", strat_key[:36], n_orig, len(group))
        balanced.extend(group)

    rng.shuffle(balanced)
    return balanced


def load_and_clean_dataset(
    jsonl_files: list,
    tokenizer,
    oversample_config: Optional[Dict[str, object]] = None,
    rng: Optional[random.Random] = None,
) -> Dataset:

    samples = []

    oversample_config = oversample_config or {}
    complex_action_ids: Set[int] = set(oversample_config.get("complex_action_ids", []))
    complex_multiplier = float(oversample_config.get("complex_multiplier", 1.0))
    max_per_strategy = oversample_config.get("max_episodes_per_strategy")
    min_per_strategy = oversample_config.get("min_episodes_per_strategy")
    max_repeat_factor = int(oversample_config.get("max_repeat_factor", 3))
    rng = rng or random.Random(0)

    episodes: List[Dict[str, Any]] = []
    for fpath in jsonl_files:
        with open(fpath, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f):
                try:
                    episode = json.loads(line)
                    if "steps" not in episode or not episode["steps"]:
                        continue
                    episodes.append(episode)
                except json.JSONDecodeError:
                    logging.warning(f"Skipping bad JSON in {fpath} line {line_num}")
                    continue

    episodes = balance_episodes_by_strategy(
        episodes,
        max_per_strategy=int(max_per_strategy) if max_per_strategy else None,
        min_per_strategy=int(min_per_strategy) if min_per_strategy else None,
        max_repeat_factor=max_repeat_factor,
        rng=rng,
    )

    for episode in episodes:
        for step in episode["steps"]:
            pre_state = step["pre_state"]
            prompt_text = format_state_for_prompt(pre_state)
            action_id = step["action_id"]
            target_text = f" Action: {action_id}"
            full_text = prompt_text + target_text + tokenizer.eos_token

            weight = 1.0
            if action_id in complex_action_ids:
                weight *= complex_multiplier

            repeat_count = int(weight)
            remainder = weight - repeat_count
            if rng.random() < remainder:
                repeat_count += 1

            for _ in range(max(1, repeat_count)):
                samples.append({"text": full_text})

    logging.info(f"Extracted {len(samples)} training steps from {len(episodes)} episodes ({len(jsonl_files)} files).")
    return Dataset.from_list(samples)


def format_completion(action_id: int) -> str:
    """
    Constructs the target string (the Action).
    We currently train on the action ID only (no arguments).
    """
    return f" Action: {action_id}"
