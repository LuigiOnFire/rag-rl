import inspect
import random
import logging
from typing import List, Dict, Any, Optional

from .hotpot import HotpotQAStreamer
from .musique import MusiqueStreamer
from .twowiki import TwoWikiStreamer
from .squad import SQuADStreamer
from .nq import NQStreamer

logger = logging.getLogger(__name__)

# A simple registry mapping string names to class objects
DATASET_REGISTRY = {
    "hotpot": HotpotQAStreamer,
    "musique": MusiqueStreamer,
    "twowiki": TwoWikiStreamer,
    "squad": SQuADStreamer,
    "nq": NQStreamer,
}


class MixedStreamer:
    def __init__(
        self,
        dataset_names: List[str],
        weights: Optional[List[float]] = None,
        limit: Optional[int] = None,
        shuffle: bool = True,
        seed: Optional[int] = None,
        configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.configs = configs or {}
        self.streamers = []
        self.streamer_names = []
        self.shuffle = shuffle
        self.seed = seed
        self.rng = random.Random(seed) if seed is not None else random

        active_weights = []
        for position, name in enumerate(dataset_names):
            ds_config = self.configs.get(name, {})

            if name not in DATASET_REGISTRY:
                logger.warning(f"Dataset '{name}' is not recognized.")
                continue

            streamer_class = DATASET_REGISTRY[name]
            streamer_instance = streamer_class(limit=limit, **ds_config)
            self.streamers.append(streamer_instance)
            self.streamer_names.append(name)

            if weights is not None:
                active_weights.append(weights[position] if position < len(weights) else 1.0)

        self.weights = active_weights if weights is not None else None

    @property
    def total_available(self) -> int:
        """Sum of full (pre-limit) dataset sizes across all active streamers."""
        return sum(getattr(s, "total_size", len(s.dataset)) for s in self.streamers)

    @property
    def n_limit(self) -> int:
        """Total number of samples that will actually be streamed (post-limit)."""
        return sum(len(s.dataset) for s in self.streamers)

    def _start_child_stream(self, streamer):
        if "seed" in inspect.signature(streamer.stream).parameters:
            return streamer.stream(shuffle=self.shuffle, seed=self.seed)
        return streamer.stream(shuffle=self.shuffle)

    def stream(self):
        """Yields samples from active iterators, deterministically if seed was set."""
        active_iters = [self._start_child_stream(s) for s in self.streamers]
        active_names = list(self.streamer_names)
        active_weights = list(self.weights) if self.weights else [1.0] * len(active_iters)

        while active_iters:
            idx = self.rng.choices(range(len(active_iters)), weights=active_weights, k=1)[0]
            try:
                item = next(active_iters[idx])
                item.setdefault("dataset", active_names[idx])
                yield item
            except StopIteration:
                active_iters.pop(idx)
                active_names.pop(idx)
                active_weights.pop(idx)