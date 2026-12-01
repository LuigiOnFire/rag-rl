from abc import ABC, abstractmethod
from typing import Dict, Any, Iterator, Optional

class BaseStreamer(ABC):
    def __init__(self, split: str = "train", limit: Optional[int] = None):
        self.split = split
        self.limit = limit

    @abstractmethod
    def stream(self, shuffle: bool = False, seed: Optional[int] = None) -> Iterator[Dict[str, Any]]:
        """
        MUST yield dictionaries containing at least:
        {
            "question": str,
            "answer": str,
            "corpus": List[str]
        }
        """
        pass