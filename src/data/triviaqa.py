import logging
from typing import Any, Dict, Generator, List, Optional
from datasets import load_dataset

from .base import BaseStreamer

logger = logging.getLogger(__name__)


def _dedupe_answers(candidates: List[Any]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in candidates:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


class TriviaQAStreamer(BaseStreamer):
    """
    Streams Open-Domain TriviaQA (`mandarjoshi/trivia_qa`, `rc.nocontext`).
    Provides parametric-friendly factoid questions with full official answer aliases.
    """

    def __init__(
        self,
        setting: str = "fullwiki",
        split: str = "train",
        limit: Optional[int] = None,
        **kwargs,
    ):
        self.setting = setting
        self.split = split
        self.limit = limit
        self.dataset: Optional[Any] = None

        dataset_path = kwargs.pop("path", "mandarjoshi/trivia_qa")
        dataset_name = kwargs.pop("name", "rc.nocontext")

        try:
            logger.info(
                f"Loading TriviaQA from {dataset_path} ({dataset_name}) split='{split}'..."
            )
            self.dataset = load_dataset(dataset_path, dataset_name, split=self.split, **kwargs)

            self.total_size: int = len(self.dataset)
            col_names = getattr(self.dataset, "column_names", None) or []
            if "_orig_idx" not in col_names and hasattr(self.dataset, "add_column"):
                self.dataset = self.dataset.add_column("_orig_idx", list(range(self.total_size)))

            if self.limit:
                logger.info(f"Limiting dataset to first {self.limit} samples.")
                self.dataset = self.dataset.select(range(min(self.limit, len(self.dataset))))

        except Exception as e:
            logger.error(f"Failed to load TriviaQA: {e}")
            raise e

    def stream(self, shuffle: bool = False, seed: Optional[int] = None) -> Generator[Dict[str, Any], None, None]:
        if self.dataset is None:
            raise ValueError("Dataset not initialized.")
        dataset = self.dataset.shuffle(seed=seed) if shuffle else self.dataset
        for i, row in enumerate(dataset):
            orig_idx = row.get("_orig_idx", i)
            yield self._process_row(row, fallback_idx=orig_idx)

    def _process_row(self, row: Any, fallback_idx: int = 0) -> Dict[str, Any]:
        """Converts HuggingFace TriviaQA rc.nocontext row to Thrifty RAG schema."""
        ans_field = row.get("answer", {})
        candidates: List[Any] = []
        if isinstance(ans_field, dict):
            candidates.append(ans_field.get("value", ""))
            candidates.extend(ans_field.get("aliases", []) or [])
            candidates.extend(ans_field.get("normalized_aliases", []) or [])
            matched = ans_field.get("matched_wiki_entity_name", "")
            if matched:
                candidates.append(matched)
        elif isinstance(ans_field, list):
            candidates.extend(ans_field)
        elif isinstance(ans_field, str):
            candidates.append(ans_field)

        answers = _dedupe_answers(candidates)
        primary_answer = answers[0] if answers else ""
        row_id = row.get("question_id") or f"triviaqa_{self.split}_{fallback_idx}"

        return {
            "id": str(row_id),
            "question": row.get("question", ""),
            "answer": primary_answer,
            "answers": answers if answers else [""],
            "gold_titles": [],
            "corpus": [],
        }
