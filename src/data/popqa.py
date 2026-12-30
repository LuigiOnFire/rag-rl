import json
import logging
from typing import Any, Dict, Generator, List, Optional
from datasets import load_dataset

from .base import BaseStreamer

logger = logging.getLogger(__name__)


def _parse_json_str_list(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw if x is not None]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if x is not None]
        except Exception:
            return [text]
    return []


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


class PopQAStreamer(BaseStreamer):
    """
    Streams PopQA (`akariasai/PopQA`) with leak-free deterministic train/validation partitioning.

    Because `akariasai/PopQA` publishes only a single `'test'` split (~14,267 rows):
      - split='train':      deterministic 80% partition (`orig_idx % 5 != 0`)
      - split='validation': deterministic 20% partition (`orig_idx % 5 == 0`)
      - split='test':       full unmodified split
    """

    def __init__(
        self,
        setting: str = "fullwiki",
        split: str = "validation",
        limit: Optional[int] = None,
        **kwargs,
    ):
        self.setting = setting
        self.split = split
        self.limit = limit
        self.dataset: Optional[Any] = None

        dataset_path = kwargs.pop("path", "akariasai/PopQA")

        try:
            logger.info(
                f"Loading PopQA from {dataset_path} (requested split='{split}', HF split='test')..."
            )
            full_ds = load_dataset(dataset_path, split="test", **kwargs)
            full_len = len(full_ds)
            col_names = getattr(full_ds, "column_names", None) or []
            if "_orig_idx" not in col_names and hasattr(full_ds, "add_column"):
                full_ds = full_ds.add_column("_orig_idx", list(range(full_len)))

            if split == "train":
                indices = [i for i in range(full_len) if (i % 5) != 0]
                self.dataset = full_ds.select(indices)
            elif split in ("validation", "val", "dev"):
                indices = [i for i in range(full_len) if (i % 5) == 0]
                self.dataset = full_ds.select(indices)
            elif split == "test":
                self.dataset = full_ds
            else:
                raise ValueError(
                    f"Unsupported PopQA split={split!r}. Expected 'train', 'validation', or 'test'."
                )

            self.total_size: int = len(self.dataset)

            if self.limit:
                logger.info(f"Limiting dataset to first {self.limit} samples.")
                self.dataset = self.dataset.select(range(min(self.limit, len(self.dataset))))

        except Exception as e:
            logger.error(f"Failed to load PopQA: {e}")
            raise e

    def stream(self, shuffle: bool = False, seed: Optional[int] = None) -> Generator[Dict[str, Any], None, None]:
        if self.dataset is None:
            raise ValueError("Dataset not initialized.")
        dataset = self.dataset.shuffle(seed=seed) if shuffle else self.dataset
        for i, row in enumerate(dataset):
            orig_idx = row.get("_orig_idx", i)
            yield self._process_row(row, fallback_idx=orig_idx)

    def _process_row(self, row: Any, fallback_idx: int = 0) -> Dict[str, Any]:
        """Converts HuggingFace PopQA row to Thrifty RAG schema."""
        possible = _parse_json_str_list(row.get("possible_answers"))
        o_aliases = _parse_json_str_list(row.get("o_aliases"))
        obj = row.get("obj", "")
        answers = _dedupe_answers(possible + [obj] + o_aliases)
        primary_answer = answers[0] if answers else ""

        row_id = row.get("id")
        id_str = f"popqa_{row_id}" if row_id is not None and str(row_id).strip() else f"popqa_{self.split}_{fallback_idx}"

        s_pop_raw = row.get("s_pop")
        s_pop = int(s_pop_raw) if isinstance(s_pop_raw, (int, float)) else 0

        return {
            "id": id_str,
            "question": row.get("question", ""),
            "answer": primary_answer,
            "answers": answers if answers else [""],
            "gold_titles": [row["s_wiki_title"]] if row.get("s_wiki_title") else [],
            "corpus": [],
            "s_pop": s_pop,
            "prop": row.get("prop", ""),
        }
