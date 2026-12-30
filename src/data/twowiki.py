import logging
from typing import Dict, Any, Generator, List, Optional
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


class TwoWikiStreamer(BaseStreamer):
    """
    Streams the 2WikiMultihopQA dataset for Thrifty RAG.
    Uses `framolfese/2WikiMultihopQA` (splits: 'train', 'validation', 'test').
    """

    def __init__(
        self,
        setting: str = "fullwiki",
        split: str = "train",
        limit: Optional[int] = None,
        **kwargs,
    ):
        """
        Args:
            setting: 'fullwiki' (open-domain retrieval) or 'distractor' (inline context).
            split: 'train', 'validation', or 'test'.
            limit: If set, only load the first N samples.
            kwargs: Optional overrides (e.g., path="framolfese/2WikiMultihopQA", name=None).
        """
        self.setting = setting
        self.split = split
        self.limit = limit

        dataset_path = kwargs.pop("path", "framolfese/2WikiMultihopQA")
        dataset_name = kwargs.pop("name", None)

        try:
            logger.info(f"Loading 2WikiMultihopQA from {dataset_path} split='{split}'...")
            if dataset_name:
                self.dataset = load_dataset(dataset_path, dataset_name, split=self.split, **kwargs)
            else:
                self.dataset = load_dataset(dataset_path, split=self.split, **kwargs)

            self.total_size: int = len(self.dataset)
            col_names = getattr(self.dataset, "column_names", None) or []
            if "_orig_idx" not in col_names and hasattr(self.dataset, "add_column"):
                self.dataset = self.dataset.add_column("_orig_idx", list(range(self.total_size)))

            if self.limit:
                logger.info(f"Limiting dataset to first {self.limit} samples.")
                self.dataset = self.dataset.select(range(min(self.limit, len(self.dataset))))

        except Exception as e:
            logger.error(f"Failed to load 2WikiMultihopQA: {e}")
            raise e

    def stream(self, shuffle: bool = False, seed: Optional[int] = None) -> Generator[Dict[str, Any], None, None]:
        if not hasattr(self, "dataset") or self.dataset is None:
            raise ValueError("Dataset not initialized.")
        dataset = self.dataset.shuffle(seed=seed) if shuffle else self.dataset
        for i, row in enumerate(dataset):
            orig_idx = row.get("_orig_idx", i)
            yield self._process_row(row, fallback_idx=orig_idx)

    def _process_row(self, row: Any, fallback_idx: int = 0) -> Dict[str, Any]:
        """Converts HuggingFace 2WikiMultihopQA row to Thrifty RAG schema."""
        raw_answer = row.get("answer", "")
        raw_aliases = row.get("answer_aliases", []) or []
        answers = _dedupe_answers([raw_answer] + list(raw_aliases))
        primary_answer = answers[0] if answers else ""

        row_id = row.get("id") or row.get("_id") or f"twowiki_{self.split}_{fallback_idx}"

        processed: Dict[str, Any] = {
            "id": str(row_id),
            "question": row.get("question", ""),
            "answer": primary_answer,
            "answers": answers if answers else [""],
            "gold_titles": [],
            "corpus": [],
            "question_type": row.get("type", ""),
        }

        # Inline distractor context (only populated when setting != 'fullwiki')
        ctx = row.get("context")
        if self.setting != "fullwiki" and ctx:
            if isinstance(ctx, dict) and "title" in ctx and "sentences" in ctx:
                for title, sentences in zip(ctx["title"], ctx["sentences"]):
                    sent_text = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
                    processed["corpus"].append(f"{title}: {sent_text}")
            elif isinstance(ctx, list):
                for entry in ctx:
                    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                        title, sentences = entry[0], entry[1]
                        sent_text = " ".join(sentences) if isinstance(sentences, list) else str(sentences)
                        processed["corpus"].append(f"{title}: {sent_text}")

        # Supporting fact titles (dict or list-of-pairs schema)
        sf = row.get("supporting_facts")
        if isinstance(sf, dict) and "title" in sf:
            processed["gold_titles"] = list(dict.fromkeys(t for t in sf["title"] if t))
        elif isinstance(sf, list):
            titles = []
            for item in sf:
                if isinstance(item, (list, tuple)) and item:
                    titles.append(item[0])
                elif isinstance(item, dict) and item.get("title"):
                    titles.append(item["title"])
            processed["gold_titles"] = list(dict.fromkeys(t for t in titles if t))

        return processed
