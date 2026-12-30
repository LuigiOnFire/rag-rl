import logging
import re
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


def _parse_hop_count(sample_id: str, decomposition: Any) -> int:
    match = re.match(r"^(\d+)hop", str(sample_id or ""))
    if match:
        return int(match.group(1))
    if isinstance(decomposition, list) and decomposition:
        return len(decomposition)
    return 0


class MusiqueStreamer(BaseStreamer):
    """
    Streams the MuSiQue-Ans (answerable multi-hop) dataset for Thrifty RAG.
    Uses `bdsaglam/musique` config `'answerable'` by default (splits: 'train', 'validation').
    """

    def __init__(
        self,
        setting: str = "fullwiki",
        split: str = "train",
        limit: Optional[int] = None,
        answerable_only: bool = True,
        **kwargs,
    ):
        """
        Args:
            setting: 'fullwiki' (open-domain retrieval) or 'distractor' (inline 20 paragraphs).
            split: 'train' or 'validation'.
            limit: If set, only load the first N samples.
            answerable_only: Filter out unanswerable MuSiQue-Full questions (default True).
            kwargs: Optional overrides (e.g., path="bdsaglam/musique", name="answerable").
        """
        self.setting = setting
        self.split = split
        self.limit = limit
        self.answerable_only = answerable_only
        self.dataset: Optional[Any] = None

        dataset_path = kwargs.pop("path", "bdsaglam/musique")
        dataset_name = kwargs.pop("name", "answerable" if answerable_only else "default")

        try:
            logger.info(
                f"Loading MuSiQue from {dataset_path} ({dataset_name}) split='{split}'..."
            )
            self.dataset = load_dataset(dataset_path, dataset_name, split=self.split, **kwargs)

            col_names = getattr(self.dataset, "column_names", None) or []
            if self.answerable_only and "answerable" in col_names and hasattr(self.dataset, "filter"):
                self.dataset = self.dataset.filter(lambda x: bool(x.get("answerable", True)))

            self.total_size: int = len(self.dataset)
            if "_orig_idx" not in col_names and hasattr(self.dataset, "add_column"):
                self.dataset = self.dataset.add_column("_orig_idx", list(range(self.total_size)))

            if self.limit:
                logger.info(f"Limiting dataset to first {self.limit} samples.")
                self.dataset = self.dataset.select(range(min(self.limit, len(self.dataset))))

        except Exception as e:
            logger.error(f"Failed to load MuSiQue: {e}")
            raise e

    def stream(self, shuffle: bool = False, seed: Optional[int] = None) -> Generator[Dict[str, Any], None, None]:
        if self.dataset is None:
            raise ValueError("Dataset not initialized.")
        dataset = self.dataset.shuffle(seed=seed) if shuffle else self.dataset
        for i, row in enumerate(dataset):
            orig_idx = row.get("_orig_idx", i)
            yield self._process_row(row, fallback_idx=orig_idx)

    def _process_row(self, row: Any, fallback_idx: int = 0) -> Dict[str, Any]:
        """Converts HuggingFace MuSiQue row to Thrifty RAG schema."""
        raw_answer = row.get("answer", "")
        raw_aliases = row.get("answer_aliases", []) or []
        answers = _dedupe_answers([raw_answer] + list(raw_aliases))
        primary_answer = answers[0] if answers else ""

        row_id = row.get("id") or f"musique_{self.split}_{fallback_idx}"
        paragraphs = row.get("paragraphs", []) or []
        decomposition = row.get("question_decomposition", []) or []

        processed: Dict[str, Any] = {
            "id": str(row_id),
            "question": row.get("question", ""),
            "answer": primary_answer,
            "answers": answers if answers else [""],
            "gold_titles": [],
            "corpus": [],
            "hop_count": _parse_hop_count(str(row_id), decomposition),
        }

        # Inline distractor paragraphs (only when setting != 'fullwiki')
        if self.setting != "fullwiki" and paragraphs:
            for para in paragraphs:
                title = para.get("title", "")
                text = para.get("paragraph_text", "")
                processed["corpus"].append(f"{title}: {text}")

        # Build idx -> title lookup from paragraphs to resolve paragraph_support_idx
        para_title_by_idx: Dict[int, str] = {}
        for pos, para in enumerate(paragraphs):
            p_idx = para.get("idx", pos)
            if isinstance(p_idx, int):
                para_title_by_idx[p_idx] = para.get("title", "")

        gold_titles: List[str] = []
        for step in decomposition:
            if not isinstance(step, dict):
                continue
            support_idx = step.get("paragraph_support_idx")
            if isinstance(support_idx, int):
                title = para_title_by_idx.get(support_idx)
                if title is None and 0 <= support_idx < len(paragraphs):
                    title = paragraphs[support_idx].get("title", "")
                if title:
                    gold_titles.append(title)
            elif "paragraph_support" in step and isinstance(step["paragraph_support"], list):
                for support in step["paragraph_support"]:
                    if isinstance(support, dict) and support.get("title"):
                        gold_titles.append(support["title"])

        if not gold_titles and paragraphs:
            for para in paragraphs:
                if para.get("is_supporting") and para.get("title"):
                    gold_titles.append(para["title"])

        processed["gold_titles"] = list(dict.fromkeys(t for t in gold_titles if t))
        return processed
