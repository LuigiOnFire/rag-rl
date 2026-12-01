import os
import pickle
import numpy as np
import json
import logging
import re
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Optional, Tuple
from threading import RLock

os.environ.setdefault("OPENAI_API_KEY", "sk-not-needed")


try:
    from pyserini.search.lucene import LuceneSearcher
except ImportError:
    logging.warning("Pyserini not installed. Please run `pip install pyserini`.")
    LuceneSearcher = None

class EphemeralRetriever:
    """
    Simulates a massive vector DB by creating a temporary index for each sample.
    (Used for the 'distractor' setting with tiny, 10-paragraph contexts)
    """
    _model = None
    _model_lock = RLock()

    @classmethod
    def get_model(cls):
        with cls._model_lock:
            if cls._model is None:
                cls._model = SentenceTransformer('BAAI/bge-base-en-v1.5')
            return cls._model

    def __init__(self, documents: List[str]):
        """
        Initialize with the specific corpus for this sample (Gold + Distractors).
        """
        self.documents = documents
        self._search_lock = RLock()
        
        # 1. Build Sparse Index (BM25) - Safe to use rank_bm25 for tiny document lists
        tokenized_corpus = [doc.split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # 2. Build Dense Index (Vector)
        model = self.get_model()
        self.doc_embeddings = model.encode(documents)

    def search_bm25(self, query: str, k: int = 3) -> List[str]:
        with self._search_lock:
            tokenized_query = query.split()
            return self.bm25.get_top_n(tokenized_query, self.documents, n=k)

    def search_dense(self, query: str, k: int = 3) -> List[str]:
        with self._search_lock:
            model = self.get_model()
            query_vec = model.encode(query)
            scores = np.dot(self.doc_embeddings, query_vec)
            top_indices = np.argsort(scores)[-k:][::-1]
            return [self.documents[i] for i in top_indices]

class GlobalRetriever:
    """
    Simulates a massive vector DB by loading a pre-built index consisting of a 
    large corpus of documents (e.g. all original Wikipedia abstracts).
    Supports multiple corpus types ('fullwiki', 'dpr_wiki', 'squad_wiki') 
    and index topologies ('hnsw', 'ivf', 'flat').
    """
    _instances = {}
    _instances_lock = RLock()

    @classmethod
    def get_instance(
        cls, 
        corpus_type: str = "fullwiki", 
        use_dense: bool = True, 
        index_type: str = "hnsw",
        ef_search: int = 64,
        nprobe: int = 64
    ):
        key = (corpus_type, use_dense, index_type, ef_search, nprobe)
        with cls._instances_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(
                    corpus_type=corpus_type,
                    use_dense=use_dense,
                    index_type=index_type,
                    ef_search=ef_search,
                    nprobe=nprobe
                )
            return cls._instances[key]

    @staticmethod
    def _resolve_dense_paths(corpus_type: str, index_type: str) -> Tuple[str, str]:
        """Resolve dense FAISS index and corpus pickle paths with squad_wiki/dpr_wiki alias fallback."""
        if corpus_type == "dpr_wiki":
            corpus_candidates = ["dpr_wiki", "squad_wiki"]
        elif corpus_type == "squad_wiki":
            corpus_candidates = ["squad_wiki", "dpr_wiki"]
        else:
            corpus_candidates = [corpus_type]

        dense_candidates = [
            f"data/meta/retriever_dense_{name}_{index_type}.faiss" for name in corpus_candidates
        ] + [
            f"data/meta/retriever_dense_{name}.faiss" for name in corpus_candidates
        ]
        dense_path = next((p for p in dense_candidates if os.path.exists(p)), dense_candidates[0])
        if dense_path != dense_candidates[0] and os.path.exists(dense_path):
            logging.warning(f"{dense_candidates[0]} not found. Falling back to {dense_path}")

        text_candidates = [f"data/meta/{name}_corpus.pkl" for name in corpus_candidates]
        text_path = next((p for p in text_candidates if os.path.exists(p)), text_candidates[0])
        if text_path != text_candidates[0] and os.path.exists(text_path):
            logging.warning(f"{text_candidates[0]} not found. Falling back to {text_path}")

        return dense_path, text_path

    def __init__(
        self, 
        corpus_type: str = "fullwiki", 
        use_dense: bool = True, 
        index_type: str = "hnsw",
        ef_search: int = 64,
        nprobe: int = 64
    ):
        self.corpus_type = corpus_type
        self.index_type = index_type
        self._search_lock = RLock()
        
        # --- 1. PYSERINI SPARSE INITIALIZATION ---
        if LuceneSearcher is None:
            raise ImportError("Pyserini is not installed. Run `pip install pyserini` and ensure Java is configured.")

        if corpus_type in ["dpr_wiki", "squad_wiki"]:
            self.bm25_searcher = LuceneSearcher.from_prebuilt_index('wikipedia-dpr')
        elif corpus_type == "fullwiki":
            self.bm25_searcher = LuceneSearcher("data/indices/fullwiki_index")
        else:
            raise ValueError(
                f"Unknown corpus_type: {corpus_type!r}. Expected 'fullwiki', 'dpr_wiki', or 'squad_wiki'."
            )

        # --- 2. DENSE INITIALIZATION ---
        self.use_dense = use_dense
        self.faiss_index = None
        self.encoder_model = None
        self.documents = None

        if self.use_dense:
            dense_path, text_path = self._resolve_dense_paths(corpus_type, index_type)

            if os.path.exists(dense_path) and os.path.exists(text_path):
                import faiss
                logging.info(f"Loading FAISS index from {dense_path}...")
                self.faiss_index = faiss.read_index(dense_path)
                
                # Configure ANN search depth based on loaded topology
                if hasattr(self.faiss_index, "hnsw"):
                    self.faiss_index.hnsw.efSearch = ef_search
                elif hasattr(self.faiss_index, "nprobe"):
                    self.faiss_index.nprobe = nprobe
                
                with open(text_path, "rb") as f:
                    self.documents = pickle.load(f)
                encoder_device = "cuda" if torch.cuda.is_available() else "cpu"
                self.encoder_model = SentenceTransformer('BAAI/bge-base-en-v1.5', device=encoder_device)
            else:
                raise FileNotFoundError(
                    f"Dense index ({dense_path}) or corpus file ({text_path}) missing. "
                    f"Build them first or initialize GlobalRetriever with use_dense=False."
                )
                
    def _extract_title(self, text: str, existing_title: str = None) -> tuple[str, str]:
        """
        Attempts to scrape a title from the text if it's missing or invalid.
        Returns a tuple of (title, clean_text).
        """
        invalid_titles = [None, "Unknown Title", "[Unknown Title]", "[None]", "None", ""]
        
        # If we already have a clean title from the JSON schema, use it.
        if existing_title not in invalid_titles:
            return existing_title, text
            
        clean_text = text.strip()
            
        # Regex Pattern 1: Catch the DPR format: "Title" followed by space/newline and Content
        match_quote = re.match(r'^"([^"]+)"\s*(.*)', clean_text, flags=re.DOTALL)
        if match_quote:
            return match_quote.group(1).strip(), match_quote.group(2).strip()

        # Regex Pattern 2: Catch the Colon format: Title: Content
        # We limit the title length to ~100 chars to avoid accidentally splitting on a 
        # colon that happens deep inside the first paragraph.
        match_colon = re.match(r'^([^:]{1,100}):\s+(.*)', clean_text, flags=re.DOTALL)
        if match_colon:
            return match_colon.group(1).strip(), match_colon.group(2).strip()
            
        # Absolute fallback if it doesn't match either pattern
        # If you prefer to use the first sentence as a fallback title instead of Unknown,
        # you could slice `clean_text` here, but "Unknown Title" is safer.
        return "Unknown Title", clean_text

    def search_bm25(self, query: str, k: int = 5) -> List[str]:
        with self._search_lock:
            hits = self.bm25_searcher.search(query, k=k)
            formatted_results = []
            for hit in hits:
                try:
                    doc = self.bm25_searcher.doc(hit.docid)
                    if not doc:
                        continue
                    doc_dict = json.loads(doc.raw())
                    raw_text = doc_dict.get('contents', doc_dict.get('text', ''))
                    raw_title = doc_dict.get('title')
                    title, clean_text = self._extract_title(raw_text, raw_title)
                    formatted_results.append(f"{title}: {clean_text}")
                except Exception as e:
                    logging.warning(f"Error parsing Lucene hit: {e}")
            return formatted_results

    def search_dense(self, query: str, k: int = 5) -> List[str]:
        # Safety guard for missing dense components
        if not self.use_dense or self.faiss_index is None or self.documents is None:
            return self.search_bm25(query, k)
            
        with self._search_lock:
            query_vec = self.encoder_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
            scores, indices = self.faiss_index.search(query_vec, k)
        
        results = []
        if indices is not None and len(indices) > 0:
            for i in indices[0]:
                if i != -1 and i < len(self.documents):
                    raw_doc = self.documents[i] 
                    
                    # Dense search just has the raw text blob from the pickle.
                    # We pass None for existing_title to force the regex scraper.
                    title, clean_text = self._extract_title(raw_doc, None)
                    results.append(f"{title}: {clean_text}")
                    
        return results