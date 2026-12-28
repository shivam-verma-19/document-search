"""Document repository abstraction for dependency injection and testability."""

import logging
import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import List, Optional

logger = logging.getLogger(__name__)

# Minimum similarity score to admit a vector result into retrieval.
# Chunks below this are too distant from the query to be useful context.
# Set to 0.0 to disable filtering. Typical useful range: 0.3–0.6.
VECTOR_SCORE_THRESHOLD = float(os.getenv("VECTOR_SCORE_THRESHOLD", "0.35"))


@dataclass
class SearchDocument:
    """Represents a document returned from search."""

    page_content: str
    doc_id: str = ""
    metadata: dict = field(default_factory=dict)
    score: Optional[float] = None  # vector similarity; None for keyword-only hits


class DocumentRepository(ABC):
    """Abstract interface for document search operations."""

    @abstractmethod
    def vector_search(
        self, embedding: list[float], k: int, filters: Optional[dict] = None
    ) -> List[SearchDocument]:
        pass

    @abstractmethod
    def keyword_search(
        self, query: str, k: int, filters: Optional[dict] = None
    ) -> List[SearchDocument]:
        pass


class HybridDocumentRepository(DocumentRepository):
    """Concrete implementation combining vector and keyword search."""

    def __init__(self):
        self._bm25_retriever = None
        self._bm25_corpus_version: int = -1
        self._bm25_lock = threading.Lock()

    def vector_search(
        self, embedding: list[float], k: int, filters: Optional[dict] = None
    ) -> List[SearchDocument]:
        """
        Vector search via S3 Vectors with similarity score threshold and metadata filtering.

        Chunks below VECTOR_SCORE_THRESHOLD are discarded before RRF fusion,
        preventing low-relevance content from polluting the prompt context.
        """
        from . import s3_vectors_client as vector_store
        from .retry import retry_with_backoff

        try:
            results = retry_with_backoff(
                lambda: vector_store.search_documents(
                    embedding,
                    k=k,
                    score_threshold=VECTOR_SCORE_THRESHOLD,
                    filters=filters,
                )
            )
            seen: set[str] = set()
            docs = []
            for item in results:
                doc_id = item.get("_id", "")
                source = item.get("_source", {})
                text = source.get("text", "")
                meta = source.get("metadata", {})
                score = float(item.get("score", 1.0))
                if text and doc_id not in seen:
                    seen.add(doc_id)
                    docs.append(
                        SearchDocument(
                            page_content=text,
                            doc_id=doc_id,
                            metadata=meta,
                            score=score,
                        )
                    )
            logger.debug(
                f"Vector search returned {len(docs)} docs "
                f"(threshold={VECTOR_SCORE_THRESHOLD})"
            )
            return docs
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")
            return []

    def keyword_search(
        self, query: str, k: int, filters: Optional[dict] = None
    ) -> List[SearchDocument]:
        """Keyword search via BM25 cache — retriever rebuilt only on corpus version change."""
        from .bm25_cache import _warm_version, get_corpus
        from .hybrid import BM25Retriever

        try:
            corpus_documents = get_corpus()
            if not corpus_documents:
                logger.debug("BM25 corpus empty, skipping keyword search")
                return []

            with self._bm25_lock:
                if (
                    self._bm25_retriever is None
                    or self._bm25_corpus_version != _warm_version
                ):
                    all_docs = [
                        SearchDocument(
                            page_content=document["text"],
                            doc_id=document.get("doc_id", f"bm25:{i}"),
                            metadata=document.get("metadata", {}),
                        )
                        for i, document in enumerate(corpus_documents)
                    ]
                    self._bm25_retriever = BM25Retriever(all_docs)
                    self._bm25_corpus_version = _warm_version
                    logger.debug(
                        f"BM25 retriever rebuilt for corpus v{_warm_version} "
                        f"({len(corpus_documents)} docs)"
                    )

            fetch_k = max(k * 4, 20) if filters else k
            results = self._bm25_retriever.search(query, k=fetch_k)
            # Copy so callers never mutate the cached retriever's documents.
            results = [replace(doc, score=None) for doc in results]

            if filters:
                filtered_results = []
                for doc in results:
                    meta = doc.metadata or {}
                    match = True
                    for f_key, f_val in filters.items():
                        if f_val is None:
                            continue
                        if f_key == "user_id":
                            if str(meta.get("user_id", "")) != str(f_val):
                                match = False
                                break
                        elif f_key in ("section", "section_header"):
                            sec = str(meta.get("section_header", "")).lower()
                            if str(f_val).lower() not in sec:
                                match = False
                                break
                        elif f_key in meta:
                            if str(meta[f_key]).lower() != str(f_val).lower():
                                match = False
                                break
                    if match:
                        filtered_results.append(doc)
                    if len(filtered_results) >= k:
                        break
                results = filtered_results

            logger.debug(f"BM25 search returned {len(results)} docs")
            return results[:k]
        except Exception as e:
            logger.warning(f"BM25 search failed: {e}")
            return []


_default_repository: Optional[DocumentRepository] = None


def get_repository() -> DocumentRepository:
    global _default_repository
    if _default_repository is None:
        _default_repository = HybridDocumentRepository()
    return _default_repository


def set_repository(repo: DocumentRepository) -> None:
    global _default_repository
    _default_repository = repo
