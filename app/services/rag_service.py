"""
RAG Service — Retrieval-Augmented Generation via Pinecone
----------------------------------------------------------
Flow:
  1. Embed the incoming text with sentence-transformers
  2. Query Pinecone nearest-neighbor index for similar contexts
  3. Return top-k context snippets to enrich sentiment classification

The retrieved contexts are passed to the rule engine and can optionally
be fed to an LLM for explanation generation.
"""

import logging
from typing import List, Optional, Tuple
from functools import lru_cache

from app.core.config import get_settings
from app.models.schemas import RAGContext

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Lazy singletons ────────────────────────────────────────────────────────

_embedder = None
_pinecone_index = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def _get_pinecone_index():
    global _pinecone_index
    if _pinecone_index is None:
        try:
            from pinecone import Pinecone
            pc = Pinecone(api_key=settings.pinecone_api_key)
            _pinecone_index = pc.Index(settings.pinecone_index_name)
            logger.info(f"Connected to Pinecone index: {settings.pinecone_index_name}")
        except Exception as e:
            logger.warning(f"Pinecone connection failed: {e}. RAG will be skipped.")
            _pinecone_index = False  # sentinel
    return _pinecone_index if _pinecone_index is not False else None


# ── RAG Service ────────────────────────────────────────────────────────────

class RAGService:
    """
    Retrieves semantically similar sentiment examples from Pinecone
    to provide contextual grounding for the classifier.
    """

    def retrieve(
        self,
        text: str,
        context: Optional[str] = None,
        top_k: int = 3,
    ) -> Tuple[List[RAGContext], float]:
        """
        Returns:
            contexts      : List[RAGContext] — top-k retrieved snippets
            rag_score_adj : float — score nudge derived from retrieved examples
        """
        index = _get_pinecone_index()
        if index is None:
            logger.debug("Pinecone unavailable — skipping RAG.")
            return [], 0.0

        try:
            vector = self._embed(text)
            filter_meta = {"context": context} if context else {}

            result = index.query(
                vector=vector,
                top_k=top_k,
                include_metadata=True,
                filter=filter_meta if filter_meta else None,
            )

            contexts: List[RAGContext] = []
            score_signals: List[float] = []

            for match in result.get("matches", []):
                meta = match.get("metadata", {})
                rag_ctx = RAGContext(
                    snippet=meta.get("text", "")[:200],
                    source=meta.get("source", "pinecone"),
                    score=round(float(match.get("score", 0.0)), 4),
                )
                contexts.append(rag_ctx)

                # If the indexed example has a known sentiment score, use it
                if "sentiment_score" in meta:
                    weight = float(match.get("score", 0.0))  # cosine similarity
                    score_signals.append(float(meta["sentiment_score"]) * weight)

            # Weighted average of retrieved example scores as a small adjustment
            rag_adj = 0.0
            if score_signals:
                rag_adj = sum(score_signals) / len(score_signals) * 0.10  # 10% blend

            return contexts, round(rag_adj, 4)

        except Exception as e:
            logger.warning(f"RAG retrieval failed: {e}")
            return [], 0.0

    def _embed(self, text: str) -> List[float]:
        embedder = _get_embedder()
        vector = embedder.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def upsert_example(
        self,
        id: str,
        text: str,
        sentiment_score: float,
        context: Optional[str] = None,
        source: str = "manual",
    ) -> bool:
        """Upsert a new labeled example into Pinecone."""
        index = _get_pinecone_index()
        if index is None:
            return False
        try:
            vector = self._embed(text)
            metadata = {
                "text": text[:500],
                "sentiment_score": sentiment_score,
                "source": source,
            }
            if context:
                metadata["context"] = context

            index.upsert(vectors=[{"id": id, "values": vector, "metadata": metadata}])
            return True
        except Exception as e:
            logger.error(f"Upsert failed: {e}")
            return False

    def is_connected(self) -> bool:
        return _get_pinecone_index() is not None
