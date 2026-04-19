"""
Sentiment Service — Main Orchestrator
--------------------------------------
Wires together:
  NLPPipeline → RAGService → RuleEngine → SentimentResult

Call flow:
  1. NLPPipeline.analyze(text)        → raw_score, confidence, features
  2. RAGService.retrieve(text)        → rag_contexts, rag_score_adj
  3. Blend scores                     → blended_score
  4. RuleEngine.apply(blended_score)  → label, adjusted_score, tone, traces
  5. Build SentimentResult
"""

import time
import logging
from typing import Optional

from app.services.nlp_pipeline import NLPPipeline
from app.services.rag_service import RAGService
from app.services.rule_engine import RuleEngine
from app.models.schemas import SentimentResult, SentimentLabel, AnalyzeRequest

logger = logging.getLogger(__name__)

# Module-level singletons — initialized once per worker
_nlp = NLPPipeline()
_rag = RAGService()
_rules = RuleEngine()


class SentimentService:

    async def analyze(self, request: AnalyzeRequest) -> SentimentResult:
        t0 = time.perf_counter()

        # ── 1. NLP Pipeline ────────────────────────────────────────────
        raw_score, confidence, features = _nlp.analyze(request.text)
        logger.debug(f"NLP → raw_score={raw_score}, confidence={confidence}")

        # ── 2. RAG Retrieval ───────────────────────────────────────────
        rag_contexts, rag_adj = _rag.retrieve(
            text=request.text,
            context=request.context,
            top_k=3,
        )
        logger.debug(f"RAG → {len(rag_contexts)} contexts, adj={rag_adj}")

        # ── 3. Blend NLP + RAG scores ──────────────────────────────────
        blended_score = max(-1.0, min(1.0, raw_score + rag_adj))

        # ── 4. Rule Engine ─────────────────────────────────────────────
        label_str, final_score, tone, traces = _rules.apply(
            raw_score=blended_score,
            confidence=confidence,
            text=request.text,
            context=request.context,
        )

        # Map string label → enum (safe fallback)
        try:
            label = SentimentLabel(label_str)
        except ValueError:
            label = SentimentLabel.UNCERTAIN

        # ── 5. Build result ────────────────────────────────────────────
        elapsed_ms = (time.perf_counter() - t0) * 1000

        result = SentimentResult(
            label=label,
            score=final_score,
            confidence=confidence,
            tone=tone,
            context_used=request.context,
            rule_traces=traces if request.include_metadata else None,
            rag_contexts=rag_contexts if request.include_metadata else None,
            processing_time_ms=round(elapsed_ms, 2),
        )

        logger.info(
            f"Sentiment analysis complete | "
            f"label={label.value} score={final_score} "
            f"confidence={confidence} time={elapsed_ms:.1f}ms"
        )
        return result

    def health_check(self) -> dict:
        return {
            "pinecone_connected": _rag.is_connected(),
            "rules_loaded": True,
            "nlp_ready": True,
        }
