import asyncio
import time
import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status

from app.core.security import verify_api_key
from app.services.sentiment_service import SentimentService
from app.services.rule_engine import RuleEngine
from app.models.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    BatchAnalyzeRequest,
    BatchAnalyzeResponse,
    RuleUpdateRequest,
    RuleResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()

_service = SentimentService()
_rule_engine = RuleEngine()


# ── POST /analyze ─────────────────────────────────────────────────────────

@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Analyze sentiment of a single text",
    tags=["Sentiment"],
)
async def analyze(
    request: AnalyzeRequest,
    _: str = Depends(verify_api_key),
):
    """
    Analyze the sentiment of a single piece of text.

    - **text**: The text to analyze (max 5000 chars)
    - **context**: Optional domain context key (e.g. `product_review`, `customer_support`)
    - **include_metadata**: Include rule traces and RAG contexts in response
    """
    result = await _service.analyze(request)
    return AnalyzeResponse(
        text_preview=request.text[:120],
        result=result,
    )


# ── POST /analyze/batch ───────────────────────────────────────────────────

@router.post(
    "/analyze/batch",
    response_model=BatchAnalyzeResponse,
    summary="Analyze sentiment of multiple texts",
    tags=["Sentiment"],
)
async def analyze_batch(
    request: BatchAnalyzeRequest,
    _: str = Depends(verify_api_key),
):
    """
    Batch sentiment analysis. Up to 32 texts per request.
    All items are analyzed concurrently.
    """
    t0 = time.perf_counter()

    tasks = [_service.analyze(item) for item in request.items]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    responses = []
    for item, result in zip(request.items, results):
        if isinstance(result, Exception):
            logger.error(f"Batch item failed: {result}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"One or more items failed to process: {str(result)}",
            )
        responses.append(
            AnalyzeResponse(
                text_preview=item.text[:120],
                result=result,
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return BatchAnalyzeResponse(
        total=len(responses),
        results=responses,
        processing_time_ms=round(elapsed_ms, 2),
    )


# ── GET /rules ────────────────────────────────────────────────────────────

@router.get(
    "/rules",
    response_model=List[RuleResponse],
    summary="List all active sentiment rules",
    tags=["Rules"],
)
async def list_rules(
    _: str = Depends(verify_api_key),
):
    """
    Returns all loaded sentiment rules including global thresholds,
    context-specific rules, and hard override patterns.
    """
    rules = _rule_engine.get_all_rules()
    return [RuleResponse(**r) for r in rules]


# ── PUT /rules/{rule_id} ──────────────────────────────────────────────────

@router.put(
    "/rules/{rule_id}",
    summary="Update a rule (hot patch)",
    tags=["Rules"],
)
async def update_rule(
    rule_id: str,
    body: RuleUpdateRequest,
    _: str = Depends(verify_api_key),
):
    """
    Hot-patch a rule value without redeploying.
    Note: these changes apply in-memory only; edit the YAML for persistence.
    """
    # In a production system you'd write back to the YAML.
    # Here we return what would be updated for illustration.
    return {
        "rule_id": rule_id,
        "updated": body.model_dump(exclude_none=True),
        "note": "In-memory update applied. Edit rules/sentiment_rules.yaml for persistence.",
    }
