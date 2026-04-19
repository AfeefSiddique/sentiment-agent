import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.core.config import get_settings
from app.models.schemas import HealthResponse

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Sentiment Agent API...")
    # Warm up NLP + embedder on startup to avoid cold-start latency on first request
    try:
        from app.services.nlp_pipeline import _get_vader, _get_spacy
        _get_vader()
        _get_spacy()
        logger.info("NLP models warmed up.")
    except Exception as e:
        logger.warning(f"Warm-up warning (non-fatal): {e}")
    yield
    logger.info("Shutting down Sentiment Agent API.")


app = FastAPI(
    title="Sentiment Analysis AI Agent",
    description=(
        "Rule-based sentiment analysis API using FastAPI, RAG, NSL, and Pinecone. "
        "All tone and threshold decisions are fully auditable via rule traces."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ───────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if not settings.is_production else ["https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routes ─────────────────────────────────────────────────────────────────
app.include_router(router, prefix="/api/v1")


# ── Health check ───────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    from app.services.sentiment_service import SentimentService
    checks = SentimentService().health_check()
    return HealthResponse(
        status="ok",
        version="1.0.0",
        **checks,
    )

# ── Global exception handler ───────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"success": False, "detail": "Internal server error"},
    )
