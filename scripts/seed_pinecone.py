"""
Seed Pinecone Index
--------------------
Run this ONCE to populate your Pinecone index with labeled sentiment examples.
These form the RAG knowledge base that enriches live analysis.

Usage:
    python scripts/seed_pinecone.py
"""

import sys
import uuid
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")
logger = logging.getLogger(__name__)

# ── Labeled example corpus ─────────────────────────────────────────────────
EXAMPLES = [
    # Product Reviews
    {"text": "This product is absolutely amazing, exceeded all my expectations!", "score": 0.95, "context": "product_review", "source": "seed"},
    {"text": "Works perfectly, great quality and fast shipping.", "score": 0.75, "context": "product_review", "source": "seed"},
    {"text": "Decent product, does what it says. Nothing special.", "score": 0.05, "context": "product_review", "source": "seed"},
    {"text": "Poor quality, broke after one week. Very disappointed.", "score": -0.70, "context": "product_review", "source": "seed"},
    {"text": "Terrible! Complete waste of money. Do not buy!", "score": -0.95, "context": "product_review", "source": "seed"},

    # Customer Support
    {"text": "The support team resolved my issue quickly, very impressed!", "score": 0.85, "context": "customer_support", "source": "seed"},
    {"text": "Issue was eventually fixed but took several attempts.", "score": 0.10, "context": "customer_support", "source": "seed"},
    {"text": "Still waiting for a response after 3 days. Very frustrated.", "score": -0.65, "context": "customer_support", "source": "seed"},
    {"text": "Completely unacceptable service. I demand a refund immediately.", "score": -0.90, "context": "customer_support", "source": "seed"},

    # Social Media
    {"text": "This is literally the best thing ever!! Love it so much!", "score": 0.90, "context": "social_media", "source": "seed"},
    {"text": "meh, it's okay I guess", "score": -0.05, "context": "social_media", "source": "seed"},
    {"text": "Can't believe this is still a thing in 2024, total scam", "score": -0.75, "context": "social_media", "source": "seed"},

    # Financial
    {"text": "Q3 revenue grew 18% year-over-year, outperforming analyst expectations.", "score": 0.70, "context": "financial_report", "source": "seed"},
    {"text": "Revenue remained flat at $2.3B, in line with guidance.", "score": 0.02, "context": "financial_report", "source": "seed"},
    {"text": "The company reported a $400M loss, citing supply chain disruptions.", "score": -0.45, "context": "financial_report", "source": "seed"},
]


def seed():
    from dotenv import load_dotenv
    load_dotenv()

    from app.services.rag_service import RAGService
    rag = RAGService()

    if not rag.is_connected():
        logger.error(
            "Cannot connect to Pinecone. Check PINECONE_API_KEY and PINECONE_INDEX_NAME in .env"
        )
        sys.exit(1)

    logger.info(f"Seeding {len(EXAMPLES)} examples into Pinecone...")
    success = 0
    for ex in EXAMPLES:
        example_id = f"seed_{uuid.uuid4().hex[:8]}"
        ok = rag.upsert_example(
            id=example_id,
            text=ex["text"],
            sentiment_score=ex["score"],
            context=ex.get("context"),
            source=ex.get("source", "seed"),
        )
        if ok:
            success += 1
            logger.info(f"  ✓ [{ex['context']}] {ex['text'][:60]}...")
        else:
            logger.warning(f"  ✗ Failed: {ex['text'][:60]}")

    logger.info(f"\nSeeding complete: {success}/{len(EXAMPLES)} examples uploaded.")


if __name__ == "__main__":
    seed()
