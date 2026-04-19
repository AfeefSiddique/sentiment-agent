"""
Pytest test suite for the Sentiment Agent API.
Run: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app
from app.core.config import get_settings

settings = get_settings()
client = TestClient(app)
HEADERS = {settings.api_key_name: settings.api_key}


# ── Auth tests ─────────────────────────────────────────────────────────────

def test_missing_api_key_returns_403():
    resp = client.post("/api/v1/analyze", json={"text": "hello"})
    assert resp.status_code == 403


def test_wrong_api_key_returns_403():
    resp = client.post(
        "/api/v1/analyze",
        json={"text": "hello"},
        headers={settings.api_key_name: "wrong-key"},
    )
    assert resp.status_code == 403


# ── Health check ───────────────────────────────────────────────────────────

def test_health_returns_200():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "nlp_ready" in data


# ── Single analyze ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected_positive", [
    ("I absolutely love this product!", True),
    ("This is the worst experience ever.", False),
])
def test_analyze_polarity(text, expected_positive):
    resp = client.post(
        "/api/v1/analyze",
        json={"text": text, "include_metadata": False},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    score = data["result"]["score"]
    if expected_positive:
        assert score > 0, f"Expected positive score for: {text}"
    else:
        assert score < 0, f"Expected negative score for: {text}"


def test_analyze_returns_label_and_tone():
    resp = client.post(
        "/api/v1/analyze",
        json={"text": "Great product, very happy!"},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["label"] in [
        "Very Positive", "Positive", "Neutral",
        "Negative", "Very Negative", "Uncertain"
    ]
    assert isinstance(result["tone"], str)
    assert len(result["tone"]) > 0


def test_analyze_with_context():
    resp = client.post(
        "/api/v1/analyze",
        json={"text": "Love it! Best product!", "context": "product_review"},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["context_used"] == "product_review"


def test_analyze_includes_rule_traces_when_requested():
    resp = client.post(
        "/api/v1/analyze",
        json={"text": "Decent product.", "include_metadata": True},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["rule_traces"] is not None
    assert isinstance(result["rule_traces"], list)


def test_analyze_excludes_metadata_when_not_requested():
    resp = client.post(
        "/api/v1/analyze",
        json={"text": "Decent product.", "include_metadata": False},
        headers=HEADERS,
    )
    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["rule_traces"] is None
    assert result["rag_contexts"] is None


def test_blank_text_returns_422():
    resp = client.post(
        "/api/v1/analyze",
        json={"text": "   "},
        headers=HEADERS,
    )
    assert resp.status_code == 422


def test_text_too_long_returns_422():
    resp = client.post(
        "/api/v1/analyze",
        json={"text": "a" * 5001},
        headers=HEADERS,
    )
    assert resp.status_code == 422


# ── Batch analyze ──────────────────────────────────────────────────────────

def test_batch_analyze():
    resp = client.post(
        "/api/v1/analyze/batch",
        json={
            "items": [
                {"text": "I love this!"},
                {"text": "I hate this!"},
                {"text": "It is okay."},
            ]
        },
        headers=HEADERS,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 3
    assert len(data["results"]) == 3


# ── Rule Engine unit tests ─────────────────────────────────────────────────

def test_rule_engine_positive_score():
    from app.services.rule_engine import RuleEngine
    engine = RuleEngine()
    label, score, tone, traces = engine.apply(0.8, 0.9, "Amazing product!")
    assert label == "Very Positive"
    assert score > 0
    assert tone == "enthusiastic"


def test_rule_engine_negative_score():
    from app.services.rule_engine import RuleEngine
    engine = RuleEngine()
    label, score, tone, traces = engine.apply(-0.8, 0.9, "Terrible product!")
    assert label == "Very Negative"
    assert score < 0


def test_rule_engine_low_confidence_uncertain():
    from app.services.rule_engine import RuleEngine
    engine = RuleEngine()
    label, score, tone, traces = engine.apply(0.5, 0.20, "Some text")
    assert label == "Uncertain"


def test_rule_engine_sarcasm_override():
    from app.services.rule_engine import RuleEngine
    engine = RuleEngine()
    label, score, tone, traces = engine.apply(0.5, 0.9, "Oh great, another broken product")
    # Sarcasm should invert polarity → negative
    assert score < 0


# ── NLP Pipeline unit tests ────────────────────────────────────────────────

def test_nlp_pipeline_returns_score_in_range():
    from app.services.nlp_pipeline import NLPPipeline
    nlp = NLPPipeline()
    score, confidence, features = nlp.analyze("This is a test sentence.")
    assert -1.0 <= score <= 1.0
    assert 0.0 <= confidence <= 1.0
    assert "vader" in features


def test_nlp_pipeline_positive_text():
    from app.services.nlp_pipeline import NLPPipeline
    nlp = NLPPipeline()
    score, _, _ = nlp.analyze("Wonderful, fantastic, outstanding!")
    assert score > 0


def test_nlp_pipeline_negative_text():
    from app.services.nlp_pipeline import NLPPipeline
    nlp = NLPPipeline()
    score, _, _ = nlp.analyze("Horrible, terrible, disgusting!")
    assert score < 0


# ── Rules endpoint ─────────────────────────────────────────────────────────

def test_list_rules_returns_list():
    resp = client.get("/api/v1/rules", headers=HEADERS)
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data, list)
    assert len(data) > 0
