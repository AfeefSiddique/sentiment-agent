# Sentiment Analysis AI Agent
## FastAPI + RAG + NSL + Pinecone + Rule Engine

### Project Structure
```
sentiment-agent/
├── app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── api/
│   │   └── routes.py            # API route definitions
│   ├── core/
│   │   ├── config.py            # Settings & env vars
│   │   └── security.py         # API key auth
│   ├── services/
│   │   ├── sentiment_service.py # Orchestrator
│   │   ├── nlp_pipeline.py      # NSL tokenize/normalize/feature
│   │   ├── rag_service.py       # RAG + Pinecone retrieval
│   │   └── rule_engine.py       # Rule-based tone control
│   └── models/
│       └── schemas.py           # Pydantic request/response models
├── rules/
│   └── sentiment_rules.yaml     # Editable tone + threshold rules
├── scripts/
│   └── seed_pinecone.py         # One-time vector index seeding
├── tests/
│   └── test_sentiment.py        # Pytest test suite
├── .env.example
├── requirements.txt
└── README.md
```

### Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Copy and fill env vars
cp .env.example .env

# 3. Seed Pinecone index with example contexts
python scripts/seed_pinecone.py

# 4. Run the API
uvicorn app.main:app --reload --port 8000

# 5. Test
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{"text": "I love this product, it works great!", "context": "product_review"}'
```

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/analyze` | Analyze sentiment of text |
| POST | `/api/v1/analyze/batch` | Batch analyze multiple texts |
| GET | `/api/v1/rules` | List active sentiment rules |
| PUT | `/api/v1/rules/{rule_id}` | Update a rule threshold |
| GET | `/health` | Health check |

### Rule Configuration
Edit `rules/sentiment_rules.yaml` to control tone thresholds, label overrides, and context-specific rules — no code changes needed.
