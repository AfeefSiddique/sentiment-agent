from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict, Any
from enum import Enum


class SentimentLabel(str, Enum):
    VERY_POSITIVE = "Very Positive"
    POSITIVE = "Positive"
    NEUTRAL = "Neutral"
    NEGATIVE = "Negative"
    VERY_NEGATIVE = "Very Negative"
    UNCERTAIN = "Uncertain"


class AnalyzeRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to analyze for sentiment",
        examples=["I absolutely love this product, it exceeded my expectations!"]
    )
    context: Optional[str] = Field(
        default=None,
        description="Domain context key (e.g. 'product_review', 'customer_support')",
        examples=["product_review"]
    )
    language: Optional[str] = Field(
        default="en",
        description="ISO language code",
        examples=["en"]
    )
    include_metadata: bool = Field(
        default=True,
        description="Include RAG context snippets and rule trace in response"
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text must not be blank or whitespace only")
        return v.strip()


class BatchAnalyzeRequest(BaseModel):
    items: List[AnalyzeRequest] = Field(
        ...,
        min_length=1,
        max_length=32,
        description="List of texts to analyze (max 32)"
    )


class RuleTrace(BaseModel):
    rule_id: str
    description: str
    applied: bool
    adjustment: Optional[float] = None
    override: Optional[str] = None


class RAGContext(BaseModel):
    snippet: str
    source: str
    score: float


class SentimentResult(BaseModel):
    label: SentimentLabel
    score: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Sentiment score from -1.0 (very negative) to 1.0 (very positive)"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence in the prediction"
    )
    tone: str = Field(
        ...,
        description="Descriptive tone label (e.g. 'enthusiastic', 'frustrated')"
    )
    context_used: Optional[str] = None
    rule_traces: Optional[List[RuleTrace]] = None
    rag_contexts: Optional[List[RAGContext]] = None
    processing_time_ms: Optional[float] = None


class AnalyzeResponse(BaseModel):
    success: bool = True
    text_preview: str = Field(description="First 120 chars of input text")
    result: SentimentResult
    model_version: str = "1.0.0"


class BatchAnalyzeResponse(BaseModel):
    success: bool = True
    total: int
    results: List[AnalyzeResponse]
    processing_time_ms: float


class RuleUpdateRequest(BaseModel):
    threshold_value: Optional[float] = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        description="New threshold value for this rule"
    )
    enabled: Optional[bool] = Field(
        default=None,
        description="Enable or disable this rule"
    )
    keyword_boost: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=0.5,
        description="New keyword boost value"
    )


class RuleResponse(BaseModel):
    rule_id: str
    description: str
    context: Optional[str] = None
    enabled: bool
    config: Dict[str, Any]


class HealthResponse(BaseModel):
    status: str
    version: str
    pinecone_connected: bool
    rules_loaded: bool
    nlp_ready: bool
