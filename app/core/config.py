from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    # ── API Auth
    api_key: str = Field(default="dev-key-change-me", env="API_KEY")
    api_key_name: str = Field(default="X-API-Key", env="API_KEY_NAME")

    # ── Pinecone
    pinecone_api_key: str = Field(default="", env="PINECONE_API_KEY")
    pinecone_environment: str = Field(default="us-east-1-aws", env="PINECONE_ENVIRONMENT")
    pinecone_index_name: str = Field(default="sentiment-context", env="PINECONE_INDEX_NAME")

    # ── Embeddings
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        env="EMBEDDING_MODEL"
    )
    embedding_dimension: int = Field(default=384, env="EMBEDDING_DIMENSION")

    # ── Optional LLM
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    llm_model: str = Field(default="gpt-3.5-turbo", env="LLM_MODEL")

    # ── App
    app_env: str = Field(default="development", env="APP_ENV")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    max_batch_size: int = Field(default=32, env="MAX_BATCH_SIZE")
    rules_file: str = Field(default="rules/sentiment_rules.yaml", env="RULES_FILE")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def rules_path(self) -> Path:
        return Path(self.rules_file)

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
