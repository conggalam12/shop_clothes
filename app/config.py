"""General application settings (database, RAG, payments). LLM settings live in app/llm/config.py."""
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = ROOT_DIR / "data" / "documents"
DEFAULT_STORAGE = Path.home() / ".ai_shopping_agent"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    app_env: Literal["development", "production"] = "development"
    store_name: str = "Mộc Fashion"
    public_base_url: str = "http://localhost:8000"

    # Database
    database_url: str = "postgresql+psycopg://shop:shop@localhost:5432/shopping_agent"

    # RAG
    chroma_path: Path = DEFAULT_STORAGE / "chroma"
    chroma_host: str | None = None  # set this to use a Chroma server instead of embedded mode
    chroma_port: int = 8001
    embedding_provider: Literal["fastembed", "huggingface", "ollama"] = "fastembed"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_cache: Path = DEFAULT_STORAGE / "models"
    reranker_model: str | None = None  # e.g. BAAI/bge-reranker-v2-m3-int8
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 5

    # Agent
    history_window: int = 16  # number of most recent messages passed to the LLM
    max_agent_steps: int = 8  # maximum LLM calls per agent in one turn

    # Orders & payments
    order_payment_ttl_minutes: int = 60
    payment_gateway: Literal["mock", "vnpay"] = "mock"
    payment_webhook_secret: str = Field(default_factory=lambda: secrets.token_hex(32))
    vnpay_tmn_code: str | None = None
    vnpay_hash_secret: str | None = None
    vnpay_url: str = "https://sandbox.vnpayment.vn/paymentv2/vpcpay.html"

    @model_validator(mode="after")
    def _check_payment(self):
        # The sandbox page lets anyone "pay" without real money, so it must never be enabled in production.
        if self.app_env == "production" and self.payment_gateway == "mock":
            raise ValueError("PAYMENT_GATEWAY=mock không được dùng khi APP_ENV=production")
        if self.payment_gateway == "vnpay" and not (self.vnpay_tmn_code and self.vnpay_hash_secret):
            raise ValueError("PAYMENT_GATEWAY=vnpay cần VNPAY_TMN_CODE và VNPAY_HASH_SECRET")
        return self

    @property
    def psycopg_url(self) -> str:
        """Plain psycopg URL, used by LangGraph's PostgresSaver."""
        return self.database_url.replace("postgresql+psycopg://", "postgresql://", 1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
