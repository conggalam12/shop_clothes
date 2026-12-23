"""LLM settings read from environment variables / .env. The only place where providers and models are declared."""
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.config import ROOT_DIR


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    llm_mode: Literal["api", "ollama"] = "api"
    api_provider: Literal["openai", "gemini", "anthropic"] = "openai"

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"
    openai_base_url: str | None = None  # OpenAI-compatible server, e.g. vLLM on a GPU server

    google_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-sonnet-5-6"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    ollama_num_ctx: int = 16384
    ollama_reasoning: bool = False

    # When empty, the model's default is used. Many newer models reject this parameter.
    llm_temperature: float | None = None
    llm_max_tokens: int = 8192
    llm_timeout: float = 120
    llm_max_retries: int = 2


@lru_cache
def get_llm_settings() -> LLMSettings:
    return LLMSettings()
