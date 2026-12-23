"""The single place where the system creates LLMs.

Agents only use LangChain's `BaseChatModel` interface (`invoke`, `bind_tools`), so changing provider or
switching API <-> Ollama only means changing environment variables, without touching LangGraph.
"""
import logging
import re

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable

from app.llm.config import LLMSettings, get_llm_settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Base error of the LLM layer."""


class LLMConfigError(LLMError):
    """Missing API key, wrong mode/provider, or model not pulled into Ollama."""


class LLMUnavailableError(LLMError):
    """The API or Ollama is not responding."""


def _openai(cfg: LLMSettings, model: str, common: dict) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    if not cfg.openai_api_key:
        raise LLMConfigError("Thiếu OPENAI_API_KEY trong .env")
    # OpenAI recommends the Responses API for tool calling; compatible servers (vLLM...) use Chat Completions.
    return ChatOpenAI(
        model=model, api_key=cfg.openai_api_key, base_url=cfg.openai_base_url, max_tokens=cfg.llm_max_tokens,
        use_responses_api=cfg.openai_base_url is None, **common,
    )


def _gemini(cfg: LLMSettings, model: str, common: dict) -> BaseChatModel:
    from langchain_google_genai import ChatGoogleGenerativeAI

    if not cfg.google_api_key:
        raise LLMConfigError("Thiếu GOOGLE_API_KEY trong .env")
    return ChatGoogleGenerativeAI(
        model=model, google_api_key=cfg.google_api_key, max_output_tokens=cfg.llm_max_tokens, **common
    )


def _anthropic(cfg: LLMSettings, model: str, common: dict) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    if not cfg.anthropic_api_key:
        raise LLMConfigError("Thiếu ANTHROPIC_API_KEY trong .env")
    return ChatAnthropic(model=model, api_key=cfg.anthropic_api_key, max_tokens=cfg.llm_max_tokens, **common)


API_PROVIDERS = {
    "openai": (_openai, "openai_model"),
    "gemini": (_gemini, "gemini_model"),
    "anthropic": (_anthropic, "anthropic_model"),
}


def get_llm(mode: str | None = None, model_name: str | None = None) -> BaseChatModel:
    """Create the LLM for the selected mode.

    Args:
        mode: "api" (OpenAI / Gemini / Claude, per API_PROVIDER) or "ollama". Defaults to LLM_MODE.
        model_name: overrides the configured model name.

    Raises:
        LLMConfigError: the configuration is missing or invalid.
"""
    cfg = get_llm_settings()
    mode = (mode or cfg.llm_mode).lower()
    temperature = {} if cfg.llm_temperature is None else {"temperature": cfg.llm_temperature}

    if mode == "api":
        build, model_field = API_PROVIDERS[cfg.api_provider]
        common = {"timeout": cfg.llm_timeout, "max_retries": cfg.llm_max_retries, **temperature}
        return build(cfg, model_name or getattr(cfg, model_field), common)

    if mode == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_name or cfg.ollama_model, base_url=cfg.ollama_base_url, num_ctx=cfg.ollama_num_ctx,
            num_predict=cfg.llm_max_tokens, reasoning=cfg.ollama_reasoning,
            client_kwargs={"timeout": cfg.llm_timeout}, **temperature,
        )

    raise LLMConfigError(f"LLM mode không hợp lệ: {mode!r}. Chỉ hỗ trợ 'api' hoặc 'ollama'.")


def describe_llm() -> dict[str, str]:
    cfg = get_llm_settings()
    if cfg.llm_mode == "ollama":
        return {"mode": "ollama", "provider": "ollama", "model": cfg.ollama_model}
    return {"mode": "api", "provider": cfg.api_provider, "model": getattr(cfg, API_PROVIDERS[cfg.api_provider][1])}


def check_llm() -> None:
    """Check configuration and connectivity without spending tokens.

    Mode api: only checks that the API key is present and the client can be created. Mode ollama: calls /api/tags
    to verify that the server is running and the model has been pulled.
"""
    cfg = get_llm_settings()
    if cfg.llm_mode == "api":
        get_llm()
        return
    try:
        response = httpx.get(f"{cfg.ollama_base_url.rstrip('/')}/api/tags", timeout=5)
        response.raise_for_status()
        installed = {m["name"] for m in response.json().get("models", [])}
    except (httpx.HTTPError, ValueError) as exc:
        raise LLMUnavailableError(
            f"Không kết nối được Ollama tại {cfg.ollama_base_url}. Hãy chạy `ollama serve`."
        ) from exc
    wanted = cfg.ollama_model if ":" in cfg.ollama_model else f"{cfg.ollama_model}:latest"
    if wanted not in installed:
        raise LLMConfigError(f"Model {wanted} chưa có trong Ollama. Hãy chạy `ollama pull {cfg.ollama_model}`.")


def invoke_llm(llm: Runnable, messages: list[BaseMessage]) -> AIMessage:
    """Call the LLM and map every SDK-specific error to LLMUnavailableError."""
    try:
        return llm.invoke(messages)
    except LLMError:
        raise
    except Exception as exc:  # each SDK has its own exception hierarchy
        logger.exception("Lỗi khi gọi LLM")
        raise LLMUnavailableError(f"LLM không phản hồi ({type(exc).__name__})") from exc


def message_text(message: BaseMessage) -> str:
    """Text part of a message, without thinking blocks or the <think> tags of reasoning models."""
    content = message.content
    if not isinstance(content, str):
        content = "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or block.get("type") == "text"
        )
    return re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
