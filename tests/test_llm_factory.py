import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.llm import factory
from app.llm.config import LLMSettings


@pytest.fixture
def configure(monkeypatch):
    def apply(**values):
        base = {"openai_api_key": None, "google_api_key": None, "anthropic_api_key": None}
        cfg = LLMSettings(_env_file=None, **{**base, **values})
        monkeypatch.setattr(factory, "get_llm_settings", lambda: cfg)
    return apply


@tool
def dummy(x: int) -> int:
    """Test tool."""
    return x


@pytest.mark.parametrize("values, model", [
    ({"llm_mode": "api", "api_provider": "openai", "openai_api_key": "k"}, "gpt-6-luna"),
    ({"llm_mode": "api", "api_provider": "gemini", "google_api_key": "k"}, "gemini-3.8-flash"),
    ({"llm_mode": "api", "api_provider": "anthropic", "anthropic_api_key": "k"}, "claude-sonnet-5-6"),
    ({"llm_mode": "ollama"}, "qwen3:8b"),
])
def test_same_interface_for_every_provider(configure, values, model):
    configure(**values)
    llm = factory.get_llm()
    assert isinstance(llm, BaseChatModel)
    assert model in (getattr(llm, "model", None) or llm.model_name)
    assert llm.bind_tools([dummy])
    assert factory.describe_llm()["model"] == model


def test_mode_and_model_can_be_overridden(configure):
    configure(llm_mode="api", openai_api_key="k")
    assert factory.get_llm("ollama", "llama3.1:8b").model == "llama3.1:8b"


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_missing_api_key(configure, provider):
    configure(llm_mode="api", api_provider=provider)
    with pytest.raises(factory.LLMConfigError, match="API_KEY"):
        factory.get_llm()


def test_invalid_mode(configure):
    configure()
    with pytest.raises(factory.LLMConfigError, match="mode"):
        factory.get_llm("cloud")


def test_ollama_health(configure, monkeypatch):
    configure(llm_mode="ollama", ollama_model="qwen3:8b")

    def refuse(*a, **k):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(httpx, "get", refuse)
    with pytest.raises(factory.LLMUnavailableError, match="ollama serve"):
        factory.check_llm()

    def tags(names):
        return lambda url, timeout: httpx.Response(
            200, json={"models": [{"name": n} for n in names]}, request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", tags(["gemma3:4b"]))
    with pytest.raises(factory.LLMConfigError, match="ollama pull qwen3:8b"):
        factory.check_llm()
    monkeypatch.setattr(httpx, "get", tags(["qwen3:8b"]))
    factory.check_llm()


def test_sdk_errors_are_normalised(llm):
    llm.play(ConnectionError("down"))
    with pytest.raises(factory.LLMUnavailableError):
        factory.invoke_llm(llm, [("user", "hi")])


def test_message_text_drops_reasoning():
    blocks = [{"type": "thinking", "thinking": "bí mật"}, {"type": "text", "text": "Chào"}]
    assert factory.message_text(AIMessage(blocks)) == "Chào"
    assert factory.message_text(AIMessage("<think>bí mật</think>\nChào")) == "Chào"
