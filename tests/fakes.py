"""Scripted fake LLM with the same BaseChatModel interface as a real one."""
import json
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult


def routes(*names: str, query: str = "câu hỏi", **profile: str) -> str:
    return json.dumps({"routes": list(names) or ["chitchat"], "query": query, "profile": profile}, ensure_ascii=False)


def call(*tools: tuple[str, dict]) -> AIMessage:
    import uuid
    return AIMessage("", tool_calls=[{"name": n, "args": a, "id": uuid.uuid4().hex} for n, a in tools])


class ScriptedLLM(BaseChatModel):
    script: list[Any] = []
    calls: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def play(self, *steps) -> None:
        """Each step is text, an AIMessage, an exception, or a function that takes messages and returns one of those."""
        self.script.extend(steps)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        assert self.script, "LLM bị gọi nhiều hơn kịch bản"
        step = self.script.pop(0)
        if callable(step) and not isinstance(step, AIMessage):
            step = step(messages)
        if isinstance(step, Exception):
            raise step
        message = step if isinstance(step, AIMessage) else AIMessage(step)
        return ChatResult(generations=[ChatGeneration(message=message)])
