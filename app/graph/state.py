"""Workflow state, checkpointed to PostgreSQL after every step."""
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # --- Memory that lasts for the whole conversation ---
    messages: Annotated[list[AnyMessage], add_messages]  # only messages the customer sees, no tool calls
    profile: dict[str, str]  # size, budget, style... shared by the customer
    recent_products: list[dict]  # to resolve "that one", "the second one"

    # --- Used within a single turn, reset by the router at the start of each turn ---
    query: str
    queue: list[str]  # agents still to run
    active: str | None  # agent currently running
    # Private conversation of the running agent (system, tool calls, tool results). Append-only, never edit earlier parts:
    # models with thinking require an unchanged prefix throughout the tool loop.
    scratch: list[AnyMessage]
    steps: int
    results: list[str]
    cards: dict  # data displayed alongside the reply: products, payment
