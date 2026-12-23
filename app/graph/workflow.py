"""Assembles the LangGraph workflow.

    START -> router -> dispatch -> shopping | rag | order | payment -> (tools | approval) -> ... -> dispatch
                          |                                                                            |
                          +------------------------- queue empty --------------------------------> respond -> END
"""
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings
from app.graph.nodes import AGENTS, Nodes, after_agent, after_dispatch, after_tools
from app.graph.state import AgentState


def build_workflow(checkpointer: BaseCheckpointSaver, llm: BaseChatModel | None = None) -> CompiledStateGraph:
    nodes = Nodes(llm)
    names = list(AGENTS)
    graph = StateGraph(AgentState)
    graph.add_node("router", nodes.router)
    graph.add_node("dispatch", nodes.dispatch)
    graph.add_node("tools", nodes.tools)
    graph.add_node("approval", nodes.approval, destinations=(*names, "router"))
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "router")
    graph.add_edge("router", "dispatch")
    graph.add_conditional_edges("dispatch", after_dispatch, [*names, "respond"])
    for name, spec in AGENTS.items():
        graph.add_node(name, nodes.agent(spec))
        graph.add_conditional_edges(name, after_agent, ["tools", "approval", "dispatch"])
    graph.add_conditional_edges("tools", after_tools, [*names, "approval"])
    graph.add_edge("respond", END)
    return graph.compile(checkpointer=checkpointer)


def open_checkpoint_pool() -> ConnectionPool:
    return ConnectionPool(
        get_settings().psycopg_url, min_size=1, max_size=10, open=True,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )


def postgres_checkpointer(pool: ConnectionPool) -> PostgresSaver:
    saver = PostgresSaver(pool)
    saver.setup()
    return saver
