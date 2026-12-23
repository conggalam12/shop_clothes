"""Workflow nodes."""
import json
import logging
from functools import cached_property

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from app.agents.base import AgentSpec
from app.agents.order_agent import ORDER_AGENT
from app.agents.payment_agent import PAYMENT_AGENT
from app.agents.rag_agent import RAG_AGENT
from app.agents.response_agent import chitchat, merge
from app.agents.router_agent import route
from app.agents.shopping_agent import SHOPPING_AGENT
from app.config import get_settings
from app.database.connection import session_scope
from app.database.repositories import ShopError, conversation_orders
from app.graph.state import AgentState
from app.llm.factory import LLMUnavailableError, get_llm, invoke_llm, message_text
from app.services.orders import view_cart
from app.tools import SENSITIVE_TOOLS
from app.utils import utcnow, vnd

logger = logging.getLogger(__name__)

AGENTS: dict[str, AgentSpec] = {a.name: a for a in (SHOPPING_AGENT, RAG_AGENT, ORDER_AGENT, PAYMENT_AGENT)}
FALLBACK = "Xin lỗi, mình chưa xử lý được yêu cầu này. Bạn diễn đạt lại giúp mình, hoặc gọi hotline 1900 0000 (8h-21h) nhé."


def pending_calls(scratch: list[AnyMessage]) -> list[dict]:
    """Tool calls of the last AI message that have no result yet."""
    answered = set()
    for message in reversed(scratch):
        if isinstance(message, ToolMessage):
            answered.add(message.tool_call_id)
        elif isinstance(message, AIMessage):
            return [c for c in message.tool_calls if c["id"] not in answered]
        else:
            break
    return []


def _tool_message(call: dict, payload) -> ToolMessage:
    content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
    failed = isinstance(payload, dict) and "error" in payload
    return ToolMessage(content=content, tool_call_id=call["id"], name=call["name"], status="error" if failed else "success")


def _validation_text(exc: ValidationError) -> str:
    return "Tham số không hợp lệ: " + "; ".join(
        f"{'.'.join(map(str, e['loc']))}: {e['msg'].removeprefix('Value error, ')}" for e in exc.errors()
    )


class Nodes:
    """The LLM is created lazily, so the server still starts and reports a clear error when it is not configured."""

    def __init__(self, llm: BaseChatModel | None = None):
        self._injected = llm

    @cached_property
    def llm(self) -> BaseChatModel:
        return self._injected or get_llm()

    # ------------------------------------------------------------------ context
    @staticmethod
    def _history(state: AgentState) -> list[AnyMessage]:
        history = state["messages"][-get_settings().history_window:]
        while history and not isinstance(history[0], HumanMessage):
            history = history[1:]
        return history

    @staticmethod
    def _context(state: AgentState, conversation: str) -> str:
        """Snapshot of the real database state at the start of each agent, so the LLM need not rely on chat history."""
        with session_scope() as session:
            cart = view_cart(session, conversation)
            orders = [
                f"- {o.code}: {o.status}, {vnd(o.total)}"
                + (f", giao dịch gần nhất: {o.payments[-1].status}" if o.payments else "")
                for o in conversation_orders(session, conversation)[:5]
            ]
        items = [f"- item_id={i['item_id']}: {i['name']} ({i['color']}, {i['size']}) x{i['quantity']} = {vnd(i['line_total'])}"
                 for i in cart["items"]]
        if items:
            items.append(f"Tổng tạm tính {vnd(cart['total'])}. Thông tin còn thiếu: {', '.join(cart['missing']) or 'không'}")
        products = [f"- product_id={p['id']}: {p['name']}, {vnd(p['price'])}" for p in state.get("recent_products", [])]
        profile = [f"- {k}: {v}" for k, v in state.get("profile", {}).items()]
        sections = [
            ("HÔM NAY", [f"{utcnow():%d/%m/%Y}"]), ("THÔNG TIN KHÁCH", profile), ("SẢN PHẨM VỪA XEM", products),
            ("GIỎ HÀNG", items), ("ĐƠN HÀNG", orders),
        ]
        return "\n".join(f"{title}:\n" + ("\n".join(lines) or "(chưa có)") for title, lines in sections)

    # ------------------------------------------------------------------ router
    def router(self, state: AgentState) -> dict:
        decision = route(self.llm, self._history(state))
        logger.info("Router: %s", decision.routes or "chitchat")
        return {
            "query": decision.query, "queue": decision.routes, "active": None, "scratch": [], "steps": 0, "results": [],
            "cards": {}, "profile": {**state.get("profile", {}), **decision.profile},
        }

    @staticmethod
    def dispatch(state: AgentState) -> dict:
        """Take the next agent off the queue and give it an empty workspace."""
        queue = state["queue"]
        return {"active": queue[0] if queue else None, "queue": queue[1:], "scratch": [], "steps": 0}

    # ------------------------------------------------------------------ specialist agents
    def agent(self, spec: AgentSpec):
        def node(state: AgentState, config: RunnableConfig) -> dict:
            scratch = state["scratch"]
            if not scratch:
                context = self._context(state, config["configurable"]["thread_id"])
                if state["results"]:
                    context += "\nPHẦN ĐÃ ĐƯỢC TRẢ LỜI (không lặp lại):\n" + "\n".join(state["results"])
                if spec.extra_context:
                    try:
                        context += "\n" + spec.extra_context(state["query"])
                    except Exception:
                        logger.exception("Không truy xuất được tài liệu")
                        context += "\nTÀI LIỆU LIÊN QUAN:\n(hệ thống tài liệu đang gián đoạn)"
                scratch = [SystemMessage(spec.system_prompt(get_settings().store_name, context)), *self._history(state)]

            if state["steps"] >= get_settings().max_agent_steps:
                logger.warning("Agent %s vượt quá số bước cho phép", spec.name)
                return {"scratch": scratch, "results": [*state["results"], self._last_outcome(scratch) or FALLBACK]}
            try:
                reply = invoke_llm(self.llm.bind_tools(spec.tools), scratch)
            except LLMUnavailableError:
                # If an action already completed (order created...), the customer must be told even if the LLM just went down.
                outcome = self._last_outcome(scratch)
                if not outcome:
                    raise
                return {"scratch": scratch, "results": [*state["results"], outcome]}

            update = {"scratch": [*scratch, reply], "steps": state["steps"] + 1}
            if not reply.tool_calls:
                update["results"] = [*state["results"], message_text(reply) or self._last_outcome(scratch) or FALLBACK]
            return update

        return node

    @staticmethod
    def _last_outcome(scratch: list[AnyMessage]) -> str | None:
        for message in reversed(scratch):
            if isinstance(message, ToolMessage) and message.name in SENSITIVE_TOOLS:
                try:
                    return json.loads(message.content).get("message")
                except ValueError:
                    return None
        return None

    # ------------------------------------------------------------------ tool execution
    @staticmethod
    def _run_tool(state: AgentState, call: dict, config: RunnableConfig):
        tools = {t.name: t for t in AGENTS[state["active"]].tools}
        if call["name"] not in tools:
            return {"error": f"Không có tool {call['name']}"}
        try:
            return tools[call["name"]].invoke(call["args"], config)
        except ShopError as exc:
            return {"error": str(exc)}
        except ValidationError as exc:
            return {"error": _validation_text(exc)}
        except Exception:
            logger.exception("Tool %s lỗi", call["name"])
            return {"error": "Hệ thống đang gián đoạn, vui lòng thử lại sau"}

    def tools(self, state: AgentState, config: RunnableConfig) -> dict:
        scratch, cards = list(state["scratch"]), dict(state["cards"])
        recent = list(state.get("recent_products", []))
        for call in pending_calls(scratch):
            if call["name"] in SENSITIVE_TOOLS:
                continue  # handled by the approval node
            result = self._run_tool(state, call, config)
            scratch.append(_tool_message(call, result))
            if isinstance(result, dict) and call["name"] in ("search_products", "get_product_details"):
                found = result.get("products") or ([result] if "id" in result else [])
                shown = {p["id"]: p for p in [*cards.get("products", []), *found]}
                cards["products"] = list(shown.values())
                slim = [{"id": p["id"], "name": p["name"], "price": p["price"]} for p in found]
                ids = {p["id"] for p in slim}
                recent = (slim + [p for p in recent if p["id"] not in ids])[:15]
        return {"scratch": scratch, "cards": cards, "recent_products": recent}

    def approval(self, state: AgentState, config: RunnableConfig) -> Command:
        """Human-in-the-loop. On resume the node reruns from the top, so everything before interrupt() must be read-only."""
        active, scratch = state["active"], list(state["scratch"])
        call, *extra = pending_calls(scratch)
        for other in extra:
            scratch.append(_tool_message(other, {"error": "Mỗi lần chỉ xử lý một thao tác cần xác nhận"}))
        try:
            request = SENSITIVE_TOOLS[call["name"]](config["configurable"]["thread_id"], call["args"])
        except ShopError as exc:
            scratch.append(_tool_message(call, {"error": str(exc)}))
            return Command(goto=active, update={"scratch": scratch})
        except KeyError as exc:
            scratch.append(_tool_message(call, {"error": f"Thiếu tham số {exc}"}))
            return Command(goto=active, update={"scratch": scratch})

        decision = interrupt(request)

        if decision["type"] == "message":
            # The customer typed something else instead of clicking: nothing has run yet, reroute based on the new message.
            return Command(goto="router", update={"messages": [
                AIMessage(f"{request['message']}\n(Khách chưa xác nhận, thao tác chưa được thực hiện.)"),
                HumanMessage(decision["text"]),
            ]})
        if decision["type"] != "approve":
            scratch.append(_tool_message(call, {"error": "Khách đã chọn KHÔNG xác nhận. Thao tác chưa được thực hiện. "
                                                         "Hỏi khách muốn điều chỉnh gì."}))
            return Command(goto=active, update={"scratch": scratch})

        # The token belongs to the preview the customer actually saw, not the one just recomputed.
        approved = {**config, "configurable": {**config["configurable"], "approval": decision["token"]}}
        result = self._run_tool(state, call, approved)
        scratch.append(_tool_message(call, result))
        cards = dict(state["cards"])
        if isinstance(result, dict) and "payment" in result:
            cards["payment"] = result["payment"]
        return Command(goto=active, update={"scratch": scratch, "cards": cards})

    # ------------------------------------------------------------------ response
    def respond(self, state: AgentState, config: RunnableConfig) -> dict:
        results = state["results"]
        if not results:
            text = chitchat(self.llm, get_settings().store_name,
                            self._context(state, config["configurable"]["thread_id"]), self._history(state))
        elif len(results) == 1:
            text = results[0]
        else:
            text = merge(self.llm, state["query"], results)

        cards = dict(state["cards"])
        if products := cards.pop("products", None):
            # Prefer the products actually named in the reply.
            mentioned = [p for p in products if p["name"].lower() in text.lower()]
            cards["products"] = (mentioned or products)[:6]
        return {"messages": [AIMessage(text)], "cards": cards, "scratch": [], "active": None}


# --------------------------------------------------------------------------- conditional edges
def after_dispatch(state: AgentState) -> str:
    return state["active"] or "respond"


def after_agent(state: AgentState) -> str:
    calls = pending_calls(state["scratch"]) if len(state["scratch"]) else []
    if not calls:
        return "dispatch"
    return "approval" if all(c["name"] in SENSITIVE_TOOLS for c in calls) else "tools"


def after_tools(state: AgentState) -> str:
    return "approval" if pending_calls(state["scratch"]) else state["active"]
