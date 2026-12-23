"""Bridge between the API and the workflow: runs chat turns, handles confirmations, stores the history."""
import uuid

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.database.connection import conversation_lock, session_scope
from app.database.models import Conversation, Message
from app.database.repositories import get_conversation
from app.utils import norm

# Only unambiguous agreement. Anything else (such as "ok but change to size L") goes back to the router.
CONFIRM_PHRASES = {
    "xac nhan", "dong y", "toi xac nhan", "toi dong y", "minh dong y", "minh xac nhan", "em dong y", "ok", "oke",
    "okay", "ok xac nhan", "ok dong y", "xac nhan dat hang", "xac nhan thanh toan", "dung roi", "yes",
}


class ConversationBusy(Exception):
    """The conversation is processing another request."""


class StaleConfirmation(Exception):
    """The confirmation request is no longer valid."""


def _public(request: dict | None, interrupt_id: str | None = None) -> dict | None:
    if request is None:
        return None
    return {"id": interrupt_id, **{k: request[k] for k in ("action", "title", "message", "preview")}}


class ChatService:
    def __init__(self, graph: CompiledStateGraph):
        self.graph = graph

    @staticmethod
    def start() -> str:
        conversation_id = uuid.uuid4().hex
        with session_scope() as session:
            session.add(Conversation(id=conversation_id))
        return conversation_id

    @staticmethod
    def _config(conversation_id: str, client_ip: str) -> dict:
        return {"configurable": {"thread_id": conversation_id, "client_ip": client_ip}, "recursion_limit": 80}

    def _pending(self, config: dict):
        interrupts = self.graph.get_state(config).interrupts
        return interrupts[0] if interrupts else None

    def pending_confirmation(self, conversation_id: str) -> dict | None:
        pending = self._pending(self._config(conversation_id, ""))
        return _public(pending.value, pending.id) if pending else None

    def send(self, conversation_id: str, text: str, client_ip: str = "127.0.0.1") -> dict:
        config = self._config(conversation_id, client_ip)
        with session_scope() as session:
            get_conversation(session, conversation_id)
        with conversation_lock(conversation_id) as acquired:
            if not acquired:
                raise ConversationBusy
            self._save(conversation_id, "user", text)
            pending = self._pending(config)
            if pending is None:
                payload = {"messages": [HumanMessage(text)]}
            elif norm(text) in CONFIRM_PHRASES:
                payload = Command(resume={"type": "approve", "token": pending.value["token"]})
            else:
                payload = Command(resume={"type": "message", "text": text})
            return self._run(conversation_id, payload, config)

    def confirm(self, conversation_id: str, confirmation_id: str, approved: bool, client_ip: str = "127.0.0.1") -> dict:
        config = self._config(conversation_id, client_ip)
        with session_scope() as session:
            get_conversation(session, conversation_id)
        with conversation_lock(conversation_id) as acquired:
            if not acquired:
                raise ConversationBusy
            pending = self._pending(config)
            if pending is None or pending.id != confirmation_id:
                raise StaleConfirmation
            self._save(conversation_id, "user", "Xác nhận" if approved else "Không xác nhận")
            decision = {"type": "approve", "token": pending.value["token"]} if approved else {"type": "reject"}
            return self._run(conversation_id, Command(resume=decision), config)

    def _run(self, conversation_id: str, payload, config: dict) -> dict:
        state = self.graph.invoke(payload, config)
        pending = self._pending(config)
        if pending:
            confirmation = _public(pending.value, pending.id)
            result = {"reply": pending.value["message"], "confirmation": confirmation, "products": [], "payment": None}
        else:
            cards = state.get("cards", {})
            result = {"reply": state["messages"][-1].text, "confirmation": None,
                      "products": cards.get("products", []), "payment": cards.get("payment")}
        extras = {k: v for k, v in result.items() if k != "reply" and v}
        result["message_id"] = self._save(conversation_id, "assistant", result["reply"], extras or None)
        return result

    @staticmethod
    def _save(conversation_id: str, role: str, content: str, payload: dict | None = None) -> int:
        with session_scope() as session:
            message = Message(conversation_id=conversation_id, role=role, content=content, payload=payload)
            session.add(message)
            session.flush()
            return message.id
