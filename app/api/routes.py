"""REST API: conversations, products, payment webhooks and health checks."""
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import select

from app.config import get_settings
from app.database import repositories as repo
from app.database.connection import ping, session_scope
from app.database.models import Message
from app.llm.factory import LLMError, check_llm, describe_llm
from app.schemas.product import ProductCard, ProductSearchParams
from app.services import payments
from app.services.chat import ChatService
from app.services.gateways import InvalidWebhook, MockGateway, VNPayGateway, get_gateway
from app.services.orders import view_cart

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


class ChatRequest(BaseModel):
    conversation_id: str
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ConfirmRequest(BaseModel):
    conversation_id: str
    confirmation_id: str
    approved: bool


class ChatResponse(BaseModel):
    message_id: int
    reply: str
    products: list[ProductCard | dict] = Field(default_factory=list)
    confirmation: dict | None = None
    payment: dict | None = None


def chat_service(request: Request) -> ChatService:
    return request.app.state.chat


Chat = Annotated[ChatService, Depends(chat_service)]


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "127.0.0.1"


# --------------------------------------------------------------------------- conversations
# The conversation ID is a random server-generated UUID that acts as an access key; keep it out of logs and shared URLs.
@router.post("/conversations", status_code=201)
def create_conversation(chat: Chat) -> dict:
    return {"conversation_id": chat.start()}


@router.post("/chat")
def send_message(body: ChatRequest, chat: Chat, request: Request) -> ChatResponse:
    return ChatResponse(**chat.send(body.conversation_id, body.message, _client_ip(request)))


@router.post("/chat/confirm")
def confirm(body: ConfirmRequest, chat: Chat, request: Request) -> ChatResponse:
    """The customer clicks Confirm / Decline on the confirmation card (human-in-the-loop)."""
    return ChatResponse(**chat.confirm(body.conversation_id, body.confirmation_id, body.approved, _client_ip(request)))


@router.get("/conversations/{conversation_id}/messages")
def list_messages(conversation_id: str, chat: Chat, after: int = 0) -> dict:
    """Conversation history; the UI also polls this endpoint to receive payment notifications."""
    with session_scope() as session:
        repo.get_conversation(session, conversation_id)
        rows = session.scalars(
            select(Message).where(Message.conversation_id == conversation_id, Message.id > after).order_by(Message.id)
        )
        messages = [{"id": m.id, "role": m.role, "content": m.content, "payload": m.payload,
                     "created_at": m.created_at} for m in rows]
    pending = chat.pending_confirmation(conversation_id)
    return {"messages": messages, "pending_confirmation_id": pending["id"] if pending else None}


@router.get("/conversations/{conversation_id}/cart")
def get_cart(conversation_id: str) -> dict:
    with session_scope() as session:
        return {k: v for k, v in view_cart(session, conversation_id).items() if k != "fingerprint"}


# --------------------------------------------------------------------------- products
@router.get("/products")
def search_products(params: Annotated[ProductSearchParams, Depends()]) -> list[ProductCard]:
    with session_scope() as session:
        return [ProductCard(**p) for p in repo.search_products(session, params)]


@router.get("/products/{product_id}")
def product_detail(product_id: int) -> dict:
    with session_scope() as session:
        return repo.product_detail(session, product_id)


# --------------------------------------------------------------------------- payment webhooks
def apply_signed_mock_event(body: bytes, signature: str | None) -> str:
    gateway = get_gateway()
    if not isinstance(gateway, MockGateway):
        raise HTTPException(404)
    try:
        event = gateway.parse_webhook(body, signature)
    except InvalidWebhook as exc:
        logger.warning("Webhook bị từ chối: %s", exc)
        raise HTTPException(400, "Webhook không hợp lệ") from exc
    with session_scope() as session:
        return payments.apply_event(session, event)


async def _raw_body(request: Request) -> bytes:
    return await request.body()


@router.post("/payments/webhook/mock")
def mock_webhook(request: Request, body: Annotated[bytes, Depends(_raw_body)]) -> dict:
    return {"result": apply_signed_mock_event(body, request.headers.get("X-Signature"))}


@router.get("/payments/webhook/vnpay")
def vnpay_ipn(request: Request) -> dict:
    """VNPay IPN; response codes follow the VNPay documentation."""
    gateway = get_gateway()
    if not isinstance(gateway, VNPayGateway):
        raise HTTPException(404)
    try:
        event = gateway.parse_webhook(request.query_params)
    except InvalidWebhook:
        return {"RspCode": "97", "Message": "Invalid signature"}
    try:
        with session_scope() as session:
            result = payments.apply_event(session, event)
    except Exception:
        logger.exception("Lỗi xử lý IPN")
        return {"RspCode": "99", "Message": "Unknown error"}  # VNPay will retry
    code, message = {
        "applied": ("00", "Confirm Success"), "duplicate": ("02", "Order already confirmed"),
        "not_found": ("01", "Order not found"), "amount_mismatch": ("04", "Invalid amount"),
    }[result]
    return {"RspCode": code, "Message": message}


# --------------------------------------------------------------------------- system
@router.get("/health")
def health() -> dict:
    status = {"database": "ok", "llm": "ok", "vector_store": "ok"}
    try:
        ping()
    except Exception as exc:
        status["database"] = type(exc).__name__
    try:
        check_llm()
    except LLMError as exc:
        status["llm"] = str(exc)
    try:
        from app.rag.retriever import get_collection

        if not get_collection().count():
            status["vector_store"] = "trống, cần chạy: python -m app.rag.pipeline ingest"
    except Exception as exc:
        status["vector_store"] = type(exc).__name__
    healthy = all(v == "ok" for v in status.values())
    return {"healthy": healthy, "components": status, "llm": describe_llm(), "payment_gateway": get_settings().payment_gateway}
