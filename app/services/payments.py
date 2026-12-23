"""Creates transactions and processes confirmations from the payment gateway.

RULE: an order only becomes "paid" in `apply_event`, and `apply_event` only accepts a GatewayEvent whose
signature was verified in gateways.py. No agent tool calls this function.
"""
import logging
import secrets
from datetime import timedelta
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import Message, Order, Payment, Shipment
from app.database.repositories import ShopError, find_order
from app.schemas.payment import METHOD_LABELS, GatewayEvent
from app.services.gateways import get_gateway
from app.services.orders import new_code, settle_stock
from app.utils import utcnow, vnd

logger = logging.getLogger(__name__)

EventResult = Literal["applied", "duplicate", "not_found", "amount_mismatch"]


def payable_order(session: Session, conversation_id: str, code: str, *, lock: bool = False) -> Order:
    order = find_order(session, code, conversation_id, lock=lock)
    if order.status == "cancelled" or (order.status == "awaiting_payment" and order.expires_at <= utcnow()):
        raise ShopError(f"Đơn {order.code} đã huỷ hoặc quá hạn thanh toán, vui lòng tạo đơn mới")
    if order.status != "awaiting_payment":
        raise ShopError(f"Đơn {order.code} đã được thanh toán")
    return order


def create_payment(session: Session, conversation_id: str, code: str, method: str, client_ip: str = "127.0.0.1") -> Payment:
    """Create a Pending transaction. Calling again with the same method returns the pending one, not a duplicate."""
    order = payable_order(session, conversation_id, code, lock=True)
    gateway = get_gateway()
    pending = session.scalar(
        select(Payment).where(Payment.order_id == order.id, Payment.status == "Pending").with_for_update()
    )
    if pending and pending.method == method and pending.gateway == gateway.name:
        return pending
    if pending:
        pending.status, pending.failure_reason = "Cancelled", "Khách đổi phương thức thanh toán"
        session.flush()
    txn_ref = f"PAY{secrets.token_hex(10).upper()}"
    payment = Payment(
        order_id=order.id, txn_ref=txn_ref, gateway=gateway.name, method=method, amount=order.total, status="Pending",
        checkout_url=gateway.checkout_url(
            txn_ref=txn_ref, amount=order.total, method=method, description=f"Thanh toan don {order.code}",
            expires_at=order.expires_at, client_ip=client_ip,
        ),
    )
    session.add(payment)
    session.flush()
    return payment


def _notify(session: Session, order: Order, payment: Payment, content: str) -> None:
    if order.conversation_id:
        session.add(Message(
            conversation_id=order.conversation_id, role="assistant", content=content,
            payload={"payment_result": {"order_code": order.code, "status": payment.status}},
        ))


def apply_event(session: Session, event: GatewayEvent) -> EventResult:
    """Apply a result from the payment gateway. Idempotent: repeated notifications are processed only once."""
    order_id = session.scalar(select(Payment.order_id).where(Payment.txn_ref == event.txn_ref))
    if order_id is None:
        return "not_found"
    order = session.get(Order, order_id, with_for_update=True)
    payment = session.scalar(select(Payment).where(Payment.txn_ref == event.txn_ref).with_for_update())

    if payment.amount != event.amount:
        logger.error("Sai số tiền ở giao dịch %s: cần %s, nhận %s", event.txn_ref, payment.amount, event.amount)
        return "amount_mismatch"
    if payment.status == "Success" or (event.status != "Success" and payment.status != "Pending"):
        return "duplicate"

    payment.status = event.status
    payment.gateway_txn_id = event.gateway_txn_id
    payment.failure_reason = event.reason
    if event.status != "Success":
        verb = "đã bị huỷ" if event.status == "Cancelled" else "không thành công"
        _notify(session, order, payment, f"Giao dịch cho đơn **{order.code}** {verb}. Bạn có thể yêu cầu tạo lại "
                                         "liên kết hoặc đổi phương thức thanh toán khi đơn còn hạn.")
        return "applied"

    payment.confirmed_at = utcnow()
    if order.status != "awaiting_payment":
        # Money arrived after the order was cancelled or already paid by another transaction: refund it, do not ship.
        payment.needs_refund = True
        if order.status == "cancelled":
            order.status = "refund_pending"
        logger.warning("Giao dịch %s cần hoàn tiền (đơn %s: %s)", event.txn_ref, order.code, order.status)
        _notify(session, order, payment, f"Đã nhận {vnd(payment.amount)} cho đơn **{order.code}**, nhưng đơn này đã huỷ "
                                         "hoặc đã được thanh toán trước đó. Cửa hàng sẽ hoàn lại khoản tiền này.")
        return "applied"

    for other in order.payments:
        if other.id != payment.id and other.status == "Pending":
            other.status = "Cancelled"
    settle_stock(session, order, sold=True)
    order.status = "paid"
    order.invoice.status, order.invoice.paid_at = "paid", payment.confirmed_at
    order.shipment = Shipment(
        tracking_code=new_code("VD"), carrier="Giao Hàng Việt", status="preparing",
        estimated_delivery=utcnow() + timedelta(days=order.shipping_method.max_days + 1),
    )
    _notify(session, order, payment, f"Thanh toán thành công {vnd(payment.amount)} cho đơn **{order.code}** qua "
                                     f"{METHOD_LABELS[payment.method].lower()}. Mã vận đơn: **{order.shipment.tracking_code}**. "
                                     "Cửa hàng đang chuẩn bị hàng, cảm ơn bạn!")
    return "applied"
