"""Payment tools. No tool can mark an order as paid: that only happens when a valid webhook arrives."""
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.database import repositories as repo
from app.database.connection import session_scope
from app.schemas.payment import METHOD_LABELS, PaymentMethod
from app.services import payments
from app.tools.approval import conversation_id, require_approval
from app.utils import vnd


def _token(code: str, method: str, amount: int) -> str:
    return f"pay:{code}:{method}:{amount}"


@tool
def create_payment(order_code: str, method: PaymentMethod, config: RunnableConfig) -> dict:
    """Create a payment link for an order awaiting payment. method: bank_transfer (chuyển khoản), e_wallet (ví điện tử),
    card (thẻ quốc tế). The system automatically asks the customer to confirm first."""
    conversation = conversation_id(config)
    with session_scope() as session:
        order = payments.payable_order(session, conversation, order_code)
        require_approval(config, _token(order.code, method, order.total))
        payment = payments.create_payment(session, conversation, order.code, method,
                                          config["configurable"].get("client_ip", "127.0.0.1"))
        return {
            "message": f"Đã tạo yêu cầu thanh toán {vnd(payment.amount)} cho đơn {order.code}. "
                       "Bấm nút thanh toán bên dưới để hoàn tất trên cổng thanh toán.",
            "payment": {
                "order_code": order.code, "amount": payment.amount, "method": METHOD_LABELS[method],
                "status": payment.status, "checkout_url": payment.checkout_url,
                "expires_at": order.expires_at.isoformat(timespec="minutes"),
            },
        }


def prepare_create_payment(conversation: str, args: dict) -> dict:
    method = args["method"]
    if method not in METHOD_LABELS:
        raise repo.ShopError("Phương thức không hợp lệ. Hỗ trợ: " + ", ".join(METHOD_LABELS.values()))
    with session_scope() as session:
        order = payments.payable_order(session, conversation, args["order_code"])
        code, total = order.code, order.total
    return {
        "action": "create_payment", "title": "Xác nhận thanh toán", "token": _token(code, method, total),
        "message": f"Tạo yêu cầu thanh toán **{vnd(total)}** cho đơn **{code}** bằng **{METHOD_LABELS[method].lower()}** nhé?",
        "preview": {"code": code, "method": METHOD_LABELS[method], "total": total},
    }


@tool
def check_payment_status(order_code: str, config: RunnableConfig) -> dict:
    """Latest transaction status of the order: Pending, Success, Failed or Cancelled, as confirmed by the payment gateway."""
    with session_scope() as session:
        order = repo.find_order(session, order_code, conversation_id(config))
        return {
            "order_code": order.code, "order_status": order.status, "total": order.total,
            "transactions": [
                {"status": p.status, "method": METHOD_LABELS[p.method], "amount": p.amount,
                 "failure_reason": p.failure_reason, "needs_refund": p.needs_refund}
                for p in reversed(order.payments)
            ],
            **({} if order.payments else {"note": "Chưa tạo giao dịch nào cho đơn này"}),
        }
