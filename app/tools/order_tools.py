"""Cart and order tools."""
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.database import repositories as repo
from app.database.connection import session_scope
from app.schemas.order import CheckoutInfo
from app.services import orders
from app.tools.approval import conversation_id, require_approval


def _public(quote: dict) -> dict:
    return {k: v for k, v in quote.items() if k != "fingerprint"}


@tool
def view_cart(config: RunnableConfig) -> dict:
    """View the cart and draft invoice: items (with item_id), discounts, shipping fee, total and missing details."""
    with session_scope() as session:
        return _public(orders.view_cart(session, conversation_id(config)))


@tool
def add_to_cart(product_id: int, config: RunnableConfig, color: str | None = None, size: str | None = None,
                quantity: int = 1) -> dict:
    """Add a product to the cart once the customer has clearly chosen color and size. Checks stock automatically."""
    with session_scope() as session:
        return _public(orders.add_item(session, conversation_id(config), product_id, color, size, quantity))


@tool
def update_cart_item(item_id: int, config: RunnableConfig, quantity: int | None = None, color: str | None = None,
                     size: str | None = None) -> dict:
    """Change the quantity, color or size of a cart line (item_id comes from view_cart). quantity=0 removes the line."""
    with session_scope() as session:
        return _public(orders.update_item(session, conversation_id(config), item_id, quantity, color, size))


@tool
def set_checkout_info(config: RunnableConfig, recipient_name: str | None = None, phone: str | None = None,
                      address_line: str | None = None, province: str | None = None,
                      shipping_method: str | None = None, note: str | None = None) -> dict:
    """Save the delivery details the customer just provided. Only pass what the customer said, never fill in anything yourself.
    shipping_method: standard | express | same_day."""
    info = CheckoutInfo(recipient_name=recipient_name, phone=phone, address_line=address_line, province=province,
                        shipping_method=shipping_method, note=note)
    with session_scope() as session:
        return _public(orders.set_checkout_info(session, conversation_id(config), info))


@tool
def apply_coupon(config: RunnableConfig, code: str | None = None) -> dict:
    """Apply a coupon code to the cart. Leave code empty to remove the coupon."""
    with session_scope() as session:
        return _public(orders.apply_coupon(session, conversation_id(config), code))


@tool
def list_shipping_methods() -> list[dict]:
    """Available shipping methods with their current fees and free-shipping thresholds."""
    with session_scope() as session:
        return repo.list_shipping_methods(session)


@tool
def place_order(config: RunnableConfig) -> dict:
    """Create the order and invoice from the current cart. The system automatically shows the invoice for the customer to confirm first."""
    fingerprint = require_approval(config)
    with session_scope() as session:
        order = orders.place_order(session, conversation_id(config), fingerprint)
        return {"message": f"Đã tạo đơn {order.code}. Bạn muốn thanh toán bằng chuyển khoản, ví điện tử hay thẻ quốc tế?",
                "order": orders.order_summary(order)}


def prepare_place_order(conversation: str, args: dict) -> dict:
    with session_scope() as session:
        preview = orders.checkout_preview(session, conversation)
    return {
        "action": "place_order", "title": "Xác nhận đặt hàng", "token": preview["fingerprint"],
        "message": "Bạn kiểm tra lại hoá đơn tạm tính và bấm **Xác nhận** để tạo đơn nhé. Nếu cần sửa, cứ nhắn cho mình.",
        "preview": _public(preview),
    }


@tool
def get_order_status(order_code: str, config: RunnableConfig, phone: str | None = None) -> dict:
    """Look up an order, its payment and shipment. Orders not placed in this conversation require the recipient's phone number."""
    with session_scope() as session:
        order = repo.find_order(session, order_code, conversation_id(config), CheckoutInfo(phone=phone).phone)
        return orders.order_summary(order)


@tool
def list_my_orders(config: RunnableConfig) -> dict:
    """List the orders the customer placed in this conversation."""
    with session_scope() as session:
        return {"orders": [orders.order_summary(o) for o in repo.conversation_orders(session, conversation_id(config))]}


def _cancel_token(code: str, restore_cart: bool) -> str:
    return f"cancel:{code}:{restore_cart}"


@tool
def cancel_order(order_code: str, config: RunnableConfig, restore_cart: bool = False) -> dict:
    """Cancel an order that has NOT been paid. Use restore_cart=true to put the items back in the cart when the customer wants to edit the order.
    The system automatically asks the customer to confirm."""
    require_approval(config, _cancel_token(order_code.strip().upper(), restore_cart))
    with session_scope() as session:
        order = orders.cancel_order(session, conversation_id(config), order_code, restore_cart)
        suffix = " Sản phẩm đã được đưa lại vào giỏ hàng." if restore_cart else ""
        return {"message": f"Đã huỷ đơn {order.code}.{suffix}"}


def prepare_cancel_order(conversation: str, args: dict) -> dict:
    restore = bool(args.get("restore_cart", False))
    with session_scope() as session:
        order = orders.cancellable_order(session, conversation, args["order_code"])
        summary = orders.order_summary(order)
    return {
        "action": "cancel_order", "title": f"Xác nhận huỷ đơn {summary['code']}",
        "token": _cancel_token(summary["code"], restore),
        "message": f"Bạn có chắc muốn huỷ đơn **{summary['code']}** không?"
                   + (" Sản phẩm sẽ được đưa lại vào giỏ để bạn chỉnh sửa." if restore else ""),
        "preview": {k: summary[k] for k in ("code", "items", "subtotal", "coupon_discount", "shipping_fee", "total")},
    }
