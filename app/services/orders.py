"""Cart and order business logic.

Every figure (prices, discounts, shipping fees, totals) is computed here; the LLM never does the math.
Consistent lock order to avoid deadlocks: cart / order -> payment -> inventory (by id) -> coupon.
"""
import hashlib
import json
import secrets
from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import (
    Address, Cart, CartItem, Coupon, Customer, Inventory, Invoice, Order, OrderItem, Payment, ShippingMethod,
)
from app.database.repositories import (
    ShopError, active_promotions, available_stock, best_discount, find_order, get_conversation, resolve_variant,
    variant_prices,
)
from app.schemas.order import CheckoutInfo
from app.utils import utcnow, vnd

CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # without the easily confused I, O, 0, 1
MAX_QUANTITY = 50
REQUIRED_FIELDS = {
    "recipient_name": "tên người nhận", "phone": "số điện thoại", "address_line": "địa chỉ", "province": "tỉnh/thành phố",
}


def new_code(prefix: str) -> str:
    return f"{prefix}{utcnow():%y%m%d}-{''.join(secrets.choice(CODE_ALPHABET) for _ in range(6))}"


# --------------------------------------------------------------------------- cart
def get_cart(session: Session, conversation_id: str, *, lock: bool = False) -> Cart:
    stmt = select(Cart).where(Cart.conversation_id == conversation_id, Cart.status == "active")
    cart = session.scalar(stmt.with_for_update() if lock else stmt)
    if cart is None:
        get_conversation(session, conversation_id)
        cart = Cart(conversation_id=conversation_id, status="active")
        session.add(cart)
        session.flush()
    return cart


def _check_quantity(session: Session, variant_id: int, quantity: int) -> None:
    if not 1 <= quantity <= MAX_QUANTITY:
        raise ShopError(f"Số lượng phải từ 1 đến {MAX_QUANTITY}")
    available = available_stock(session, [variant_id]).get(variant_id, 0)
    if available < quantity:
        raise ShopError("Sản phẩm này đã hết hàng" if available <= 0 else f"Chỉ còn {available} sản phẩm trong kho")


def add_item(session: Session, conversation_id: str, product_id: int, color: str | None, size: str | None,
             quantity: int = 1) -> dict:
    cart = get_cart(session, conversation_id, lock=True)
    variant = resolve_variant(session, product_id, color, size)
    item = next((i for i in cart.items if i.variant_id == variant.id), None)
    new_quantity = quantity + (item.quantity if item else 0)
    if quantity < 1:
        raise ShopError("Số lượng phải lớn hơn 0")
    _check_quantity(session, variant.id, new_quantity)
    if item:
        item.quantity = new_quantity
    else:
        cart.items.append(CartItem(variant=variant, quantity=quantity))
    session.flush()
    return quote(session, cart)


def update_item(session: Session, conversation_id: str, item_id: int, quantity: int | None = None,
                color: str | None = None, size: str | None = None) -> dict:
    """Change the quantity / color / size of a cart line. quantity = 0 means remove it."""
    cart = get_cart(session, conversation_id, lock=True)
    item = next((i for i in cart.items if i.id == item_id), None)
    if item is None:
        raise ShopError(f"Không có dòng {item_id} trong giỏ hàng")
    if quantity == 0:
        cart.items.remove(item)
        session.flush()
        return quote(session, cart)

    target = item.variant
    if color or size:
        target = resolve_variant(session, target.product_id, color or target.color, size or target.size)
    new_quantity = item.quantity if quantity is None else quantity
    duplicate = next((i for i in cart.items if i.variant_id == target.id and i.id != item.id), None)
    if duplicate:
        new_quantity += duplicate.quantity
    _check_quantity(session, target.id, new_quantity)
    if duplicate:
        cart.items.remove(duplicate)
        session.flush()
    item.variant, item.quantity = target, new_quantity
    session.flush()
    return quote(session, cart)


def set_checkout_info(session: Session, conversation_id: str, info: CheckoutInfo) -> dict:
    cart = get_cart(session, conversation_id, lock=True)
    values = info.model_dump(exclude_none=True)
    if code := values.pop("shipping_method", None):
        cart.shipping_method = session.scalar(
            select(ShippingMethod).where(ShippingMethod.code == code, ShippingMethod.is_active)
        )
    for field, value in values.items():
        setattr(cart, field, value.strip())
    session.flush()
    return quote(session, cart)


def _coupon_discount(coupon: Coupon | None, subtotal: int) -> int:
    """Discount amount, or a ShopError explaining why the coupon cannot be used."""
    now = utcnow()
    if coupon is None or not coupon.is_active or coupon.starts_at > now:
        raise ShopError("Mã giảm giá không tồn tại")
    if coupon.ends_at <= now:
        raise ShopError(f"Mã {coupon.code} đã hết hạn")
    if coupon.usage_limit is not None and coupon.used_count >= coupon.usage_limit:
        raise ShopError(f"Mã {coupon.code} đã hết lượt sử dụng")
    if subtotal < coupon.min_order:
        raise ShopError(f"Mã {coupon.code} yêu cầu đơn từ {vnd(coupon.min_order)}, giỏ hiện có {vnd(subtotal)}")
    if coupon.discount_type == "percent":
        discount = subtotal * coupon.discount_value // 100
        if coupon.max_discount is not None:
            discount = min(discount, coupon.max_discount)
    else:
        discount = coupon.discount_value
    return min(discount, subtotal)


def apply_coupon(session: Session, conversation_id: str, code: str | None) -> dict:
    cart = get_cart(session, conversation_id, lock=True)
    if not code:
        cart.coupon_code = None
        return quote(session, cart)
    if not cart.items:
        raise ShopError("Giỏ hàng đang trống, hãy thêm sản phẩm trước khi dùng mã")
    code = code.strip().upper()
    _coupon_discount(session.scalar(select(Coupon).where(Coupon.code == code)), quote(session, cart)["subtotal"])
    cart.coupon_code = code
    return quote(session, cart)


def quote(session: Session, cart: Cart) -> dict:
    """Draft invoice based on current prices and stock.

    `missing`: details the customer has not provided. `problems`: reasons the order cannot be placed yet.
    `fingerprint`: hash of everything the customer sees; an order is created only if it matches the approved version.
"""
    promotions = active_promotions(session)
    stock = available_stock(session, [i.variant_id for i in cart.items])
    items, problems = [], []
    for item in cart.items:
        variant, product = item.variant, item.variant.product
        list_price, unit_price = variant_prices(variant, product, best_discount(product, promotions))
        available = stock.get(variant.id, 0)
        label = f"{product.name} ({variant.color}, size {variant.size})"
        if not product.is_active:
            problems.append(f"{label} đã ngừng bán")
        elif available < item.quantity:
            problems.append(f"{label} chỉ còn {available} sản phẩm")
        items.append({
            "item_id": item.id, "product_id": product.id, "variant_id": variant.id, "name": product.name,
            "color": variant.color, "size": variant.size, "quantity": item.quantity, "list_price": list_price,
            "unit_price": unit_price, "line_total": unit_price * item.quantity,
        })
    subtotal = sum(i["line_total"] for i in items)

    discount = 0
    if cart.coupon_code and items:
        try:
            discount = _coupon_discount(
                session.scalar(select(Coupon).where(Coupon.code == cart.coupon_code)), subtotal
            )
        except ShopError as exc:
            problems.append(str(exc))

    method = cart.shipping_method or session.scalar(select(ShippingMethod).where(ShippingMethod.code == "standard"))
    if method.provinces and cart.province and cart.province not in method.provinces:
        problems.append(f"{method.name} không áp dụng tại {cart.province}")
    goods = subtotal - discount
    free = method.free_from is not None and goods >= method.free_from
    fee = 0 if free or not items else method.fee

    result = {
        "items": items, "subtotal": subtotal, "coupon_code": cart.coupon_code, "coupon_discount": discount,
        "shipping_method": method.name, "shipping_days": f"{method.min_days}-{method.max_days} ngày",
        "shipping_fee": fee, "total": goods + fee,
        "recipient": {f: getattr(cart, f) for f in REQUIRED_FIELDS} | {"note": cart.note},
        "missing": [label for field, label in REQUIRED_FIELDS.items() if not getattr(cart, field)],
        "problems": problems,
    }
    result["fingerprint"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return result


def view_cart(session: Session, conversation_id: str) -> dict:
    return quote(session, get_cart(session, conversation_id))


def checkout_preview(session: Session, conversation_id: str) -> dict:
    """Draft invoice ready for the customer to confirm; raises an error if any requirement is not met."""
    preview = view_cart(session, conversation_id)
    if not preview["items"]:
        raise ShopError("Giỏ hàng đang trống")
    if preview["problems"]:
        raise ShopError("Chưa thể đặt hàng: " + "; ".join(preview["problems"]))
    if preview["missing"]:
        raise ShopError("Còn thiếu thông tin: " + ", ".join(preview["missing"]))
    return preview


# --------------------------------------------------------------------------- placing / cancelling orders
def _lock_inventory(session: Session, variant_ids: list[int]) -> dict[int, list[Inventory]]:
    rows: dict[int, list[Inventory]] = {}
    for row in session.scalars(
        select(Inventory).where(Inventory.variant_id.in_(variant_ids)).order_by(Inventory.id)
        .with_for_update().execution_options(populate_existing=True)
    ):
        rows.setdefault(row.variant_id, []).append(row)
    return rows


def _allocate(rows: list[Inventory], quantity: int) -> dict[str, int]:
    """Reserve stock, preferring a single warehouse with enough stock to avoid split shipments."""
    ordered = sorted(rows, key=lambda r: -(r.quantity - r.reserved))
    allocations = {}
    for row in ordered:
        take = min(quantity, row.quantity - row.reserved)
        if take > 0:
            row.reserved += take
            allocations[row.warehouse] = take
            quantity -= take
    if quantity:
        raise ShopError("Sản phẩm vừa hết hàng, vui lòng kiểm tra lại giỏ hàng")
    return allocations


def place_order(session: Session, conversation_id: str, fingerprint: str) -> Order:
    """Create the order + invoice and reserve stock in one transaction, exactly as the customer approved."""
    cart = get_cart(session, conversation_id, lock=True)
    stock = _lock_inventory(session, [i.variant_id for i in cart.items])
    if cart.coupon_code:
        session.scalar(select(Coupon).where(Coupon.code == cart.coupon_code).with_for_update()
                       .execution_options(populate_existing=True))
    preview = checkout_preview(session, conversation_id)
    if preview["fingerprint"] != fingerprint:
        raise ShopError("Giá, tồn kho hoặc thông tin đơn đã thay đổi so với bản đã xác nhận. Cần xem và xác nhận lại.")

    conversation = get_conversation(session, conversation_id)
    if conversation.customer_id is None:
        customer = Customer(full_name=cart.recipient_name, phone=cart.phone, is_guest=True)
        session.add(customer)
        session.flush()
        conversation.customer_id = customer.id
    recipient = {"recipient_name": cart.recipient_name, "phone": cart.phone,
                 "address_line": cart.address_line, "province": cart.province}
    if not session.scalar(select(Address.id).filter_by(customer_id=conversation.customer_id, **recipient).limit(1)):
        session.add(Address(customer_id=conversation.customer_id, is_default=False, **recipient))

    coupon = session.scalar(select(Coupon).where(Coupon.code == cart.coupon_code)) if cart.coupon_code else None
    method = cart.shipping_method or session.scalar(select(ShippingMethod).where(ShippingMethod.code == "standard"))
    order = Order(
        code=new_code("DH"), customer_id=conversation.customer_id, conversation_id=conversation_id,
        status="awaiting_payment", **recipient, note=cart.note, subtotal=preview["subtotal"],
        coupon_id=coupon.id if coupon else None, coupon_discount=preview["coupon_discount"],
        shipping_method=method, shipping_fee=preview["shipping_fee"], total=preview["total"],
        expires_at=utcnow() + timedelta(minutes=get_settings().order_payment_ttl_minutes),
        items=[
            OrderItem(
                variant_id=i["variant_id"], product_name=i["name"], color=i["color"], size=i["size"],
                list_price=i["list_price"], unit_price=i["unit_price"], quantity=i["quantity"],
                line_total=i["line_total"], allocations=_allocate(stock[i["variant_id"]], i["quantity"]),
            )
            for i in preview["items"]
        ],
        invoice=Invoice(invoice_number=new_code("HD"), amount=preview["total"], status="unpaid", issued_at=utcnow()),
    )
    session.add(order)
    if coupon:
        coupon.used_count += 1
    cart.status = "ordered"
    session.flush()
    return order


def settle_stock(session: Session, order: Order, *, sold: bool) -> None:
    """End the reservation: deduct the stock if sold, otherwise release it."""
    stock = _lock_inventory(session, [i.variant_id for i in order.items])
    for item in order.items:
        for row in stock.get(item.variant_id, []):
            held = (item.allocations or {}).get(row.warehouse, 0)
            row.reserved -= held
            if sold:
                row.quantity -= held
        item.allocations = None


def release_order(session: Session, order: Order) -> None:
    """Cancel an unpaid order: release stock, return the coupon use, void the invoice and pending transactions."""
    for payment in session.scalars(
        select(Payment).where(Payment.order_id == order.id, Payment.status == "Pending").with_for_update()
    ):
        payment.status = "Cancelled"
        payment.failure_reason = "Đơn hàng đã bị huỷ"
    settle_stock(session, order, sold=False)
    if order.coupon_id:
        coupon = session.get(Coupon, order.coupon_id, with_for_update=True, populate_existing=True)
        coupon.used_count = max(0, coupon.used_count - 1)
    order.status = "cancelled"
    if order.invoice:
        order.invoice.status = "void"
    session.flush()


def cancellable_order(session: Session, conversation_id: str, code: str, *, lock: bool = False) -> Order:
    order = find_order(session, code, conversation_id, lock=lock)
    if order.status != "awaiting_payment":
        raise ShopError(f"Đơn {order.code} đang ở trạng thái '{order.status}', không thể tự huỷ. Vui lòng liên hệ hotline.")
    return order


def cancel_order(session: Session, conversation_id: str, code: str, restore_cart: bool = False) -> Order:
    # The cart is locked before the order, following the global lock order.
    cart = get_cart(session, conversation_id, lock=True) if restore_cart else None
    order = cancellable_order(session, conversation_id, code, lock=True)
    release_order(session, order)
    if cart is not None:
        in_cart = {i.variant_id: i for i in cart.items}
        for item in order.items:
            if item.variant_id in in_cart:
                in_cart[item.variant_id].quantity += item.quantity
            else:
                cart.items.append(CartItem(variant=item.variant, quantity=item.quantity))
        for field in (*REQUIRED_FIELDS, "note", "shipping_method_id"):
            if getattr(cart, field) is None:
                setattr(cart, field, getattr(order, field))
        if cart.coupon_code is None and order.coupon:
            cart.coupon_code = order.coupon.code
    session.flush()
    return order


def expire_orders(session: Session) -> int:
    """Cancel orders past their payment deadline. Safe with multiple workers (SKIP LOCKED)."""
    expired = session.scalars(
        select(Order).where(Order.status == "awaiting_payment", Order.expires_at < utcnow())
        .order_by(Order.id).limit(100).with_for_update(skip_locked=True)
    ).all()
    for order in expired:
        release_order(session, order)
    return len(expired)


def order_summary(order: Order) -> dict:
    payment = order.payments[-1] if order.payments else None
    return {
        "code": order.code, "status": order.status, "created_at": order.created_at.isoformat(timespec="minutes"),
        "items": [
            {"name": i.product_name, "color": i.color, "size": i.size, "quantity": i.quantity,
             "unit_price": i.unit_price, "line_total": i.line_total} for i in order.items
        ],
        "subtotal": order.subtotal, "coupon_discount": order.coupon_discount, "shipping_fee": order.shipping_fee,
        "total": order.total, "recipient_name": order.recipient_name, "address": f"{order.address_line}, {order.province}",
        "invoice_number": order.invoice.invoice_number if order.invoice else None,
        "payment_deadline": order.expires_at.isoformat(timespec="minutes")
        if order.status == "awaiting_payment" and order.expires_at else None,
        "payment_status": payment.status if payment else "chưa tạo giao dịch",
        "shipment": {
            "tracking_code": order.shipment.tracking_code, "carrier": order.shipment.carrier,
            "status": order.shipment.status, "estimated_delivery": order.shipment.estimated_delivery.date().isoformat(),
        } if order.shipment else None,
    }
