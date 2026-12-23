"""PostgreSQL schema (SQLAlchemy 2.0). Money is stored as integer VND."""
from datetime import datetime

from sqlalchemy import (
    BigInteger, Boolean, CheckConstraint, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint, func, text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    type_annotation_map = {datetime: DateTime(timezone=True), dict: JSONB, list: JSONB}


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(v) for v in values)})"


ORDER_STATUSES = (
    "awaiting_payment", "paid", "processing", "shipped", "delivered", "cancelled", "refund_pending",
)
PAYMENT_STATUSES = ("Pending", "Success", "Failed", "Cancelled")
PAYMENT_METHODS = ("bank_transfer", "e_wallet", "card")
SHIPMENT_STATUSES = ("preparing", "in_transit", "delivered", "returned")
GENDERS = ("nam", "nữ", "unisex")


# --------------------------------------------------------------------------- customers
class Customer(TimestampMixin, Base):
    __tablename__ = "customers"
    id: Mapped[int] = mapped_column(primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120))
    # Not unique: a guest must not be merged into an existing account just because the phone number matches.
    phone: Mapped[str] = mapped_column(String(20), index=True)
    email: Mapped[str | None] = mapped_column(String(160), unique=True)
    gender: Mapped[str | None] = mapped_column(String(10))
    is_guest: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))

    addresses: Mapped[list["Address"]] = relationship(back_populates="customer")


class Address(TimestampMixin, Base):
    __tablename__ = "addresses"
    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), index=True)
    recipient_name: Mapped[str] = mapped_column(String(120))
    phone: Mapped[str] = mapped_column(String(20))
    address_line: Mapped[str] = mapped_column(String(300))
    province: Mapped[str] = mapped_column(String(80))
    is_default: Mapped[bool] = mapped_column(Boolean, default=False)

    customer: Mapped[Customer] = relationship(back_populates="addresses")


# --------------------------------------------------------------------------- products
class Category(Base):
    __tablename__ = "categories"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True)
    description: Mapped[str] = mapped_column(Text)


class Brand(Base):
    __tablename__ = "brands"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(80), unique=True)
    slug: Mapped[str] = mapped_column(String(80), unique=True)
    description: Mapped[str] = mapped_column(Text)


class Product(TimestampMixin, Base):
    __tablename__ = "products"
    __table_args__ = (
        CheckConstraint("base_price > 0", name="ck_products_price"),
        CheckConstraint(_in("gender", GENDERS), name="ck_products_gender"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    category_id: Mapped[int] = mapped_column(ForeignKey("categories.id"), index=True)
    brand_id: Mapped[int] = mapped_column(ForeignKey("brands.id"), index=True)
    gender: Mapped[str] = mapped_column(String(10))
    material: Mapped[str] = mapped_column(String(80))
    style: Mapped[str] = mapped_column(String(80))
    occasion: Mapped[str] = mapped_column(String(80))
    description: Mapped[str] = mapped_column(Text)
    base_price: Mapped[int] = mapped_column(BigInteger, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=text("true"))
    search_text: Mapped[str] = mapped_column(Text)  # accent-free, used for keyword search

    category: Mapped[Category] = relationship(lazy="joined")
    brand: Mapped[Brand] = relationship(lazy="joined")
    variants: Mapped[list["ProductVariant"]] = relationship(back_populates="product", order_by="ProductVariant.id")
    images: Mapped[list["ProductImage"]] = relationship(order_by="ProductImage.position")
    reviews: Mapped[list["ProductReview"]] = relationship()


class ProductVariant(Base):
    __tablename__ = "product_variants"
    __table_args__ = (UniqueConstraint("product_id", "color", "size"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), index=True)
    sku: Mapped[str] = mapped_column(String(40), unique=True)
    color: Mapped[str] = mapped_column(String(40))
    color_norm: Mapped[str] = mapped_column(String(40), index=True)
    size: Mapped[str] = mapped_column(String(10), index=True)
    price_delta: Mapped[int] = mapped_column(BigInteger, default=0)

    product: Mapped[Product] = relationship(back_populates="variants")
    inventory: Mapped[list["Inventory"]] = relationship(back_populates="variant")


class Inventory(Base):
    """Stock per warehouse. available = quantity - reserved."""
    __tablename__ = "inventory"
    __table_args__ = (
        UniqueConstraint("variant_id", "warehouse"),
        CheckConstraint("reserved >= 0 AND quantity >= reserved", name="ck_inventory_reserved"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    variant_id: Mapped[int] = mapped_column(ForeignKey("product_variants.id", ondelete="CASCADE"), index=True)
    warehouse: Mapped[str] = mapped_column(String(40))
    quantity: Mapped[int] = mapped_column(Integer)
    reserved: Mapped[int] = mapped_column(Integer, default=0, server_default=text("0"))
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())

    variant: Mapped[ProductVariant] = relationship(back_populates="inventory")


class ProductImage(Base):
    __tablename__ = "product_images"
    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), index=True)
    url: Mapped[str] = mapped_column(String(300))
    alt_text: Mapped[str] = mapped_column(String(300))
    position: Mapped[int] = mapped_column(Integer, default=0)


class ProductReview(TimestampMixin, Base):
    __tablename__ = "product_reviews"
    __table_args__ = (
        UniqueConstraint("product_id", "customer_id"),
        CheckConstraint("rating BETWEEN 1 AND 5", name="ck_reviews_rating"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), index=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="CASCADE"), index=True)
    rating: Mapped[int] = mapped_column(Integer)
    comment: Mapped[str] = mapped_column(Text)


# --------------------------------------------------------------------------- promotions & shipping
class Promotion(Base):
    """Automatic discount. Scope: one product, one category, one brand, or the whole store (all three NULL)."""
    __tablename__ = "promotions"
    __table_args__ = (
        CheckConstraint("num_nonnulls(product_id, category_id, brand_id) <= 1", name="ck_promotions_scope"),
        CheckConstraint("discount_percent BETWEEN 1 AND 90", name="ck_promotions_percent"),
        CheckConstraint("ends_at > starts_at", name="ck_promotions_window"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(160))
    description: Mapped[str] = mapped_column(Text)
    discount_percent: Mapped[int] = mapped_column(Integer)
    product_id: Mapped[int | None] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"))
    category_id: Mapped[int | None] = mapped_column(ForeignKey("categories.id", ondelete="CASCADE"))
    brand_id: Mapped[int | None] = mapped_column(ForeignKey("brands.id", ondelete="CASCADE"))
    starts_at: Mapped[datetime]
    ends_at: Mapped[datetime]
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class Coupon(Base):
    __tablename__ = "coupons"
    __table_args__ = (
        CheckConstraint(_in("discount_type", ("percent", "fixed")), name="ck_coupons_type"),
        CheckConstraint("discount_value > 0", name="ck_coupons_value"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(30), unique=True)
    description: Mapped[str] = mapped_column(Text)
    discount_type: Mapped[str] = mapped_column(String(10))
    discount_value: Mapped[int] = mapped_column(BigInteger)
    max_discount: Mapped[int | None] = mapped_column(BigInteger)
    min_order: Mapped[int] = mapped_column(BigInteger, default=0)
    usage_limit: Mapped[int | None] = mapped_column(Integer)
    used_count: Mapped[int] = mapped_column(Integer, default=0)
    is_public: Mapped[bool] = mapped_column(Boolean, default=True)  # the agent only advertises public coupons
    starts_at: Mapped[datetime]
    ends_at: Mapped[datetime]
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


class ShippingMethod(Base):
    __tablename__ = "shipping_methods"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(30), unique=True)
    name: Mapped[str] = mapped_column(String(80))
    description: Mapped[str] = mapped_column(Text)
    fee: Mapped[int] = mapped_column(BigInteger)
    free_from: Mapped[int | None] = mapped_column(BigInteger)  # free once the goods total reaches this amount
    min_days: Mapped[int] = mapped_column(Integer)
    max_days: Mapped[int] = mapped_column(Integer)
    provinces: Mapped[list | None]  # NULL = nationwide
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)


# --------------------------------------------------------------------------- conversations & carts
class Conversation(TimestampMixin, Base):
    __tablename__ = "conversations"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # also the LangGraph thread_id
    customer_id: Mapped[int | None] = mapped_column(ForeignKey("customers.id"), index=True)


class Message(TimestampMixin, Base):
    __tablename__ = "messages"
    __table_args__ = (CheckConstraint(_in("role", ("user", "assistant", "system")), name="ck_messages_role"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(12))
    content: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict | None]  # product / payment / confirmation cards for the UI


class Cart(TimestampMixin, Base):
    """Cart plus the delivery details the customer has provided, before it becomes an order."""
    __tablename__ = "carts"
    __table_args__ = (
        CheckConstraint(_in("status", ("active", "ordered", "abandoned")), name="ck_carts_status"),
        Index("uq_carts_active", "conversation_id", unique=True, postgresql_where=text("status = 'active'")),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(12), default="active")
    coupon_code: Mapped[str | None] = mapped_column(String(30))
    shipping_method_id: Mapped[int | None] = mapped_column(ForeignKey("shipping_methods.id"))
    recipient_name: Mapped[str | None] = mapped_column(String(120))
    phone: Mapped[str | None] = mapped_column(String(20))
    address_line: Mapped[str | None] = mapped_column(String(300))
    province: Mapped[str | None] = mapped_column(String(80))
    note: Mapped[str | None] = mapped_column(Text)

    items: Mapped[list["CartItem"]] = relationship(
        back_populates="cart", cascade="all, delete-orphan", order_by="CartItem.id"
    )
    shipping_method: Mapped[ShippingMethod | None] = relationship()


class CartItem(Base):
    __tablename__ = "cart_items"
    __table_args__ = (
        UniqueConstraint("cart_id", "variant_id"),
        CheckConstraint("quantity > 0", name="ck_cart_items_quantity"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    cart_id: Mapped[int] = mapped_column(ForeignKey("carts.id", ondelete="CASCADE"), index=True)
    variant_id: Mapped[int] = mapped_column(ForeignKey("product_variants.id"))
    quantity: Mapped[int] = mapped_column(Integer)

    cart: Mapped[Cart] = relationship(back_populates="items")
    variant: Mapped[ProductVariant] = relationship(lazy="joined")


# --------------------------------------------------------------------------- orders
class Order(TimestampMixin, Base):
    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint(_in("status", ORDER_STATUSES), name="ck_orders_status"),
        CheckConstraint("total = subtotal - coupon_discount + shipping_fee", name="ck_orders_total"),
        CheckConstraint("total >= 0 AND coupon_discount >= 0 AND shipping_fee >= 0", name="ck_orders_amounts"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(30), unique=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    conversation_id: Mapped[str | None] = mapped_column(ForeignKey("conversations.id"), index=True)
    status: Mapped[str] = mapped_column(String(20), index=True)
    recipient_name: Mapped[str] = mapped_column(String(120))
    phone: Mapped[str] = mapped_column(String(20))
    address_line: Mapped[str] = mapped_column(String(300))
    province: Mapped[str] = mapped_column(String(80))
    note: Mapped[str | None] = mapped_column(Text)
    subtotal: Mapped[int] = mapped_column(BigInteger)  # automatic product promotions already deducted
    coupon_id: Mapped[int | None] = mapped_column(ForeignKey("coupons.id"))
    coupon_discount: Mapped[int] = mapped_column(BigInteger, default=0)
    shipping_method_id: Mapped[int] = mapped_column(ForeignKey("shipping_methods.id"))
    shipping_fee: Mapped[int] = mapped_column(BigInteger)
    total: Mapped[int] = mapped_column(BigInteger)
    expires_at: Mapped[datetime | None]  # payment deadline; past it the order is cancelled and its stock released

    items: Mapped[list["OrderItem"]] = relationship(back_populates="order", order_by="OrderItem.id")
    invoice: Mapped["Invoice | None"] = relationship(back_populates="order")
    payments: Mapped[list["Payment"]] = relationship(back_populates="order", order_by="Payment.id")
    shipment: Mapped["Shipment | None"] = relationship(back_populates="order")
    shipping_method: Mapped[ShippingMethod] = relationship()
    coupon: Mapped[Coupon | None] = relationship()


class OrderItem(Base):
    __tablename__ = "order_items"
    __table_args__ = (
        CheckConstraint("quantity > 0", name="ck_order_items_quantity"),
        CheckConstraint("line_total = unit_price * quantity", name="ck_order_items_total"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    variant_id: Mapped[int] = mapped_column(ForeignKey("product_variants.id"), index=True)
    # Snapshot taken at purchase time: invoices do not change when the product is edited.
    product_name: Mapped[str] = mapped_column(String(200))
    color: Mapped[str] = mapped_column(String(40))
    size: Mapped[str] = mapped_column(String(10))
    list_price: Mapped[int] = mapped_column(BigInteger)
    unit_price: Mapped[int] = mapped_column(BigInteger)
    quantity: Mapped[int] = mapped_column(Integer)
    line_total: Mapped[int] = mapped_column(BigInteger)
    allocations: Mapped[dict | None]  # {"warehouse": reserved quantity}, used to deduct / release stock in the right warehouse

    order: Mapped[Order] = relationship(back_populates="items")
    variant: Mapped[ProductVariant] = relationship()


class Invoice(Base):
    __tablename__ = "invoices"
    __table_args__ = (CheckConstraint(_in("status", ("unpaid", "paid", "void")), name="ck_invoices_status"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    invoice_number: Mapped[str] = mapped_column(String(30), unique=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), unique=True)
    amount: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(10))
    issued_at: Mapped[datetime]
    paid_at: Mapped[datetime | None]

    order: Mapped[Order] = relationship(back_populates="invoice")


class Payment(TimestampMixin, Base):
    __tablename__ = "payments"
    __table_args__ = (
        CheckConstraint(_in("status", PAYMENT_STATUSES), name="ck_payments_status"),
        CheckConstraint(_in("method", PAYMENT_METHODS), name="ck_payments_method"),
        # Each order has at most one pending transaction.
        Index("uq_payments_pending", "order_id", unique=True, postgresql_where=text("status = 'Pending'")),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), index=True)
    txn_ref: Mapped[str] = mapped_column(String(40), unique=True)  # the store's own transaction reference
    gateway: Mapped[str] = mapped_column(String(20))
    gateway_txn_id: Mapped[str | None] = mapped_column(String(80))
    method: Mapped[str] = mapped_column(String(20))
    amount: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(12), index=True)
    checkout_url: Mapped[str | None] = mapped_column(Text)
    failure_reason: Mapped[str | None] = mapped_column(String(200))
    needs_refund: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"))
    confirmed_at: Mapped[datetime | None]

    order: Mapped[Order] = relationship(back_populates="payments")


class Shipment(Base):
    __tablename__ = "shipments"
    __table_args__ = (CheckConstraint(_in("status", SHIPMENT_STATUSES), name="ck_shipments_status"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), unique=True)
    tracking_code: Mapped[str] = mapped_column(String(40), unique=True)
    carrier: Mapped[str] = mapped_column(String(60))
    status: Mapped[str] = mapped_column(String(20))
    shipped_at: Mapped[datetime | None]
    delivered_at: Mapped[datetime | None]
    estimated_delivery: Mapped[datetime]

    order: Mapped[Order] = relationship(back_populates="shipment")


# --------------------------------------------------------------------------- store knowledge (source for RAG)
class FAQ(Base):
    __tablename__ = "faqs"
    id: Mapped[int] = mapped_column(primary_key=True)
    topic: Mapped[str] = mapped_column(String(60), index=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)


class StorePolicy(Base):
    __tablename__ = "store_policies"
    id: Mapped[int] = mapped_column(primary_key=True)
    policy_type: Mapped[str] = mapped_column(String(40), unique=True)
    title: Mapped[str] = mapped_column(String(160))
    content: Mapped[str] = mapped_column(Text)  # Markdown
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now())
