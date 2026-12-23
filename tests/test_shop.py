"""Search, cart, orders and stock."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select

from app.database.connection import session_scope
from app.database.models import Conversation, Coupon, Customer, Inventory, Order, ProductVariant, Promotion
from app.database.repositories import ShopError, available_stock, find_order, product_detail, search_products
from app.schemas.order import CheckoutInfo
from app.schemas.product import ProductSearchParams
from app.services import orders
from app.utils import norm, utcnow

INFO = CheckoutInfo(recipient_name="Lan Anh", phone="0912345678", address_line="12 Lê Lợi, phường Bến Thành", province="hcm")


def fill_cart(conversation, variant, quantity=1, info=INFO):
    with session_scope() as s:
        orders.add_item(s, conversation, variant.product_id, variant.color, variant.size, quantity)
        return orders.set_checkout_info(s, conversation, info)


def place(conversation):
    with session_scope() as s:
        fingerprint = orders.checkout_preview(s, conversation)["fingerprint"]
    with session_scope() as s:
        return orders.place_order(s, conversation, fingerprint).code


def stock_of(variant):
    with session_scope() as s:
        return available_stock(s, [variant.id])[variant.id]


# ------------------------------------------------------------------ search
def test_filters_apply_to_same_variant():
    params = ProductSearchParams(category="ao so mi", color="den", size="m", max_price=600_000, limit=20)
    with session_scope() as s:
        for card in search_products(s, params):
            assert card["category"] == "Áo sơ mi" and card["price"] <= 600_000
            assert any(v["color"] == "Đen" and v["size"] == "M" and v["available"] > 0
                       for v in product_detail(s, card["id"])["variants"])


def test_unknown_category_lists_options():
    with session_scope() as s, pytest.raises(ShopError, match="Áo thun"):
        search_products(s, ProductSearchParams(category="tủ lạnh"))


def test_best_promotion_wins_without_stacking(make_variant):
    variant = make_variant(price=200_000)
    now = utcnow()
    with session_scope() as s:
        for percent in (60, 75):
            s.add(Promotion(name="t", description="t", discount_percent=percent, product_id=variant.product_id,
                            starts_at=now - timedelta(days=1), ends_at=now + timedelta(days=1), is_active=True))
        s.add(Promotion(name="cũ", description="t", discount_percent=90, product_id=variant.product_id,
                        starts_at=now - timedelta(days=9), ends_at=now - timedelta(days=1), is_active=True))
    with session_scope() as s:
        assert product_detail(s, variant.product_id)["price"] == 50_000


def test_norm():
    assert norm("  Áo Sơ-mi ĐEN ") == "ao so mi den"


# ------------------------------------------------------------------ cart
def test_ambiguous_variant_is_not_guessed(conversation):
    with session_scope() as s:
        product_id = s.scalar(select(ProductVariant.product_id).group_by(ProductVariant.product_id)
                              .having(func.count(func.distinct(ProductVariant.size)) > 1).limit(1))
        with pytest.raises(ShopError, match="Cần chọn rõ"):
            orders.add_item(s, conversation, product_id, None, None)


def test_cannot_exceed_stock_across_additions(conversation, make_variant):
    variant = make_variant(stock=(3,))
    fill_cart(conversation, variant, 2)
    with session_scope() as s, pytest.raises(ShopError, match="Chỉ còn 3"):
        orders.add_item(s, conversation, variant.product_id, "đen", "m", 2)


@pytest.mark.parametrize("quantity", [0, -1, 51])
def test_invalid_quantity(conversation, make_variant, quantity):
    variant = make_variant(stock=(100,))
    with session_scope() as s, pytest.raises(ShopError):
        orders.add_item(s, conversation, variant.product_id, None, None, quantity)


@pytest.mark.no_promotions
def test_quote_totals_and_coupon(conversation, make_variant):
    quote = fill_cart(conversation, make_variant(price=200_000), 2)
    assert (quote["subtotal"], quote["shipping_fee"], quote["total"]) == (400_000, 30_000, 430_000)
    assert quote["missing"] == [] and quote["recipient"]["province"] == "TP. Hồ Chí Minh"
    with session_scope() as s:
        quote = orders.apply_coupon(s, conversation, "chaoban10")
        assert (quote["coupon_discount"], quote["total"]) == (40_000, 390_000)
        for code, reason in {"GIAM50K": "yêu cầu đơn từ", "HETHAN20": "hết hạn", "HETLUOT": "hết lượt", "XXX": "không tồn tại"}.items():
            with pytest.raises(ShopError, match=reason):
                orders.apply_coupon(s, conversation, code)
        item_id = quote["items"][0]["item_id"]
        quote = orders.update_item(s, conversation, item_id, quantity=1)  # drops below the coupon's minimum order
        assert quote["coupon_discount"] == 0 and quote["problems"]


@pytest.mark.no_promotions
def test_free_shipping_threshold(conversation, make_variant):
    assert fill_cart(conversation, make_variant(price=500_000))["shipping_fee"] == 0


def test_same_day_only_in_supported_provinces(conversation, make_variant):
    info = INFO.model_copy(update={"province": "Huế", "shipping_method": "same_day"})
    assert "không áp dụng tại Huế" in fill_cart(conversation, make_variant(), info=info)["problems"][0]


def test_phone_validation():
    assert CheckoutInfo(phone="+84 912 345 678").phone == "0912345678"
    for bad in ("12345", "0112345678", "09123456789"):
        with pytest.raises(ValidationError):
            CheckoutInfo(phone=bad)


# ------------------------------------------------------------------ orders
def test_order_reserves_stock_and_cancel_restores(conversation, make_variant):
    variant = make_variant(price=400_000, stock=(2, 3))
    fill_cart(conversation, variant, 4)
    with session_scope() as s:
        orders.apply_coupon(s, conversation, "CHAOBAN10")
        used = s.scalar(select(Coupon.used_count).where(Coupon.code == "CHAOBAN10"))
    code = place(conversation)
    assert stock_of(variant) == 1
    with session_scope() as s:
        order = find_order(s, code, conversation)
        assert order.invoice.status == "unpaid" and order.invoice.amount == order.total
        assert sum(order.items[0].allocations.values()) == 4
        assert s.scalar(select(Coupon.used_count).where(Coupon.code == "CHAOBAN10")) == used + 1
        assert not orders.view_cart(s, conversation)["items"]
    with session_scope() as s:
        orders.cancel_order(s, conversation, code, restore_cart=True)
    assert stock_of(variant) == 5
    with session_scope() as s:
        cart = orders.view_cart(s, conversation)
        assert cart["items"][0]["quantity"] == 4 and not cart["missing"] and cart["coupon_code"] == "CHAOBAN10"
        assert s.scalar(select(Coupon.used_count).where(Coupon.code == "CHAOBAN10")) == used
        with pytest.raises(ShopError, match="cancelled"):
            orders.cancel_order(s, conversation, code)


def test_order_requires_exactly_what_customer_approved(conversation, make_variant):
    variant = make_variant()
    fill_cart(conversation, variant)
    with session_scope() as s:
        fingerprint = orders.checkout_preview(s, conversation)["fingerprint"]
    with session_scope() as s:
        s.get(ProductVariant, variant.id).price_delta = 50_000
    with session_scope() as s, pytest.raises(ShopError, match="đã thay đổi"):
        orders.place_order(s, conversation, fingerprint)
    assert stock_of(variant) == 10


def test_missing_information_blocks_order(conversation, make_variant):
    variant = make_variant()
    with session_scope() as s:
        orders.add_item(s, conversation, variant.product_id, None, None)
        with pytest.raises(ShopError, match="số điện thoại"):
            orders.checkout_preview(s, conversation)


def test_concurrent_buyers_cannot_oversell(make_variant):
    variant = make_variant(stock=(2, 1))
    buyers = [f"race-{variant.id}-{i}" for i in range(8)]
    with session_scope() as s:
        s.add_all(Conversation(id=b) for b in buyers)
    prints = {}
    for buyer in buyers:
        fill_cart(buyer, variant)
        with session_scope() as s:
            prints[buyer] = orders.checkout_preview(s, buyer)["fingerprint"]

    def buy(buyer):
        try:
            with session_scope() as s:
                orders.place_order(s, buyer, prints[buyer])
            return True
        except ShopError:
            return False
    with ThreadPoolExecutor(8) as pool:
        assert sum(pool.map(buy, buyers)) == 3
    with session_scope() as s:
        rows = s.scalars(select(Inventory).where(Inventory.variant_id == variant.id)).all()
        assert all(r.reserved == r.quantity for r in rows)


def test_expired_order_is_released(conversation, make_variant):
    variant = make_variant(stock=(1,))
    fill_cart(conversation, variant)
    code = place(conversation)
    with session_scope() as s:
        s.scalar(select(Order).where(Order.code == code)).expires_at = utcnow() - timedelta(minutes=1)
    with session_scope() as s:
        assert orders.expire_orders(s) == 1
    assert stock_of(variant) == 1


def test_orders_are_private(conversation, make_variant):
    fill_cart(conversation, make_variant())
    code = place(conversation)
    with session_scope() as s:
        for phone in (None, "0987654321"):
            with pytest.raises(ShopError, match="Không tìm thấy"):
                find_order(s, code, "other", phone)
        assert find_order(s, code, "other", "0912345678").code == code


def test_guest_never_takes_over_existing_customer(conversation, make_variant):
    with session_scope() as s:
        existing = s.scalar(select(Customer).where(~Customer.is_guest).limit(1))
    fill_cart(conversation, make_variant(), info=INFO.model_copy(update={"phone": existing.phone}))
    code = place(conversation)
    with session_scope() as s:
        assert find_order(s, code, conversation).customer_id != existing.id
