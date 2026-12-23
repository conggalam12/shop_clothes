"""Consistency of the sample data."""
import pytest
from sqlalchemy import text

from app.database.connection import get_engine

# Each query counts INVALID records, so the result must be 0.
INVARIANTS = {
    "tổng đơn khớp chi tiết": """
        SELECT count(*) FROM orders o JOIN (SELECT order_id, sum(line_total) s FROM order_items GROUP BY 1) i
        ON i.order_id = o.id WHERE o.subtotal <> i.s""",
    "đơn nào cũng có chi tiết": "SELECT count(*) FROM orders o WHERE NOT EXISTS (SELECT 1 FROM order_items WHERE order_id = o.id)",
    "hoá đơn khớp đơn": "SELECT count(*) FROM orders o LEFT JOIN invoices i ON i.order_id = o.id WHERE i.amount IS DISTINCT FROM o.total",
    "đơn đã trả tiền có đúng một giao dịch thành công": """
        SELECT count(*) FROM orders o WHERE status IN ('paid','processing','shipped','delivered')
        AND (SELECT count(*) FROM payments p WHERE p.order_id = o.id AND p.status = 'Success' AND p.amount = o.total) <> 1""",
    "đơn chưa trả tiền không có giao dịch thành công": """
        SELECT count(*) FROM orders o JOIN payments p ON p.order_id = o.id
        WHERE o.status IN ('awaiting_payment','cancelled') AND p.status = 'Success'""",
    "vận đơn chỉ có ở đơn đã trả tiền": """
        SELECT count(*) FROM orders o LEFT JOIN shipments s ON s.order_id = o.id
        WHERE (o.status IN ('paid','processing','shipped','delivered')) <> (s.id IS NOT NULL)""",
    "chỉ người đã nhận hàng mới đánh giá": """
        SELECT count(*) FROM product_reviews r WHERE NOT EXISTS (
          SELECT 1 FROM orders o JOIN order_items i ON i.order_id = o.id JOIN product_variants v ON v.id = i.variant_id
          WHERE o.customer_id = r.customer_id AND v.product_id = r.product_id AND o.status = 'delivered')""",
    "hàng đang giữ khớp đơn chờ thanh toán": """
        SELECT count(*) FROM (
          SELECT inv.variant_id, sum(inv.reserved) r FROM inventory inv GROUP BY 1) a
        LEFT JOIN (SELECT i.variant_id, sum(i.quantity) q FROM order_items i JOIN orders o ON o.id = i.order_id
          WHERE o.status = 'awaiting_payment' GROUP BY 1) b USING (variant_id) WHERE a.r <> COALESCE(b.q, 0)""",
    "lượt dùng mã khớp đơn": """
        SELECT count(*) FROM coupons c WHERE used_count <>
        (SELECT count(*) FROM orders o WHERE o.coupon_id = c.id AND o.status <> 'cancelled')""",
}


@pytest.mark.parametrize("name", INVARIANTS)
def test_invariant(name):
    with get_engine().connect() as conn:
        assert conn.execute(text(INVARIANTS[name])).scalar() == 0


def test_every_table_has_data(database):
    empty = {t for t, n in database.items() if n == 0}
    assert empty == {"conversations", "messages", "carts", "cart_items"}  # only populated once customers chat
