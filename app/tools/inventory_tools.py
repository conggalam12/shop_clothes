"""Real-time stock check tool."""
from langchain_core.tools import tool

from app.database import repositories as repo
from app.database.connection import session_scope
from app.utils import norm


@tool
def check_inventory(product_id: int, color: str | None = None, size: str | None = None) -> dict:
    """Quantity of a product still available for sale, optionally filtered by color and size.
    Stock held for unpaid orders is already deducted."""
    with session_scope() as session:
        product = repo.get_product(session, product_id)
        variants = [
            v for v in product.variants
            if (not color or norm(color) in v.color_norm) and (not size or v.size.upper() == size.strip().upper())
        ]
        stock = repo.available_stock(session, [v.id for v in variants])
        rows = [{"color": v.color, "size": v.size, "available": stock.get(v.id, 0)} for v in variants]
        return {
            "product_id": product.id, "name": product.name, "variants": rows,
            "total_available": sum(r["available"] for r in rows),
            **({} if rows else {"note": "Sản phẩm không có màu/size này. Các lựa chọn: " + "; ".join(
                f"{v.color} size {v.size}" for v in product.variants)}),
        }
