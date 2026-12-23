"""Product and promotion lookup tools (read-only)."""
from langchain_core.tools import tool

from app.database import repositories as repo
from app.database.connection import session_scope
from app.schemas.product import ProductSearchParams


@tool(args_schema=ProductSearchParams)
def search_products(**kwargs) -> dict:
    """Search products by need and filters. Returned prices are actual selling prices after promotions, in VND.
    `colors` and `sizes` only include variants matching the filters (in stock by default). `price` is the lowest among them."""
    with session_scope() as session:
        products = repo.search_products(session, ProductSearchParams(**kwargs))
    if not products:
        return {"products": [], "note": "Không có sản phẩm nào thoả tất cả điều kiện. Thử nới lỏng giá, màu hoặc size."}
    return {"products": products}


@tool
def get_product_details(product_id: int) -> dict:
    """View product details: description, price of each variant, stock by color/size and customer reviews."""
    with session_scope() as session:
        return repo.product_detail(session, product_id)


@tool
def list_catalog() -> dict:
    """List every category and brand the store sells."""
    with session_scope() as session:
        return repo.list_catalog(session)


@tool
def get_current_offers() -> dict:
    """Promotions and public coupon codes that are CURRENTLY active."""
    with session_scope() as session:
        return repo.current_offers(session)
