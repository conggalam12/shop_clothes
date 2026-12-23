"""Read queries: products, effective prices, stock, orders. Prices and stock always come straight from the database."""
import logging
from collections.abc import Iterable, Sequence

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.database.models import (
    Brand, Category, Conversation, Coupon, Inventory, Order, Product, ProductReview, ProductVariant, Promotion, ShippingMethod,
)
from app.schemas.product import ProductSearchParams
from app.utils import norm, slugify, utcnow

logger = logging.getLogger(__name__)


class ShopError(Exception):
    """Business error whose message is safe to show to the customer."""


# --------------------------------------------------------------------------- prices
def active_promotions(session: Session) -> list[Promotion]:
    now = utcnow()
    return list(session.scalars(
        select(Promotion).where(Promotion.is_active, Promotion.starts_at <= now, Promotion.ends_at > now)
    ))


def best_discount(product: Product, promotions: Iterable[Promotion]) -> int:
    """Highest discount percentage currently applicable to the product; promotions do not stack."""
    return max((
        p.discount_percent for p in promotions
        if (p.product_id is None and p.category_id is None and p.brand_id is None)
        or p.product_id == product.id
        or (p.category_id is not None and p.category_id == product.category_id)
        or (p.brand_id is not None and p.brand_id == product.brand_id)
    ), default=0)


def variant_prices(variant: ProductVariant, product: Product, discount: int) -> tuple[int, int]:
    """(list price, sale price). Discounted prices are rounded down to the nearest 1,000 VND."""
    list_price = product.base_price + variant.price_delta
    return list_price, list_price if not discount else list_price * (100 - discount) // 100 // 1000 * 1000


# --------------------------------------------------------------------------- stock
def available_stock(session: Session, variant_ids: Iterable[int]) -> dict[int, int]:
    rows = session.execute(
        select(Inventory.variant_id, func.sum(Inventory.quantity - Inventory.reserved))
        .where(Inventory.variant_id.in_(list(variant_ids))).group_by(Inventory.variant_id)
    )
    return {vid: int(qty) for vid, qty in rows}


# --------------------------------------------------------------------------- products
def _match_named(session: Session, model: type[Category] | type[Brand], value: str) -> list[int]:
    """Accent- and case-insensitive name matching: exact matches first, then partial matches on whole words."""
    names = {row.id: norm(row.name) for row in session.scalars(select(model))}
    wanted = norm(value)
    exact = [i for i, name in names.items() if name == wanted]
    if exact:
        return exact
    partial = [i for i, name in names.items() if f" {wanted} " in f" {name} "]
    if not partial:
        label = "danh mục" if model is Category else "thương hiệu"
        available = ", ".join(sorted(session.scalars(select(model.name))))
        raise ShopError(f"Không có {label} '{value}'. Các {label} hiện có: {available}")
    return partial


def product_card(product: Product, variants: Sequence[ProductVariant], discount: int) -> dict:
    list_price, price = min((variant_prices(v, product, discount) for v in variants), key=lambda pair: pair[1])
    return {
        "id": product.id, "name": product.name, "category": product.category.name, "brand": product.brand.name,
        "gender": product.gender, "material": product.material, "price": price, "list_price": list_price,
        "discount_percent": discount, "colors": list(dict.fromkeys(v.color for v in variants)),
        "sizes": list(dict.fromkeys(v.size for v in variants)), "image": f"/images/products/{product.id}.svg?color={slugify(variants[0].color)}",
    }


def _rank_by_text(query: str, products: dict[int, Product], limit: int) -> list[int]:
    from app.rag.retriever import get_retriever

    try:
        hits = get_retriever().search(query, limit, types=["product"], product_ids=list(products))
        return [h.metadata["product_id"] for h in hits]
    except Exception:  # a broken vector store must not break product search
        logger.exception("Semantic search lỗi, chuyển sang tìm theo từ khoá")
        words = set(norm(query).split())
        scores = {pid: len(words & set(p.search_text.split())) for pid, p in products.items()}
        return sorted((pid for pid, s in scores.items() if s), key=lambda pid: -scores[pid])[:limit]


def search_products(session: Session, params: ProductSearchParams) -> list[dict]:
    """Hard filters in SQL (category, color, size, stock, live price), then ranking with hybrid search."""
    stmt = select(Product).where(Product.is_active).options(selectinload(Product.variants))
    if params.category:
        stmt = stmt.where(Product.category_id.in_(_match_named(session, Category, params.category)))
    if params.brand:
        stmt = stmt.where(Product.brand_id.in_(_match_named(session, Brand, params.brand)))
    if params.gender:
        stmt = stmt.where(Product.gender.in_({params.gender, "unisex"}))

    # Color, size and stock must all hold for the SAME variant.
    conditions = []
    if params.color:
        conditions.append(ProductVariant.color_norm.contains(norm(params.color), autoescape=True))
    if params.size:
        conditions.append(func.upper(ProductVariant.size) == params.size.strip().upper())
    if params.in_stock_only:
        conditions.append(ProductVariant.inventory.any(Inventory.quantity > Inventory.reserved))
    matching = select(ProductVariant.id).where(*conditions)
    matching_ids = set(session.scalars(matching)) if conditions else None
    if conditions:
        stmt = stmt.where(Product.variants.any(and_(*conditions)))

    promotions = active_promotions(session)
    cards, products = {}, {}
    for product in session.scalars(stmt).unique():
        variants = [v for v in product.variants if matching_ids is None or v.id in matching_ids]
        discount = best_discount(product, promotions)
        variants = [
            v for v in variants
            if (params.min_price or 0) <= variant_prices(v, product, discount)[1] <= (params.max_price or float("inf"))
        ]
        if variants:
            products[product.id] = product
            cards[product.id] = product_card(product, variants, discount)
    if not cards:
        return []

    if params.query and params.query.strip():
        # With an explicit sort order, take the most relevant group first and then sort within it.
        size = params.limit if params.sort == "relevance" else params.limit * 4
        ordered = [cards[pid] for pid in _rank_by_text(params.query, products, size)]
    else:
        ordered = list(cards.values())
    if params.sort == "price_asc":
        ordered.sort(key=lambda c: c["price"])
    elif params.sort == "price_desc":
        ordered.sort(key=lambda c: -c["price"])
    elif params.sort == "discount" or not params.query:
        ordered.sort(key=lambda c: -c["discount_percent"])
    return ordered[:params.limit]


def get_product(session: Session, product_id: int) -> Product:
    product = session.get(Product, product_id)
    if product is None or not product.is_active:
        raise ShopError(f"Không tìm thấy sản phẩm có mã {product_id}")
    return product


def product_detail(session: Session, product_id: int) -> dict:
    product = get_product(session, product_id)
    discount = best_discount(product, active_promotions(session))
    stock = available_stock(session, [v.id for v in product.variants])
    rating, count = session.execute(
        select(func.avg(ProductReview.rating), func.count()).where(ProductReview.product_id == product_id)
    ).one()
    comments = session.scalars(
        select(ProductReview).where(ProductReview.product_id == product_id)
        .order_by(ProductReview.created_at.desc()).limit(3)
    )
    return {
        **product_card(product, product.variants, discount),
        "style": product.style, "occasion": product.occasion, "description": product.description,
        "variants": [
            {"color": v.color, "size": v.size, "sku": v.sku, "price": variant_prices(v, product, discount)[1],
             "available": stock.get(v.id, 0)}
            for v in product.variants
        ],
        "rating": round(float(rating), 1) if rating is not None else None, "review_count": count,
        "recent_reviews": [{"rating": r.rating, "comment": r.comment} for r in comments],
    }


def resolve_variant(session: Session, product_id: int, color: str | None, size: str | None) -> ProductVariant:
    """Resolve exactly one variant. If details are missing or ambiguous, raise an error listing the options; never guess."""
    product = get_product(session, product_id)
    matches = [
        v for v in product.variants
        if (not size or v.size.upper() == size.strip().upper()) and (not color or norm(color) in v.color_norm)
    ]
    exact = [v for v in matches if color and v.color_norm == norm(color)]
    matches = exact or matches
    if len(matches) == 1:
        return matches[0]
    options = "; ".join(f"{v.color} size {v.size}" for v in (matches or product.variants))
    reason = "Cần chọn rõ màu và size" if matches else "Không có biến thể này"
    raise ShopError(f"{reason} cho '{product.name}'. Các lựa chọn: {options}")


def list_catalog(session: Session) -> dict:
    return {
        "categories": list(session.scalars(select(Category.name).order_by(Category.id))),
        "brands": list(session.scalars(select(Brand.name).order_by(Brand.id))),
    }


def current_offers(session: Session) -> dict:
    now = utcnow()
    promotions = sorted(active_promotions(session), key=lambda p: -p.discount_percent)
    product_names = dict(session.execute(
        select(Product.id, Product.name).where(Product.id.in_([p.product_id for p in promotions if p.product_id]))
    ).all())
    coupons = session.scalars(
        select(Coupon).where(
            Coupon.is_active, Coupon.is_public, Coupon.starts_at <= now, Coupon.ends_at > now,
            or_(Coupon.usage_limit.is_(None), Coupon.used_count < Coupon.usage_limit),
        )
    )
    return {
        "promotions": [
            {"name": p.name, "discount_percent": p.discount_percent, "ends_at": p.ends_at.date().isoformat(),
             **({"product_id": p.product_id, "product": product_names.get(p.product_id)} if p.product_id else {})}
            for p in promotions[:15]
        ],
        "coupons": [
            {"code": c.code, "description": c.description, "ends_at": c.ends_at.date().isoformat()} for c in coupons
        ],
    }


def list_shipping_methods(session: Session) -> list[dict]:
    return [
        {"code": m.code, "name": m.name, "fee": m.fee, "free_from": m.free_from, "days": f"{m.min_days}-{m.max_days}",
         "provinces": m.provinces or "toàn quốc", "description": m.description}
        for m in session.scalars(select(ShippingMethod).where(ShippingMethod.is_active).order_by(ShippingMethod.id))
    ]


# --------------------------------------------------------------------------- orders
def find_order(session: Session, code: str, conversation_id: str | None, phone: str | None = None,
               *, lock: bool = False) -> Order:
    """Return the order only to whoever placed it in this conversation or knows the recipient's phone number.

    "Does not exist" and "not allowed" raise the same error so that valid order codes are not leaked.
"""
    stmt = select(Order).where(Order.code == code.strip().upper())
    order = session.scalar(stmt.with_for_update() if lock else stmt)
    owned = order is not None and conversation_id is not None and order.conversation_id == conversation_id
    if order is None or not (owned or (phone and phone == order.phone)):
        raise ShopError(f"Không tìm thấy đơn {code}. Nếu đơn được đặt ở nơi khác, cần đúng số điện thoại nhận hàng.")
    return order


def conversation_orders(session: Session, conversation_id: str) -> list[Order]:
    return list(session.scalars(
        select(Order).where(Order.conversation_id == conversation_id).order_by(Order.id.desc()).limit(10)
    ))


def get_conversation(session: Session, conversation_id: str) -> Conversation:
    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        raise ShopError("Hội thoại không tồn tại")
    return conversation
