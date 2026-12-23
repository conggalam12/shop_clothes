"""HTML pages: chat UI, product illustrations, payment result page and the mock payment gateway."""
import json
from functools import lru_cache
from html import escape
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from sqlalchemy import select

from app.api.routes import apply_signed_mock_event
from app.config import ROOT_DIR, get_settings
from app.database.connection import session_scope
from app.database.models import Payment
from app.database.repositories import get_product
from app.schemas.payment import METHOD_LABELS, GatewayEvent
from app.services.gateways import get_gateway
from app.utils import slugify, vnd

router = APIRouter(include_in_schema=False)
sandbox_router = APIRouter(prefix="/sandbox", include_in_schema=False)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

SHAPES = {
    "top": "M38 26 L50 32 L62 26 L84 40 L76 56 L68 51 L68 94 L32 94 L32 51 L24 56 L16 40 Z",
    "pants": "M34 22 L66 22 L72 96 L55 96 L50 46 L45 96 L28 96 Z",
    "skirt": "M38 30 L62 30 L78 88 L22 88 Z",
    "dress": "M40 18 L46 26 L54 26 L60 18 L64 44 L60 52 L78 98 L22 98 L40 52 L36 44 Z",
    "shoes": "M20 52 L38 52 L54 66 L78 70 Q86 73 84 82 L20 82 Z",
    "bag": "M26 48 L36 48 Q38 26 50 26 Q62 26 64 48 L74 48 L80 92 L20 92 Z M42 48 L58 48 Q57 33 50 33 Q43 33 42 48 Z",
}


@router.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@lru_cache
def _catalog() -> dict:
    return json.loads((ROOT_DIR / "data" / "seed" / "catalog.json").read_text(encoding="utf-8"))


@router.get("/images/products/{product_id}.svg")
def product_image(product_id: int, color: str = "") -> Response:
    """Illustration based on category and color, used instead of photos because the data is synthetic."""
    with session_scope() as session:
        product = get_product(session, product_id)
        category, colors = product.category.name, [v.color for v in product.variants]
        color = next((c for c in colors if slugify(c) == color), colors[0])
    kind = next((c["kind"] for c in _catalog()["categories"] if c["name"] == category), "top")
    fill = _catalog()["colors"].get(color, "#8f9399")
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 116"><rect width="100" height="116" fill="#e9ece8"/>'
        f'<path d="{SHAPES[kind]}" fill="{fill}" fill-rule="evenodd" stroke="#0002" stroke-width="1" stroke-linejoin="round"/></svg>'
    )
    return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=3600"})


def _page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(
        f"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(title)}</title><style>body{{font:16px/1.5 system-ui;max-width:26rem;margin:12vh auto;padding:0 1.2rem;color:#1d2a26}}
h1{{font-size:1.35rem}}button{{font:inherit;width:100%;padding:.8rem;margin:.3rem 0;border-radius:8px;border:1px solid #b9c4be;
background:#fff;cursor:pointer}}button.main{{background:#1f4d3f;color:#fff;border-color:#1f4d3f}}.note{{color:#5a6863;font-size:.9rem}}
dl{{display:grid;grid-template-columns:auto 1fr;gap:.3rem 1rem}}dd{{margin:0;text-align:right;font-weight:600}}</style>
<h1>{escape(title)}</h1>{body}</html>"""
    )


@router.get("/payments/return")
def payment_return() -> HTMLResponse:
    # URL parameters come from the browser and cannot be trusted; the order status only changes when the IPN arrives.
    return _page("Đã nhận yêu cầu thanh toán",
                 "<p>Kết quả chính thức sẽ hiển thị trong khung chat khi cổng thanh toán xác nhận. Bạn có thể đóng trang này.</p>")


# --------------------------------------------------------------------------- mock payment gateway (development only)
def _payment(txn_ref: str) -> Payment:
    with session_scope() as session:
        payment = session.scalar(select(Payment).where(Payment.txn_ref == txn_ref, Payment.gateway == "mock"))
        if payment is None:
            raise HTTPException(404, "Không tìm thấy giao dịch")
        return payment


@sandbox_router.get("/pay/{txn_ref}")
def sandbox_page(txn_ref: str) -> HTMLResponse:
    payment = _payment(txn_ref)
    if payment.status != "Pending":
        return _page("Giao dịch đã kết thúc", f"<p>Trạng thái: <b>{payment.status}</b></p>")
    base = f"/sandbox/pay/{escape(txn_ref)}"
    return _page("Cổng thanh toán giả lập", f"""
<p class="note">Môi trường thử nghiệm của {escape(get_settings().store_name)}, không có tiền thật được chuyển.</p>
<dl><dt>Mã giao dịch</dt><dd>{escape(txn_ref[-8:])}</dd><dt>Phương thức</dt><dd>{METHOD_LABELS[payment.method]}</dd>
<dt>Số tiền</dt><dd>{vnd(payment.amount)}</dd></dl>
<form method="post" action="{base}/Success"><button class="main">Thanh toán thành công</button></form>
<form method="post" action="{base}/Failed"><button>Giả lập giao dịch thất bại</button></form>
<form method="post" action="{base}/Cancelled"><button>Huỷ giao dịch</button></form>""")


@sandbox_router.post("/pay/{txn_ref}/{status}")
def sandbox_result(txn_ref: str, status: Literal["Success", "Failed", "Cancelled"]) -> HTMLResponse:
    """Plays the role of the gateway: signs the notification and sends it through the real webhook handling path."""
    payment = _payment(txn_ref)
    body = GatewayEvent(
        txn_ref=txn_ref, status=status, amount=payment.amount, gateway_txn_id=f"MOCK{payment.id:09d}",
        reason={"Failed": "Ngân hàng từ chối giao dịch", "Cancelled": "Khách huỷ giao dịch"}.get(status),
    ).model_dump_json().encode()
    apply_signed_mock_event(body, get_gateway().sign(body))
    title = {"Success": "Thanh toán thành công", "Failed": "Giao dịch thất bại", "Cancelled": "Đã huỷ giao dịch"}[status]
    return _page(title, "<p>Bạn có thể đóng trang này và quay lại khung chat.</p>")
