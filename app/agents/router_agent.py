"""Router Agent: classifies the request, rewrites the question to be self-contained and records customer details.

Uses JSON in the prompt instead of forcing tool_choice: some models (Claude Sonnet 5.6, many Ollama models) do not
support forced tool calls. If the JSON is malformed, keywords decide the route, so the workflow never stops here.
"""
import json
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from app.llm.factory import invoke_llm, message_text
from app.utils import norm

ROUTES = ("shopping", "rag", "order", "payment")
CHITCHAT = "chitchat"
PROFILE_FIELDS = ("name", "gender", "height", "weight", "size", "budget", "style", "favorite_colors", "occasion")

PROMPT = """Bạn là bộ định tuyến của trợ lý cửa hàng thời trang. Đọc hội thoại và phân loại TIN NHẮN CUỐI của khách.

Các nhóm:
- shopping: tìm, tư vấn, so sánh sản phẩm, phối đồ, giá bán, tồn kho, khuyến mãi, mã giảm giá đang có
- rag: chính sách đổi trả, bảo hành, vận chuyển, bảo mật; hướng dẫn chọn size, bảo quản, mua hàng, thanh toán; giờ làm việc, liên hệ
- order: thêm/sửa/xoá giỏ hàng, áp mã, cung cấp tên/SĐT/địa chỉ, đặt hàng, tra cứu/sửa/huỷ đơn
- payment: chọn phương thức thanh toán, thanh toán đơn, hỏi giao dịch đã thành công chưa
- chitchat: chào hỏi, cảm ơn, nội dung không liên quan cửa hàng

Chỉ trả về một JSON, không giải thích:
{"routes": ["..."], "query": "...", "profile": {}}

- routes: 1 nhóm; chỉ dùng 2-3 nhóm khi tin nhắn thực sự có nhiều yêu cầu khác loại, theo thứ tự cần xử lý.
- query: viết lại tin nhắn cuối thành câu đầy đủ nghĩa, thay "nó", "cái đó" bằng đối tượng cụ thể trong hội thoại.
- profile: chỉ gồm thông tin khách vừa nói rõ về bản thân, các khoá cho phép: """ + ", ".join(PROFILE_FIELDS) + """.

Ví dụ: "mình cao 1m60 nặng 50kg, tìm váy đi tiệc dưới 1 triệu, à mà đổi trả thế nào?"
{"routes": ["shopping", "rag"], "query": "Tìm váy đi tiệc dưới 1 triệu và hỏi chính sách đổi trả", "profile": {"height": "1m60", "weight": "50kg", "budget": "dưới 1 triệu", "occasion": "đi tiệc"}}"""

KEYWORDS = {
    "payment": ("thanh toan", "chuyen khoan", "vi dien tu", "the quoc te", "da tra tien", "giao dich", "qr"),
    "order": ("gio hang", "dat hang", "dat mua", "chot don", "mua cai", "lay cai", "them vao", "huy don", "don hang",
              "dia chi", "so dien thoai", "ap ma", "sdt"),
    "rag": ("doi tra", "bao hanh", "chinh sach", "van chuyen", "giao hang", "ship", "hoan tien", "chon size",
            "bao quan", "giat", "huong dan", "gio lam viec", "hotline"),
}


@dataclass
class RouteDecision:
    routes: list[str]
    query: str
    profile: dict[str, str] = field(default_factory=dict)


def keyword_route(text: str) -> list[str]:
    normalized = f" {norm(text)} "
    return [next((r for r, words in KEYWORDS.items() if any(f" {w} " in normalized for w in words)), "shopping")]


def _first_json(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for position, char in enumerate(text):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(text[position:])
            except ValueError:
                continue
            if isinstance(value, dict) and "routes" in value:
                return value
    return None


def route(llm: Runnable, history: list[BaseMessage]) -> RouteDecision:
    question = message_text(history[-1])
    transcript = "\n".join(
        f"{'Khách' if isinstance(m, HumanMessage) else 'Trợ lý'}: {message_text(m)[:600]}" for m in history[-7:]
    )
    data = _first_json(message_text(invoke_llm(llm, [SystemMessage(PROMPT), HumanMessage(f"HỘI THOẠI:\n{transcript}")])))
    if data is None:
        return RouteDecision(keyword_route(question), question)

    raw = data["routes"] if isinstance(data["routes"], list) else [data["routes"]]
    routes = list(dict.fromkeys(r for r in raw if r in ROUTES))[:3]
    if not routes and CHITCHAT not in raw:
        routes = keyword_route(question)
    query = data.get("query")
    profile = data.get("profile")
    return RouteDecision(
        routes,
        query if isinstance(query, str) and query.strip() else question,
        {k: str(v)[:100] for k, v in profile.items() if k in PROFILE_FIELDS and v} if isinstance(profile, dict) else {},
    )
