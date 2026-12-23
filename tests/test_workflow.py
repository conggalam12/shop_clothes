"""End-to-end LangGraph workflow through the HTTP API, with a scripted LLM."""
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import SystemMessage, ToolMessage
from sqlalchemy import select

from app.database.connection import conversation_lock, session_scope
from app.database.models import Order, Payment
from app.main import create_app
from tests.fakes import ScriptedLLM, call, routes

pytestmark = pytest.mark.usefixtures("vector_store")


@pytest.fixture(scope="module")
def shared():
    model = ScriptedLLM()
    with TestClient(create_app(model)) as client:
        yield client, model


@pytest.fixture
def bot(shared):
    client, model = shared
    model.script.clear()
    model.calls.clear()
    cid = client.post("/api/conversations").json()["conversation_id"]

    class Bot:
        id, http, llm = cid, client, model

        def say(self, text, *steps, status=200):
            model.play(*steps)
            response = client.post("/api/chat", json={"conversation_id": cid, "message": text})
            assert response.status_code == status, response.text
            assert not model.script, "kịch bản chưa chạy hết"
            return response.json()

        def confirm(self, confirmation_id, approved, *steps, status=200):
            model.play(*steps)
            response = client.post("/api/chat/confirm", json={
                "conversation_id": cid, "confirmation_id": confirmation_id, "approved": approved})
            assert response.status_code == status, response.text
            return response.json()

        def orders(self):
            with session_scope() as s:
                return list(s.scalars(select(Order).where(Order.conversation_id == cid)))

        def fill_cart(self, variant):
            return self.say(
                "Lấy áo này, mình là Lan, 0912345678, 12 Lê Lợi, HCM", routes("order"),
                call(("add_to_cart", {"product_id": variant.product_id, "color": "đen", "size": "M"}),
                     ("set_checkout_info", {"recipient_name": "Lan", "phone": "0912345678",
                                            "address_line": "12 Lê Lợi, phường 1", "province": "HCM"})),
                "Đã thêm vào giỏ.")

        def ask_to_order(self, variant):
            self.fill_cart(variant)
            return self.say("Đặt hàng", routes("order"), call(("place_order", {})))["confirmation"]
    return Bot()


def last_tool_result(messages):
    return json.loads(next(m for m in reversed(messages) if isinstance(m, ToolMessage)).content)


def test_shopping_uses_live_data_and_remembers_products(bot):
    seen = {}

    def reply(messages):
        seen.update(last_tool_result(messages)["products"][0])
        return f"Gợi ý: {seen['name']}"
    result = bot.say("Tìm áo sơ mi dưới 800k, mình mặc size M", routes("shopping", size="M"),
                     call(("search_products", {"category": "Áo sơ mi", "max_price": 800000})), reply)
    assert [p["id"] for p in result["products"]] == [seen["id"]]  # only products named in the reply are shown

    def check_context(messages):
        prompt = messages[0].content
        assert f"product_id={seen['id']}" in prompt and "size: M" in prompt
        assert any("Gợi ý" in str(m.content) for m in messages[1:])
        return "Còn hàng."
    assert bot.say("Mẫu đó còn không?", routes("shopping"), check_context)["reply"] == "Còn hàng."


def test_rag_agent_gets_retrieved_documents(bot):
    def grounded(messages):
        assert "30 ngày" in messages[0].content
        return "Đổi trả trong 30 ngày."
    assert "30 ngày" in bot.say("đổi trả thế nào", routes("rag", query="Chính sách đổi trả thế nào?"), grounded)["reply"]


def test_multi_intent_runs_agents_in_order_then_merges(bot):
    result = bot.say("Có khuyến mãi gì, và bảo hành sao?", routes("shopping", "rag"),
                     call(("get_current_offers", {})), "Có mã CHAOBAN10.",
                     lambda m: "Bảo hành 90 ngày." if "Có mã CHAOBAN10." in m[0].content else "thiếu ngữ cảnh",
                     lambda m: "Gộp: " + m[1].content)
    assert "CHAOBAN10" in result["reply"] and "90 ngày" in result["reply"]


def test_chitchat_and_broken_router_output(bot):
    assert bot.say("Chào shop", routes(), "Chào bạn!")["reply"] == "Chào bạn!"
    # The router returns malformed JSON: fall back to keyword routing -> rag.
    assert bot.say("chính sách bảo hành", "tôi không biết", lambda m: "RAG" if "TÀI LIỆU LIÊN QUAN" in m[0].content else "sai")["reply"] == "RAG"


def test_full_purchase(bot, make_variant):
    confirmation = bot.ask_to_order(make_variant(price=300_000))
    assert confirmation["action"] == "place_order" and "token" not in json.dumps(confirmation)
    assert bot.orders() == []  # no order exists before confirmation

    result = bot.confirm(confirmation["id"], True, lambda m: f"Đã tạo {last_tool_result(m)['order']['code']}")
    [order] = bot.orders()
    assert order.code in result["reply"] and order.status == "awaiting_payment"

    pay = bot.say("Chuyển khoản", routes("payment"), call(("create_payment", {"order_code": order.code, "method": "bank_transfer"})))
    result = bot.confirm(pay["confirmation"]["id"], True, "Bấm nút để thanh toán.")
    assert result["payment"]["amount"] == order.total
    url = result["payment"]["checkout_url"].removeprefix("http://testserver")

    # The customer claims to have paid: the status stays Pending because the gateway has not confirmed.
    said = bot.say("Mình chuyển khoản rồi", routes("payment"), call(("check_payment_status", {"order_code": order.code})),
                   lambda m: last_tool_result(m)["transactions"][0]["status"])
    assert said["reply"] == "Pending" and bot.orders()[0].status == "awaiting_payment"

    assert "Thanh toán thành công" in bot.http.get(url).text
    assert bot.http.post(url + "/Success").status_code == 200
    assert bot.orders()[0].status == "paid"
    messages = bot.http.get(f"/api/conversations/{bot.id}/messages").json()["messages"]
    assert "Thanh toán thành công" in messages[-1]["content"]


def test_rejecting_creates_nothing(bot, make_variant):
    confirmation = bot.ask_to_order(make_variant())
    result = bot.confirm(confirmation["id"], False, lambda m: "Bạn muốn sửa gì?" if "KHÔNG" in m[-1].content else "sai")
    assert result["reply"] == "Bạn muốn sửa gì?" and bot.orders() == []
    bot.confirm(confirmation["id"], True, status=409)  # an old card cannot be reused


def test_other_message_while_waiting_is_rerouted(bot, make_variant):
    confirmation = bot.ask_to_order(make_variant())
    result = bot.say("ok nhưng đổi trả thế nào?", routes("rag"), "30 ngày.")
    assert result["reply"] == "30 ngày." and bot.orders() == []
    bot.confirm(confirmation["id"], True, status=409)


def test_typed_confirmation(bot, make_variant):
    bot.ask_to_order(make_variant())
    bot.say("Đồng ý!", "Xong.")
    assert len(bot.orders()) == 1


def test_price_change_after_preview_requires_new_confirmation(bot, make_variant):
    from app.database.models import ProductVariant
    variant = make_variant()
    confirmation = bot.ask_to_order(variant)
    with session_scope() as s:
        s.get(ProductVariant, variant.id).price_delta = 90_000
    result = bot.confirm(confirmation["id"], True, lambda m: last_tool_result(m)["error"])
    assert "đã thay đổi" in result["reply"] and bot.orders() == []


def test_sensitive_tool_cannot_run_without_approval(bot, make_variant):
    from app.database.repositories import ShopError
    from app.tools.order_tools import place_order
    bot.fill_cart(make_variant())
    with pytest.raises(ShopError, match="xác nhận"):
        place_order.invoke({}, {"configurable": {"thread_id": bot.id}})


def test_incomplete_order_goes_back_to_agent(bot):
    result = bot.say("Đặt hàng", routes("order"), call(("place_order", {})), lambda m: last_tool_result(m)["error"])
    assert result["reply"] == "Giỏ hàng đang trống" and result["confirmation"] is None


def test_bad_tool_calls_become_messages(bot):
    result = bot.say("x", routes("order"),
                     call(("set_checkout_info", {"phone": "123"}), ("khong_co", {}), ("add_to_cart", {"product_id": 999999})),
                     lambda m: " | ".join(json.loads(t.content)["error"] for t in m if isinstance(t, ToolMessage)))
    assert "Số điện thoại không hợp lệ" in result["reply"]
    assert "Không có tool" in result["reply"] and "Không tìm thấy sản phẩm" in result["reply"]


def test_runaway_agent_is_stopped(bot):
    steps = [call(("list_catalog", {})) for _ in range(8)]
    assert "Xin lỗi" in bot.say("x", routes("shopping"), *steps)["reply"]


def test_llm_failure(bot, make_variant):
    assert "gián đoạn" in bot.say("x", ConnectionError("down"), status=503)["detail"]
    assert bot.say("chào", routes(), "Chào!")["reply"] == "Chào!"  # the conversation is still usable
    confirmation = bot.ask_to_order(make_variant())
    result = bot.confirm(confirmation["id"], True, ConnectionError("down"))  # the order was created, so the customer must still be told
    assert bot.orders()[0].code in result["reply"]


def test_scratch_is_append_only_within_a_turn(bot):
    bot.say("x", routes("shopping"), call(("list_catalog", {})), call(("get_current_offers", {})), "xong")
    loops = [c for c in bot.llm.calls if isinstance(c[0], SystemMessage)][1:]
    for before, after in zip(loops, loops[1:]):
        assert after[:len(before)] == before


def test_state_survives_restart(bot, make_variant):
    """Checkpoints live in PostgreSQL: a pending confirmation survives a server restart."""
    confirmation = bot.ask_to_order(make_variant())
    model = ScriptedLLM()
    model.script, model.calls = ["Đã tạo đơn."], []
    with TestClient(create_app(model)) as fresh:
        state = fresh.get(f"/api/conversations/{bot.id}/messages").json()
        assert state["pending_confirmation_id"] == confirmation["id"]
        response = fresh.post("/api/chat/confirm", json={
            "conversation_id": bot.id, "confirmation_id": confirmation["id"], "approved": True})
        assert response.status_code == 200
    assert len(bot.orders()) == 1


def test_api_guards(bot):
    http = bot.http
    assert http.post("/api/chat", json={"conversation_id": "nope", "message": "hi"}).status_code == 404
    assert http.post("/api/chat", json={"conversation_id": bot.id, "message": "   "}).status_code == 422
    with conversation_lock(bot.id) as acquired:
        assert acquired
        assert http.post("/api/chat", json={"conversation_id": bot.id, "message": "hi"}).status_code == 409
    with session_scope() as s:
        ref = s.scalar(select(Payment.txn_ref).where(Payment.status == "Pending").limit(1))
    forged = {"txn_ref": ref or "x", "status": "Success", "amount": 1}
    assert http.post("/api/payments/webhook/mock", json=forged, headers={"X-Signature": "bad"}).status_code == 400
    assert http.get("/api/payments/webhook/vnpay").status_code == 404


def test_product_endpoints_and_pages(bot):
    http = bot.http
    products = http.get("/api/products", params={"category": "Váy đầm", "sort": "price_asc", "limit": 3}).json()
    assert [p["price"] for p in products] == sorted(p["price"] for p in products) and products
    assert http.get(f"/api/products/{products[0]['id']}").json()["variants"]
    assert http.get(products[0]["image"]).headers["content-type"].startswith("image/svg")
    white = http.get("/api/products", params={"color": "trắng", "limit": 20}).json()
    assert white and all("#f4f4f2" in http.get(p["image"]).text for p in white)  # image matches the filtered color
    assert "Mộc Fashion" in http.get("/").text
    assert http.get("/api/health").json()["components"] == {"database": "ok", "llm": "ok", "vector_store": "ok"}
