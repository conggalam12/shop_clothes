"""Payments: an order is only marked as paid after a valid confirmation from the payment gateway."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit

import pytest
from sqlalchemy import select

from app.config import Settings, get_settings
from app.database.connection import session_scope
from app.database.models import Inventory, Message, Payment
from app.database.repositories import ShopError, find_order
from app.schemas.payment import GatewayEvent
from app.services import orders
from app.services.gateways import InvalidWebhook, MockGateway, VNPayGateway
from app.services.payments import apply_event, create_payment
from app.utils import utcnow
from tests.test_shop import fill_cart, place


@pytest.fixture
def order(conversation, make_variant):
    variant = make_variant(stock=(5,))
    fill_cart(conversation, variant, 2)
    return SimpleNamespace(code=place(conversation), conversation=conversation, variant=variant)


def pay(order, method="bank_transfer") -> Payment:
    with session_scope() as s:
        return create_payment(s, order.conversation, order.code, method)


def notify(payment, status="Success", amount=None):
    with session_scope() as s:
        return apply_event(s, GatewayEvent(txn_ref=payment.txn_ref, status=status, amount=amount or payment.amount))


def snapshot(order):
    with session_scope() as s:
        o = find_order(s, order.code, order.conversation)
        row = s.scalar(select(Inventory).where(Inventory.variant_id == order.variant.id))
        return o.status, o.invoice.status, row.quantity, row.reserved, bool(o.shipment)


def test_success_updates_everything(order):
    payment = pay(order)
    assert payment.status == "Pending" and snapshot(order) == ("awaiting_payment", "unpaid", 5, 2, False)
    assert notify(payment) == "applied"
    assert snapshot(order) == ("paid", "paid", 3, 0, True)
    with session_scope() as s:
        message = s.scalar(select(Message).where(Message.conversation_id == order.conversation))
        assert "Thanh toán thành công" in message.content
        with pytest.raises(ShopError, match="đã được thanh toán"):
            create_payment(s, order.conversation, order.code, "card")


def test_repeated_and_concurrent_webhooks_apply_once(order):
    payment = pay(order)
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda _: notify(payment), range(6)))
    assert sorted(results) == ["applied"] + ["duplicate"] * 5
    assert snapshot(order) == ("paid", "paid", 3, 0, True)


def test_wrong_amount_or_unknown_transaction_is_ignored(order):
    payment = pay(order)
    assert notify(payment, amount=1000) == "amount_mismatch"
    with session_scope() as s:
        assert apply_event(s, GatewayEvent(txn_ref="NOPE", status="Success", amount=1)) == "not_found"
    assert snapshot(order)[0] == "awaiting_payment"


@pytest.mark.parametrize("status", ["Failed", "Cancelled"])
def test_failure_keeps_order_open_for_retry(order, status):
    first = pay(order)
    assert notify(first, status) == "applied"
    assert snapshot(order) == ("awaiting_payment", "unpaid", 5, 2, False)
    second = pay(order)
    assert second.txn_ref != first.txn_ref
    assert notify(second) == "applied" and snapshot(order)[0] == "paid"


def test_same_request_reuses_pending_and_new_method_replaces_it(order):
    first = pay(order)
    assert pay(order).id == first.id
    second = pay(order, "card")
    with session_scope() as s:
        assert s.get(Payment, first.id).status == "Cancelled" and s.get(Payment, second.id).status == "Pending"


def test_double_payment_is_flagged_for_refund(order):
    first, second = pay(order), pay(order, "card")
    notify(second)
    assert notify(first) == "applied"
    with session_scope() as s:
        assert s.get(Payment, first.id).needs_refund and not s.get(Payment, second.id).needs_refund
    assert snapshot(order) == ("paid", "paid", 3, 0, True)


def test_money_arriving_after_cancellation_is_flagged(order):
    payment = pay(order)
    with session_scope() as s:
        orders.cancel_order(s, order.conversation, order.code)
    assert notify(payment) == "applied"
    assert snapshot(order) == ("refund_pending", "void", 5, 0, False)
    with session_scope() as s:
        assert s.get(Payment, payment.id).needs_refund


def test_mock_signature():
    gateway = MockGateway(get_settings())
    body = GatewayEvent(txn_ref="A", status="Success", amount=1).model_dump_json().encode()
    assert gateway.parse_webhook(body, gateway.sign(body)).status == "Success"
    for signature in (None, "", "0" * 64, "chữ ký"):
        with pytest.raises(InvalidWebhook):
            gateway.parse_webhook(body, signature)
    with pytest.raises(InvalidWebhook):
        gateway.parse_webhook(body.replace(b"1", b"2"), gateway.sign(body))


def test_vnpay_url_and_ipn():
    gateway = VNPayGateway(Settings(_env_file=None, payment_gateway="vnpay", vnpay_tmn_code="TMN", vnpay_hash_secret="secret"))
    url = gateway.checkout_url(txn_ref="PAY1", amount=150_000, method="card", description="Thanh toan don DH1",
                               expires_at=utcnow(), client_ip="1.2.3.4")
    sent = dict(parse_qsl(urlsplit(url).query))
    assert sent["vnp_Amount"] == "15000000"
    # The outgoing URL must verify with the same signing algorithm used for the IPN.
    signature = sent.pop("vnp_SecureHash")
    assert gateway._sign(sent)[1] == signature

    def ipn(code, **extra):
        params = {"vnp_TxnRef": "PAY1", "vnp_Amount": "15000000", "vnp_ResponseCode": code, "vnp_TransactionNo": "99", **extra}
        return {**params, "vnp_SecureHash": gateway._sign(params)[1]}
    assert gateway.parse_webhook(ipn("00")) == GatewayEvent(txn_ref="PAY1", status="Success", amount=150_000, gateway_txn_id="99")
    assert gateway.parse_webhook(ipn("24")).status == "Cancelled"
    assert gateway.parse_webhook(ipn("51")).status == "Failed"
    assert gateway.parse_webhook(ipn("00", vnp_TransactionStatus="02")).status == "Failed"
    with pytest.raises(InvalidWebhook):
        gateway.parse_webhook({**ipn("51"), "vnp_ResponseCode": "00"})


def test_production_refuses_mock_gateway():
    with pytest.raises(ValueError, match="mock"):
        Settings(_env_file=None, app_env="production", payment_gateway="mock")
