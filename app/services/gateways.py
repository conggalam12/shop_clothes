"""Payment gateways. To add one: subclass PaymentGateway and register it in get_gateway()."""
import hashlib
import hmac
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from urllib.parse import quote_plus

from app.config import Settings, get_settings
from app.schemas.payment import GatewayEvent

VN_TIME = timezone(timedelta(hours=7))


class InvalidWebhook(Exception):
    """Notification with a bad signature or format: must be ignored and must not change the order status."""


class PaymentGateway(ABC):
    name: str

    @abstractmethod
    def checkout_url(self, *, txn_ref: str, amount: int, method: str, description: str, expires_at: datetime,
                     client_ip: str) -> str:
        """Create a payment request and return the URL for the customer."""


class MockGateway(PaymentGateway):
    """Mock gateway running inside the app (the /sandbox/pay page), with HMAC-signed webhooks like a real one."""
    name = "mock"

    def __init__(self, cfg: Settings):
        self.base_url = cfg.public_base_url.rstrip("/")
        self.secret = cfg.payment_webhook_secret.encode()

    def checkout_url(self, *, txn_ref, amount, method, description, expires_at, client_ip) -> str:
        return f"{self.base_url}/sandbox/pay/{txn_ref}"

    def sign(self, body: bytes) -> str:
        return hmac.new(self.secret, body, hashlib.sha256).hexdigest()

    def parse_webhook(self, body: bytes, signature: str | None) -> GatewayEvent:
        if not signature or not hmac.compare_digest(self.sign(body).encode(), signature.encode()):
            raise InvalidWebhook("Sai chữ ký")
        try:
            return GatewayEvent.model_validate(json.loads(body))
        except ValueError as exc:
            raise InvalidWebhook("Sai định dạng") from exc


class VNPayGateway(PaymentGateway):
    """VNPay version 2.1.0. Register <PUBLIC_BASE_URL>/api/payments/webhook/vnpay with VNPay as the IPN URL."""
    name = "vnpay"
    BANK_CODES = {"bank_transfer": "VNBANK", "e_wallet": "VNPAYQR", "card": "INTCARD"}

    def __init__(self, cfg: Settings):
        self.tmn_code, self.secret = cfg.vnpay_tmn_code, cfg.vnpay_hash_secret.encode()
        self.url, self.base_url = cfg.vnpay_url, cfg.public_base_url.rstrip("/")

    def _sign(self, params: Mapping[str, str]) -> tuple[str, str]:
        query = "&".join(f"{k}={quote_plus(str(v))}" for k, v in sorted(params.items()) if str(v))
        return query, hmac.new(self.secret, query.encode(), hashlib.sha512).hexdigest()

    def checkout_url(self, *, txn_ref, amount, method, description, expires_at, client_ip) -> str:
        query, signature = self._sign({
            "vnp_Version": "2.1.0", "vnp_Command": "pay", "vnp_TmnCode": self.tmn_code, "vnp_Amount": amount * 100,
            "vnp_CurrCode": "VND", "vnp_TxnRef": txn_ref, "vnp_OrderInfo": description, "vnp_OrderType": "other",
            "vnp_Locale": "vn", "vnp_ReturnUrl": f"{self.base_url}/payments/return", "vnp_IpAddr": client_ip,
            "vnp_BankCode": self.BANK_CODES[method],
            "vnp_CreateDate": datetime.now(VN_TIME).strftime("%Y%m%d%H%M%S"),
            "vnp_ExpireDate": expires_at.astimezone(VN_TIME).strftime("%Y%m%d%H%M%S"),
        })
        return f"{self.url}?{query}&vnp_SecureHash={signature}"

    def parse_webhook(self, params: Mapping[str, str]) -> GatewayEvent:
        signed = {k: v for k, v in params.items()
                  if k.startswith("vnp_") and k not in ("vnp_SecureHash", "vnp_SecureHashType")}
        received = params.get("vnp_SecureHash", "").lower()
        if not hmac.compare_digest(self._sign(signed)[1].encode(), received.encode()):
            raise InvalidWebhook("Sai chữ ký")
        try:
            code, amount = params["vnp_ResponseCode"], int(params["vnp_Amount"])
            success = code == "00" and params.get("vnp_TransactionStatus", "00") == "00"
            if amount % 100:
                raise ValueError("Số tiền không hợp lệ")
            return GatewayEvent(
                txn_ref=params["vnp_TxnRef"], amount=amount // 100, gateway_txn_id=params.get("vnp_TransactionNo"),
                status="Success" if success else "Cancelled" if code == "24" else "Failed",
                reason=None if success else f"Mã lỗi VNPay {code}",
            )
        except (KeyError, ValueError) as exc:
            raise InvalidWebhook("Sai định dạng") from exc


@lru_cache
def get_gateway() -> PaymentGateway:
    cfg = get_settings()
    return {"mock": MockGateway, "vnpay": VNPayGateway}[cfg.payment_gateway](cfg)
