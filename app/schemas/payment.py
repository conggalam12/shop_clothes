from typing import Literal

from pydantic import BaseModel

PaymentMethod = Literal["bank_transfer", "e_wallet", "card"]

METHOD_LABELS = {
    "bank_transfer": "Chuyển khoản ngân hàng", "e_wallet": "Ví điện tử", "card": "Thẻ quốc tế",
}


class GatewayEvent(BaseModel):
    """Transaction result sent by the payment gateway, after signature verification."""
    txn_ref: str
    status: Literal["Success", "Failed", "Cancelled"]
    amount: int
    gateway_txn_id: str | None = None
    reason: str | None = None
