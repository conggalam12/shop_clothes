import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.utils import norm

PROVINCE_ALIASES = {
    "TP. Hồ Chí Minh": {"tp ho chi minh", "ho chi minh", "thanh pho ho chi minh", "tphcm", "tp hcm", "hcm", "sai gon", "sg"},
    "Hà Nội": {"ha noi", "hn", "tp ha noi", "thanh pho ha noi", "thu do ha noi"},
    "Đà Nẵng": {"da nang", "dn", "tp da nang", "thanh pho da nang"},
}


class CheckoutInfo(BaseModel):
    """Delivery details. Only pass the fields the customer just provided or wants to change."""
    recipient_name: str | None = Field(None, min_length=2, max_length=120, description="Tên người nhận")
    phone: str | None = Field(None, description="Số điện thoại di động Việt Nam")
    address_line: str | None = Field(None, min_length=5, max_length=300, description="Số nhà, đường, phường/xã")
    province: str | None = Field(None, min_length=2, max_length=80, description="Tỉnh/thành phố")
    shipping_method: Literal["standard", "express", "same_day"] | None = None
    note: str | None = Field(None, max_length=500)

    @field_validator("phone")
    @classmethod
    def _phone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        digits = re.sub(r"\D", "", value)
        if digits.startswith("84"):
            digits = "0" + digits[2:]
        if not re.fullmatch(r"0[35789]\d{8}", digits):
            raise ValueError("Số điện thoại không hợp lệ, cần 10 chữ số và bắt đầu bằng 03, 05, 07, 08 hoặc 09")
        return digits

    @field_validator("province")
    @classmethod
    def _province(cls, value: str | None) -> str | None:
        if value is None:
            return None
        key = norm(value)
        return next((name for name, aliases in PROVINCE_ALIASES.items() if key in aliases), value.strip())
