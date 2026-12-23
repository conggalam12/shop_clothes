"""Helpers for Vietnamese text, currency and time."""
import re
import unicodedata
from datetime import datetime, timezone


def norm(text: str | None) -> str:
    """Lowercase, strip accents, collapse whitespace: 'Áo Sơ-mi Đen' -> 'ao so mi den'."""
    if not text:
        return ""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d").replace("Đ", "d"))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def slugify(text: str) -> str:
    return norm(text).replace(" ", "-")


def vnd(amount: int) -> str:
    return f"{amount:,}".replace(",", ".") + "đ"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
