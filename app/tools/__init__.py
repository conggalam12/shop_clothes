"""Sensitive actions: tool name -> function that builds the preview for the customer to approve."""
from collections.abc import Callable

from app.tools.order_tools import prepare_cancel_order, prepare_place_order
from app.tools.payment_tools import prepare_create_payment

SENSITIVE_TOOLS: dict[str, Callable[[str, dict], dict]] = {
    "place_order": prepare_place_order,
    "cancel_order": prepare_cancel_order,
    "create_payment": prepare_create_payment,
}
