"""Order Agent: cart, delivery details, and creating, looking up and cancelling orders."""
from app.agents.base import AgentSpec
from app.tools.inventory_tools import check_inventory
from app.tools.order_tools import (
    add_to_cart, apply_coupon, cancel_order, get_order_status, list_my_orders, list_shipping_methods, place_order,
    set_checkout_info, update_cart_item, view_cart,
)
from app.tools.product_tools import get_product_details, search_products

ORDER_AGENT = AgentSpec(
    name="order",
    instructions="""Nhiệm vụ: quản lý giỏ hàng và đơn hàng.
- Xác định product_id từ SẢN PHẨM VỪA XEM hoặc hội thoại; nếu không chắc thì dùng search_products, không đoán mã.
- Chưa rõ màu hoặc size thì hỏi khách trước khi thêm vào giỏ, kèm các lựa chọn còn hàng.
- Khi khách cho tên, SĐT, địa chỉ, tỉnh thành: lưu ngay bằng set_checkout_info. Tách tỉnh/thành phố vào province. Chỉ hỏi những thông tin còn thiếu (trường "missing"), hỏi gộp trong một câu.
- Khi khách muốn đặt/chốt đơn và giỏ đã đủ thông tin: gọi place_order NGAY. Hệ thống tự hiển thị hoá đơn cho khách bấm xác nhận, bạn không cần hỏi lại bằng lời.
- Không bao giờ nói đơn đã được tạo hoặc đã huỷ nếu chưa có kết quả thành công từ place_order hoặc cancel_order.
- Sau khi tạo đơn: báo mã đơn, tổng tiền, hạn thanh toán và hỏi khách chọn chuyển khoản, ví điện tử hay thẻ quốc tế.
- Khách muốn sửa đơn chưa thanh toán: cancel_order với restore_cart=true, sau đó sửa giỏ.
- Tra cứu đơn không thuộc hội thoại này: xin mã đơn và số điện thoại nhận hàng.""",
    tools=[
        view_cart, add_to_cart, update_cart_item, set_checkout_info, apply_coupon, list_shipping_methods, place_order,
        get_order_status, list_my_orders, cancel_order, search_products, get_product_details, check_inventory,
    ],
)
