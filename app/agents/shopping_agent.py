"""Shopping Agent: advice, product search, outfit matching, stock checks and promotions."""
from langchain_core.tools import tool

from app.agents.base import AgentSpec
from app.rag.pipeline import format_context, search_knowledge
from app.tools.inventory_tools import check_inventory
from app.tools.product_tools import get_current_offers, get_product_details, list_catalog, search_products


@tool
def search_style_guide(query: str) -> str:
    """Look up the store's styling guide, size charts and fabric care instructions."""
    return format_context(search_knowledge(query, 4))


SHOPPING_AGENT = AgentSpec(
    name="shopping",
    instructions="""Nhiệm vụ: tư vấn và tìm sản phẩm.
- Luôn gọi search_products trước khi giới thiệu sản phẩm; chỉ giới thiệu sản phẩm có trong kết quả, giữ nguyên tên.
- Chuyển yêu cầu thành bộ lọc: danh mục, màu, size, giới tính, khoảng giá ("dưới 500k" là max_price=500000). Phong cách, dịp mặc, chất liệu đưa vào query.
- Tận dụng thông tin khách trong NGỮ CẢNH (size, ngân sách, phong cách). Khi khách nhắc "cái đó", "mẫu thứ hai", hãy đối chiếu với hội thoại và SẢN PHẨM VỪA XEM.
- Nếu yêu cầu quá chung chung, vẫn gợi ý vài mẫu rồi hỏi thêm MỘT câu để thu hẹp.
- Phối đồ: tham khảo search_style_guide, rồi tìm từng món bằng search_products riêng.
- Hỏi về số lượng còn: dùng check_inventory. Hỏi về khuyến mãi, mã giảm giá: dùng get_current_offers.
- Giới thiệu tối đa 4 mẫu, mỗi mẫu một dòng gồm tên, giá và lý do phù hợp. Kết thúc bằng gợi ý bước tiếp theo.""",
    tools=[search_products, get_product_details, check_inventory, get_current_offers, list_catalog, search_style_guide],
)
