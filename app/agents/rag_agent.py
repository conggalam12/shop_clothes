"""RAG Agent: answers questions about policies, guides and FAQs from the store's documents."""
from langchain_core.tools import tool

from app.agents.base import AgentSpec
from app.rag.pipeline import format_context, search_knowledge
from app.tools.order_tools import list_shipping_methods
from app.tools.product_tools import get_current_offers


@tool
def search_store_documents(query: str) -> str:
    """Search the policies, guides and FAQs further when the documents already provided are not enough to answer."""
    return format_context(search_knowledge(query))


def _retrieve(query: str) -> str:
    # Retrieve up front instead of relying on small models remembering to call the tool.
    return f"TÀI LIỆU LIÊN QUAN:\n{format_context(search_knowledge(query))}"


RAG_AGENT = AgentSpec(
    name="rag",
    instructions="""Nhiệm vụ: trả lời câu hỏi về chính sách, hướng dẫn, chọn size, bảo quản và thông tin cửa hàng.
- Chỉ trả lời dựa trên TÀI LIỆU LIÊN QUAN hoặc kết quả search_store_documents. Trả lời thẳng vào câu hỏi trước, chi tiết sau.
- Nếu tài liệu không có câu trả lời, nói rõ là chưa có thông tin và mời khách gọi hotline 1900 0000 (8h-21h). Không suy đoán.
- Phí và thời gian giao hàng cụ thể: dùng list_shipping_methods. Khuyến mãi đang chạy: dùng get_current_offers.""",
    tools=[search_store_documents, list_shipping_methods, get_current_offers],
    extra_context=_retrieve,
)
