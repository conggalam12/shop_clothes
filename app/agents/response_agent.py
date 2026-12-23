"""Response Agent: produces the final reply to the customer.

- One agent ran: keep its answer as is, avoiding an extra LLM call and the risk of altering figures.
- Several agents ran: the LLM merges their answers into one coherent reply.
- No agent ran (greetings, out of scope): the LLM replies directly.
"""
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from app.agents.base import AgentSpec
from app.llm.factory import LLMUnavailableError, invoke_llm, message_text

CHITCHAT_AGENT = AgentSpec(
    name="chitchat",
    instructions="""Nhiệm vụ: đáp lại lời chào, cảm ơn hoặc câu hỏi ngoài phạm vi.
- Trả lời 1-2 câu, giới thiệu ngắn gọn bạn có thể tư vấn đồ, tra cứu chính sách, đặt hàng và thanh toán.
- Câu hỏi không liên quan cửa hàng: lịch sự từ chối và dẫn về việc mua sắm.
- Không nêu sản phẩm, giá hay khuyến mãi cụ thể.""",
)

MERGE_PROMPT = """Gộp các phần trả lời dưới đây thành một tin nhắn tiếng Việt liền mạch gửi khách.
Giữ nguyên mọi tên sản phẩm, giá tiền, mã đơn và điều kiện. Không thêm thông tin mới, không lặp lại lời chào."""


def merge(llm: Runnable, question: str, results: list[str]) -> str:
    parts = "\n\n".join(f"--- Phần {i} ---\n{r}" for i, r in enumerate(results, 1))
    try:
        text = message_text(invoke_llm(llm, [
            SystemMessage(MERGE_PROMPT), HumanMessage(f"Khách hỏi: {question}\n\n{parts}"),
        ]))
    except LLMUnavailableError:
        text = ""
    return text or "\n\n".join(results)


def chitchat(llm: Runnable, store: str, context: str, history: list[BaseMessage]) -> str:
    reply = invoke_llm(llm, [SystemMessage(CHITCHAT_AGENT.system_prompt(store, context)), *history])
    return message_text(reply) or "Chào bạn, mình có thể giúp bạn tìm đồ, đặt hàng hoặc tra cứu chính sách cửa hàng."
