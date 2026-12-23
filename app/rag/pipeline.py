"""Wires the RAG steps together.

    python -m app.rag.pipeline ingest             # load / sync documents into the vector store
    python -m app.rag.pipeline search "đổi trả"   # show retrieval results
    python -m app.rag.pipeline ask "đổi trả"      # retrieve + generate an answer with the LLM

The API server keeps the BM25 index in memory, so restart it after ingesting.
"""
import argparse

from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings
from app.database.connection import session_scope
from app.rag.chunking import chunk_documents
from app.rag.ingestion import load_all
from app.rag.retriever import Hit, get_collection, get_retriever, index_chunks

KNOWLEDGE_TYPES = ("policy", "guide", "faq", "category")

GROUNDED_PROMPT = (
    "Bạn là trợ lý của cửa hàng thời trang. Chỉ trả lời dựa trên TÀI LIỆU. "
    "Nếu tài liệu không có thông tin, nói rõ là chưa có thông tin và đề nghị liên hệ hotline."
)


def ingest() -> dict[str, int]:
    cfg = get_settings()
    with session_scope() as session:
        documents = load_all(session)
    return index_chunks(chunk_documents(documents, cfg.chunk_size, cfg.chunk_overlap))


def ensure_ingested() -> None:
    if get_collection().count() == 0:
        ingest()


def search_knowledge(query: str, k: int | None = None) -> list[Hit]:
    return get_retriever().search(query, k or get_settings().retrieval_top_k, types=KNOWLEDGE_TYPES)


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] ({h.metadata['type']}) {h.text}" for i, h in enumerate(hits, 1)) or "(không tìm thấy)"


def answer(question: str) -> str:
    """Single-turn RAG, independent of LangGraph; handy for quality evaluation."""
    from app.llm.factory import get_llm, invoke_llm, message_text

    context = format_context(search_knowledge(question))
    return message_text(invoke_llm(get_llm(), [
        SystemMessage(GROUNDED_PROMPT), HumanMessage(f"TÀI LIỆU:\n{context}\n\nCÂU HỎI: {question}"),
    ]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["ingest", "search", "ask"])
    parser.add_argument("query", nargs="?")
    args = parser.parse_args()
    if args.command == "ingest":
        print(ingest())
    elif not args.query:
        parser.error("cần nhập câu hỏi")
    elif args.command == "search":
        print(format_context(search_knowledge(args.query)))
    else:
        print(answer(args.query))


if __name__ == "__main__":
    main()
