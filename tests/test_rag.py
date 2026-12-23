import pytest
from sqlalchemy import update

from app.database.connection import session_scope
from app.database.models import FAQ, Product
from app.database.repositories import search_products
from app.rag.pipeline import ingest, search_knowledge
from app.rag.retriever import get_retriever
from app.schemas.product import ProductSearchParams
from scripts.eval_rag import evaluate

pytestmark = pytest.mark.usefixtures("vector_store")


def test_retrieval_quality():
    metrics = evaluate(k=5)
    assert metrics["hit@5"] >= 0.9
    assert metrics["hit@1"] >= 0.6


def test_dynamic_data_is_not_indexed():
    keys = {k for m in get_retriever().metadatas for k in m}
    assert not keys & {"price", "base_price", "stock", "quantity", "discount_percent"}


def test_knowledge_search_excludes_products():
    assert all(h.metadata["type"] != "product" for h in search_knowledge("áo sơ mi trắng", 10))


def test_metadata_filter_limits_products():
    hits = get_retriever().search("áo đẹp", 10, types=["product"], product_ids=[1, 2, 3])
    assert {h.metadata["product_id"] for h in hits} <= {1, 2, 3} and hits
    assert get_retriever().search("áo", 5, types=["product"], product_ids=[]) == []


def test_reingest_is_incremental():
    assert ingest()["embedded"] == 0
    with session_scope() as session:
        session.execute(update(FAQ).where(FAQ.id == 1).values(answer="Câu trả lời mới về đặt hàng xyzabc."))
        session.execute(update(Product).where(Product.id == 1).values(is_active=False))
    result = ingest()
    assert (result["embedded"], result["deleted"]) == (1, 1)
    assert any("xyzabc" in h.text for h in search_knowledge("Làm sao để đặt hàng xyzabc?"))
    with session_scope() as session:
        session.execute(update(Product).where(Product.id == 1).values(is_active=True))
    ingest()


def test_product_search_falls_back_when_vector_store_fails(monkeypatch):
    def broken():
        raise RuntimeError("hỏng")
    monkeypatch.setattr("app.rag.retriever.get_retriever", broken)
    with session_scope() as session:
        assert search_products(session, ProductSearchParams(query="áo sơ mi"))
