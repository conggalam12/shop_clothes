"""RAG steps 1-2: collect data from the database and documents, then clean it.

Prices, stock, promotions and order status are NOT put in the vector store. They are dynamic data that
agents must always query directly from the database through tools.
"""
import re
import unicodedata

from langchain_core.documents import Document
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import DOCUMENTS_DIR
from app.database.models import FAQ, Category, Product, StorePolicy


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _doc(doc_id: str, text: str, doc_type: str, title: str, **metadata) -> Document:
    return Document(id=doc_id, page_content=clean_text(text), metadata={"type": doc_type, "title": title, **metadata})


def load_products(session: Session) -> list[Document]:
    products = session.scalars(select(Product).where(Product.is_active)).unique()
    return [
        _doc(f"product-{p.id}", f"{p.name}. {p.description}", "product", p.name, product_id=p.id,
             category=p.category.name, brand=p.brand.name, gender=p.gender)
        for p in products
    ]


def load_categories(session: Session) -> list[Document]:
    return [
        _doc(f"category-{c.id}", f"Danh mục {c.name}: {c.description}", "category", c.name)
        for c in session.scalars(select(Category))
    ]


def load_policies(session: Session) -> list[Document]:
    return [_doc(f"policy-{p.policy_type}", p.content, "policy", p.title) for p in session.scalars(select(StorePolicy))]


def load_faqs(session: Session) -> list[Document]:
    return [
        _doc(f"faq-{f.id}", f"Hỏi: {f.question}\nĐáp: {f.answer}", "faq", f.question, topic=f.topic)
        for f in session.scalars(select(FAQ))
    ]


def load_guides() -> list[Document]:
    docs = []
    for path in sorted((DOCUMENTS_DIR / "guides").glob("*.md")):
        content = path.read_text(encoding="utf-8")
        docs.append(_doc(f"guide-{path.stem}", content, "guide", content.splitlines()[0].lstrip("# ")))
    return docs


def load_all(session: Session) -> list[Document]:
    return [
        *load_policies(session), *load_guides(), *load_faqs(session), *load_categories(session), *load_products(session)
    ]
