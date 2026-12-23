"""Tests run against a real PostgreSQL.

By default a temporary cluster is started with the `pgserver` package. To use another server, set TEST_DATABASE_URL
(the database name must contain "test" because all tables are dropped and recreated).
"""
import os
import socket
import tempfile
from pathlib import Path

import pytest

_tmp = tempfile.TemporaryDirectory(prefix="shop_agent_test_", ignore_cleanup_errors=True)
TMP = Path(_tmp.name)
EXTERNAL_DB = os.environ.get("TEST_DATABASE_URL")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# Must be set before importing app; environment variables take precedence over .env.
os.environ.update({
    "DATABASE_URL": EXTERNAL_DB or f"postgresql+psycopg://shop:shop@127.0.0.1:{_free_port()}/shop_test",
    "CHROMA_PATH": str(TMP / "chroma"), "APP_ENV": "development", "PAYMENT_GATEWAY": "mock",
    "PAYMENT_WEBHOOK_SECRET": "test-secret", "PUBLIC_BASE_URL": "http://testserver",
    "LLM_MODE": "api", "API_PROVIDER": "openai", "OPENAI_API_KEY": "test-key",
})

from sqlalchemy import select  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402

from app.database.connection import get_engine, session_scope  # noqa: E402
from app.database.models import Conversation, Inventory, Product, ProductVariant  # noqa: E402
from app.database.seed import seed_database  # noqa: E402
from tests.fakes import ScriptedLLM  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def database():
    url = make_url(os.environ["DATABASE_URL"])
    assert "test" in url.database, "Tên database kiểm thử phải chứa 'test'"
    if not EXTERNAL_DB:
        from scripts.dev_postgres import start, stop
        start(url, TMP / "pg")
    counts = seed_database(get_engine(), reset=True, scale=0.1)
    yield counts
    get_engine().dispose()
    if not EXTERNAL_DB:
        stop(TMP / "pg")


@pytest.fixture(scope="session")
def vector_store(database):
    from app.rag.pipeline import ingest
    return ingest()


@pytest.fixture
def conversation() -> str:
    import uuid
    cid = uuid.uuid4().hex
    with session_scope() as session:
        session.add(Conversation(id=cid))
    return cid


@pytest.fixture
def make_variant():
    """Create a dedicated product for each test so tests do not depend on random data."""
    def make(price: int = 200_000, stock: tuple[int, ...] = (10,), color: str = "Đen", size: str = "M") -> ProductVariant:
        with session_scope() as session:
            base = session.scalar(select(Product).limit(1))
            product = Product(
                name=f"Áo kiểm thử {os.urandom(4).hex()}", category_id=base.category_id, brand_id=base.brand_id,
                gender="unisex", material="Cotton", style="casual", occasion="dạo phố", description="Dùng cho kiểm thử",
                base_price=price, search_text="ao kiem thu",
            )
            from app.utils import norm
            variant = ProductVariant(sku=os.urandom(8).hex(), color=color, color_norm=norm(color), size=size, price_delta=0)
            variant.inventory = [Inventory(warehouse=f"Kho {i}", quantity=q, reserved=0) for i, q in enumerate(stock)]
            product.variants = [variant]
            session.add(product)
            session.flush()
            return variant
    return make


@pytest.fixture(autouse=True)
def no_promotions(request, database):
    """Disable promotions for tests that check totals (marked with @pytest.mark.no_promotions)."""
    if not request.node.get_closest_marker("no_promotions"):
        yield
        return
    from sqlalchemy import update

    from app.database.models import Promotion
    with session_scope() as session:
        ids = list(session.scalars(select(Promotion.id).where(Promotion.is_active)))
        session.execute(update(Promotion).values(is_active=False))
    yield
    with session_scope() as session:
        session.execute(update(Promotion).where(Promotion.id.in_(ids)).values(is_active=True))


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()
