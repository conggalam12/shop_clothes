"""FastAPI entry point:  uvicorn app.main:app"""
import logging
import threading
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from langchain_core.language_models import BaseChatModel

from app.api import pages, routes
from app.config import get_settings
from app.database.connection import get_engine, session_scope
from app.database.repositories import ShopError
from app.database.seed import create_schema
from app.graph.workflow import build_workflow, open_checkpoint_pool, postgres_checkpointer
from app.llm.factory import LLMError
from app.services.chat import ChatService, ConversationBusy, StaleConfirmation
from app.services.orders import expire_orders

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

EXPIRE_INTERVAL_SECONDS = 60


def _expire_loop(stop: threading.Event) -> None:
    while not stop.wait(EXPIRE_INTERVAL_SECONDS):
        try:
            with session_scope() as session:
                if count := expire_orders(session):
                    logger.info("Đã huỷ %d đơn quá hạn thanh toán", count)
        except Exception:
            logger.exception("Lỗi khi huỷ đơn quá hạn")


def _warm_up_rag() -> None:
    try:
        from app.rag.pipeline import ensure_ingested
        from app.rag.retriever import get_retriever

        ensure_ingested()
        get_retriever()
    except Exception:
        logger.exception("RAG chưa sẵn sàng; tìm sản phẩm sẽ dùng từ khoá cho tới khi được khắc phục")


def create_app(llm: BaseChatModel | None = None) -> FastAPI:
    """llm is for testing only; normally the LLM comes from app.llm.factory.get_llm()."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        create_schema(get_engine())
        pool = open_checkpoint_pool()
        app.state.chat = ChatService(build_workflow(postgres_checkpointer(pool), llm))
        _warm_up_rag()
        stop = threading.Event()
        threading.Thread(target=_expire_loop, args=(stop,), daemon=True, name="expire-orders").start()
        yield
        stop.set()
        pool.close()

    app = FastAPI(title="AI Shopping Agent", version="1.0.0", lifespan=lifespan)
    app.include_router(routes.router)
    app.include_router(pages.router)
    if get_settings().payment_gateway == "mock":
        app.include_router(pages.sandbox_router)

    def handler(status: int, detail: Callable[[Exception], str]):
        def respond(_, exc: Exception) -> JSONResponse:
            return JSONResponse({"detail": detail(exc)}, status)
        return respond

    def llm_error(_, exc: Exception) -> JSONResponse:
        logger.error("LLM lỗi: %s", exc)
        return JSONResponse({"detail": "Trợ lý AI đang gián đoạn, vui lòng thử lại sau ít phút."}, 503)

    app.add_exception_handler(ShopError, handler(404, str))
    app.add_exception_handler(ConversationBusy, handler(409, lambda _: "Mình đang xử lý tin nhắn trước, bạn chờ một chút nhé."))
    app.add_exception_handler(StaleConfirmation, handler(409, lambda _: "Yêu cầu xác nhận này không còn hiệu lực."))
    app.add_exception_handler(LLMError, llm_error)
    return app


app = create_app()
