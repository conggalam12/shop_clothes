"""SQLAlchemy engine and sessions shared by the whole application."""
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


@lru_cache
def get_engine() -> Engine:
    return create_engine(
        get_settings().database_url,
        pool_size=10,
        max_overflow=20,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5},
    )


@contextmanager
def session_scope() -> Iterator[Session]:
    """One transaction: commits on success, rolls back on error."""
    session = sessionmaker(get_engine(), expire_on_commit=False)()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def conversation_lock(conversation_id: str) -> Iterator[bool]:
    """Per-conversation advisory lock that keeps two requests from running the same workflow.

    Also works across multiple workers. Yields False if the conversation is busy.
"""
    with get_engine().connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        key = {"k": conversation_id}
        acquired = conn.execute(text("SELECT pg_try_advisory_lock(hashtextextended(:k, 0))"), key).scalar()
        try:
            yield bool(acquired)
        finally:
            if acquired:
                conn.execute(text("SELECT pg_advisory_unlock(hashtextextended(:k, 0))"), key)


def ping() -> None:
    with get_engine().connect() as conn:
        conn.execute(text("SELECT 1"))
