"""SQLAlchemy engine and session plumbing.

SQLite by default (the report targets a PFE); swapping to PostgreSQL is a DATABASE_URL change
because nothing below assumes SQLite beyond the connect_args guard.
"""

from collections.abc import Iterator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


class Base(DeclarativeBase):
    pass


def _engine_kwargs(url: str) -> dict:
    if url.startswith("sqlite"):
        # FastAPI serves requests on a threadpool; SQLite needs this to be shared across them.
        return {"connect_args": {"check_same_thread": False}}
    return {}


settings.ensure_dirs()
engine = create_engine(settings.sqlalchemy_url, **_engine_kwargs(settings.sqlalchemy_url))
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_all() -> None:
    from app import models  # noqa: F401  (register mappers before create_all)

    Base.metadata.create_all(bind=engine)
