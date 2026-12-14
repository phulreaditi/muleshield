"""Database engine, session factory, and declarative base."""

import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BACKEND_DIR / "muleshield.db"
DATABASE_URL = os.getenv(
    "MULESHIELD_DATABASE_URL",
    f"sqlite:///{DEFAULT_DB_PATH.as_posix()}",
)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and ensure it is closed after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all database tables and ensure Level 2 nullable columns exist on legacy DBs."""
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _ensure_column("accounts", "ring_id", "VARCHAR(64)")
    _ensure_column("accounts", "eval_cohort", "VARCHAR(32)")
    _ensure_column("detection_results", "ml_score", "FLOAT")
    _ensure_column("detection_results", "ml_top_features", "JSON")


def _ensure_column(table_name: str, column_name: str, column_sql: str) -> None:
    """Add a missing nullable column to an existing SQLite table without losing data."""
    inspector = inspect(engine)
    if not inspector.has_table(table_name):
        return
    existing = {col["name"] for col in inspector.get_columns(table_name)}
    if column_name not in existing:
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_sql}"))
