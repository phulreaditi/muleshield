"""SQLAlchemy ORM models for MuleShield."""

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class Account(Base):
    """Represents a UPI-style user or merchant account."""

    __tablename__ = "accounts"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    account_type: Mapped[str] = mapped_column(String(32), nullable=False, default="individual")
    # Ground-truth evaluation metadata only; detectors and features must never read these columns.
    is_mule: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ring_id: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None, index=True)
    eval_cohort: Mapped[str | None] = mapped_column(String(32), nullable=True, default=None)

    detection_result: Mapped["DetectionResult | None"] = relationship(
        "DetectionResult",
        back_populates="account",
        uselist=False,
        cascade="all, delete-orphan",
    )


class Transaction(Base):
    """Represents a peer-to-peer or peer-to-merchant payment."""

    __tablename__ = "transactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sender_id: Mapped[str] = mapped_column(String(32), ForeignKey("accounts.id"), nullable=False, index=True)
    receiver_id: Mapped[str] = mapped_column(String(32), ForeignKey("accounts.id"), nullable=False, index=True)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")


class DetectionResult(Base):
    """Stores the latest aggregated risk evaluation for an account."""

    __tablename__ = "detection_results"

    account_id: Mapped[str] = mapped_column(String(32), ForeignKey("accounts.id"), primary_key=True)
    risk_score: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ml_score: Mapped[float | None] = mapped_column(Float, nullable=True, default=None)
    ml_top_features: Mapped[list[dict] | None] = mapped_column(JSON, nullable=True, default=None)
    is_flagged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reasons: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    computed_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)

    account: Mapped[Account] = relationship("Account", back_populates="detection_result")
