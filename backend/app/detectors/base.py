"""Base detector interface and shared detection data structures."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class AccountSnapshot:
    """Detector-safe account metadata (intentionally excludes ground-truth labels)."""

    id: str
    name: str
    created_at: datetime
    account_type: str


@dataclass(frozen=True)
class TransactionSnapshot:
    """Lightweight transaction representation passed to detectors."""

    id: int
    sender_id: str
    receiver_id: str
    amount: float
    timestamp: datetime
    status: str = "completed"


@dataclass(frozen=True)
class DetectorContext:
    """Shared context across all account evaluations in a detection pass."""

    reference_time: datetime
    all_transactions: list[TransactionSnapshot] = field(default_factory=list)


@dataclass(frozen=True)
class DetectorOutput:
    """Standard output produced by any detector for a single account."""

    points: int
    reasons: list[str]


class Detector(ABC):
    """Abstract base class for fraud detectors (rules, ML, graph, etc.)."""

    name: str = "base"

    @abstractmethod
    def evaluate(
        self,
        account: AccountSnapshot,
        account_transactions: list[TransactionSnapshot],
        context: DetectorContext,
    ) -> DetectorOutput:
        """Return risk points and human-readable reasons for one account."""
