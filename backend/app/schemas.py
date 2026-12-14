"""Pydantic request and response schemas for the MuleShield API."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Response schema for the health check endpoint."""

    status: str


class StatsResponse(BaseModel):
    """Aggregate platform statistics."""

    total_accounts: int
    total_transactions: int
    flagged_accounts: int
    total_flagged_amount: float


class MLFeatureContribution(BaseModel):
    """Single behavioral feature contribution for an account's ML score."""

    feature: str
    description: str
    value: float | None = None
    display_value: str
    contribution: float
    direction: str
    summary: str


class AccountRiskSummary(BaseModel):
    """Compact risk summary returned after detection or transaction creation."""

    account_id: str
    risk_score: int
    ml_score: float | None = None
    is_flagged: bool
    reasons: list[str]


class AccountSummary(BaseModel):
    """Account list item including risk metrics (excludes ground-truth is_mule)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    created_at: datetime
    account_type: str
    risk_score: int
    ml_score: float | None = None
    is_flagged: bool
    reasons_count: int


class PaginatedAccountsResponse(BaseModel):
    """Paginated list of accounts."""

    items: list[AccountSummary]
    total: int
    page: int
    page_size: int
    total_pages: int


class TransactionItem(BaseModel):
    """Serialized transaction record."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    sender_id: str
    receiver_id: str
    amount: float
    timestamp: datetime
    status: str


class PaginatedTransactionsResponse(BaseModel):
    """Paginated list of transactions."""

    items: list[TransactionItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class TransactionCreate(BaseModel):
    """Payload for creating a new transaction."""

    sender_id: str = Field(..., min_length=1, max_length=32)
    receiver_id: str = Field(..., min_length=1, max_length=32)
    amount: float = Field(..., gt=0)
    timestamp: datetime | None = None


class TransactionCreateResponse(BaseModel):
    """Response after creating a transaction and re-scoring affected accounts."""

    transaction: TransactionItem
    sender_risk: AccountRiskSummary
    receiver_risk: AccountRiskSummary


class AccountDetailResponse(BaseModel):
    """Detailed account view with detection reasons and recent transactions."""

    id: str
    name: str
    created_at: datetime
    account_type: str
    risk_score: int
    ml_score: float | None = None
    ml_top_features: list[MLFeatureContribution] = Field(default_factory=list)
    is_flagged: bool
    reasons: list[str]
    computed_at: datetime | None
    recent_transactions: list[TransactionItem]


class AlertItem(BaseModel):
    """Flagged account alert entry."""

    account_id: str
    name: str
    account_type: str
    created_at: datetime
    risk_score: int
    ml_score: float | None = None
    is_flagged: bool
    reasons: list[str]
    reasons_count: int
    computed_at: datetime


class AccountScoreResponse(BaseModel):
    """Side-by-side rule and ML score details for a single account."""

    account_id: str
    rule_score: int
    is_flagged_by_rules: bool
    rule_reasons: list[str]
    ml_score: float | None = None
    ml_available: bool
    ml_message: str
    top_contributing_features: list[MLFeatureContribution] = Field(default_factory=list)


class DetectionRunResponse(BaseModel):
    """Summary returned after recomputing detection across all accounts."""

    accounts_evaluated: int
    flagged_accounts: int
    reference_time: datetime
