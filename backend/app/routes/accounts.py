"""Account and platform statistics endpoints."""

import math
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import case, func, or_
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Account, DetectionResult, Transaction
from app.schemas import (
    AccountDetailResponse,
    AccountSummary,
    PaginatedAccountsResponse,
    StatsResponse,
    TransactionItem,
)

router = APIRouter(tags=["accounts"])


@router.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)) -> StatsResponse:
    """Return overall counts of accounts, transactions, flagged accounts, and flagged volume."""
    total_accounts = db.query(func.count(Account.id)).scalar() or 0
    total_transactions = db.query(func.count(Transaction.id)).scalar() or 0

    flagged_ids = [
        row[0]
        for row in db.query(DetectionResult.account_id)
        .filter(DetectionResult.is_flagged.is_(True))
        .all()
    ]
    flagged_accounts = len(flagged_ids)

    total_flagged_amount = 0.0
    if flagged_ids:
        total_flagged_amount = float(
            db.query(func.coalesce(func.sum(Transaction.amount), 0.0))
            .filter(
                or_(
                    Transaction.sender_id.in_(flagged_ids),
                    Transaction.receiver_id.in_(flagged_ids),
                )
            )
            .scalar()
            or 0.0
        )

    return StatsResponse(
        total_accounts=total_accounts,
        total_transactions=total_transactions,
        flagged_accounts=flagged_accounts,
        total_flagged_amount=round(total_flagged_amount, 2),
    )


@router.get("/accounts", response_model=PaginatedAccountsResponse)
def list_accounts(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    sort_by: Literal["rule", "ml"] = Query("rule"),
    db: Session = Depends(get_db),
) -> PaginatedAccountsResponse:
    """Return paginated accounts sorted by rule risk_score or ml_score descending."""
    total = db.query(func.count(Account.id)).scalar() or 0
    total_pages = max(1, math.ceil(total / page_size))

    if sort_by == "ml":
        order_clauses = (
            case((DetectionResult.ml_score.is_(None), 1), else_=0).asc(),
            func.coalesce(DetectionResult.ml_score, -1.0).desc(),
            func.coalesce(DetectionResult.risk_score, 0).desc(),
            Account.id.asc(),
        )
    else:
        order_clauses = (
            func.coalesce(DetectionResult.risk_score, 0).desc(),
            Account.id.asc(),
        )

    rows = (
        db.query(Account, DetectionResult)
        .outerjoin(DetectionResult, Account.id == DetectionResult.account_id)
        .order_by(*order_clauses)
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    items = [
        AccountSummary(
            id=account.id,
            name=account.name,
            created_at=account.created_at,
            account_type=account.account_type,
            risk_score=result.risk_score if result else 0,
            ml_score=result.ml_score if result else None,
            is_flagged=result.is_flagged if result else False,
            reasons_count=len(result.reasons) if result and result.reasons else 0,
        )
        for account, result in rows
    ]

    return PaginatedAccountsResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/accounts/{account_id}", response_model=AccountDetailResponse)
def get_account_detail(
    account_id: str,
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> AccountDetailResponse:
    """Return details, risk reasons, and recent incoming/outgoing transactions for an account."""
    account = db.query(Account).filter(Account.id == account_id).first()
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Account '{account_id}' not found.",
        )

    result = (
        db.query(DetectionResult)
        .filter(DetectionResult.account_id == account_id)
        .first()
    )

    recent_txs = (
        db.query(Transaction)
        .filter(
            or_(
                Transaction.sender_id == account_id,
                Transaction.receiver_id == account_id,
            )
        )
        .order_by(Transaction.timestamp.desc(), Transaction.id.desc())
        .limit(limit)
        .all()
    )

    return AccountDetailResponse(
        id=account.id,
        name=account.name,
        created_at=account.created_at,
        account_type=account.account_type,
        risk_score=result.risk_score if result else 0,
        ml_score=result.ml_score if result else None,
        ml_top_features=list(result.ml_top_features) if result and result.ml_top_features else [],
        is_flagged=result.is_flagged if result else False,
        reasons=list(result.reasons) if result and result.reasons else [],
        computed_at=result.computed_at if result else None,
        recent_transactions=[TransactionItem.model_validate(tx) for tx in recent_txs],
    )
