"""Transaction listing and creation endpoints."""

import math
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Account, DetectionResult, Transaction
from app.schemas import (
    AccountRiskSummary,
    PaginatedTransactionsResponse,
    TransactionCreate,
    TransactionCreateResponse,
    TransactionItem,
)
from app.services.detection import run_detection_for_accounts

router = APIRouter(tags=["transactions"])


@router.get("/transactions", response_model=PaginatedTransactionsResponse)
def list_transactions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    account_id: str | None = Query(None),
    db: Session = Depends(get_db),
) -> PaginatedTransactionsResponse:
    """Return paginated transactions sorted newest first, optionally filtered by account_id."""
    query = db.query(Transaction)
    if account_id is not None and account_id.strip():
        clean_id = account_id.strip()
        query = query.filter(
            or_(
                Transaction.sender_id == clean_id,
                Transaction.receiver_id == clean_id,
            )
        )

    total = query.count()
    total_pages = max(1, math.ceil(total / page_size))

    rows = (
        query.order_by(Transaction.timestamp.desc(), Transaction.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return PaginatedTransactionsResponse(
        items=[TransactionItem.model_validate(tx) for tx in rows],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


def _get_risk_summary(db: Session, account_id: str) -> AccountRiskSummary:
    """Fetch persisted DetectionResult for an account as an AccountRiskSummary."""
    result = (
        db.query(DetectionResult)
        .filter(DetectionResult.account_id == account_id)
        .first()
    )
    if result is None:
        return AccountRiskSummary(
            account_id=account_id,
            risk_score=0,
            ml_score=None,
            is_flagged=False,
            reasons=[],
        )
    return AccountRiskSummary(
        account_id=account_id,
        risk_score=result.risk_score,
        ml_score=result.ml_score,
        is_flagged=result.is_flagged,
        reasons=list(result.reasons or []),
    )


@router.post(
    "/transactions",
    response_model=TransactionCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_transaction(
    payload: TransactionCreate,
    db: Session = Depends(get_db),
) -> TransactionCreateResponse:
    """Create a transaction, re-run detection for sender and receiver, and return updated risk."""
    sender_id = payload.sender_id.strip()
    receiver_id = payload.receiver_id.strip()

    if sender_id == receiver_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="sender_id and receiver_id must be different accounts.",
        )

    sender = db.query(Account).filter(Account.id == sender_id).first()
    if sender is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Sender account '{sender_id}' not found.",
        )

    receiver = db.query(Account).filter(Account.id == receiver_id).first()
    if receiver is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Receiver account '{receiver_id}' not found.",
        )

    if payload.timestamp is not None:
        tx_timestamp = payload.timestamp.replace(tzinfo=None, microsecond=0)
    else:
        latest_ts = db.query(func.max(Transaction.timestamp)).scalar()
        if latest_ts is not None:
            tx_timestamp = latest_ts + timedelta(seconds=1)
        else:
            tx_timestamp = datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)

    tx = Transaction(
        sender_id=sender_id,
        receiver_id=receiver_id,
        amount=round(payload.amount, 2),
        timestamp=tx_timestamp,
        status="completed",
    )
    db.add(tx)
    db.commit()
    db.refresh(tx)

    run_detection_for_accounts(db, account_ids=[sender_id, receiver_id])

    return TransactionCreateResponse(
        transaction=TransactionItem.model_validate(tx),
        sender_risk=_get_risk_summary(db, sender_id),
        receiver_risk=_get_risk_summary(db, receiver_id),
    )
