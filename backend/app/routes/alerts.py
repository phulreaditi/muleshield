"""Alerts and full-batch detection endpoints."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy import case, func
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Account, DetectionResult
from app.schemas import AlertItem, DetectionRunResponse
from app.services.detection import run_detection_for_accounts

router = APIRouter(tags=["alerts"])


@router.get("/alerts", response_model=list[AlertItem])
def list_alerts(
    sort_by: Literal["rule", "ml"] = Query("rule"),
    db: Session = Depends(get_db),
) -> list[AlertItem]:
    """Return all flagged accounts sorted by rule risk_score or ml_score descending."""
    if sort_by == "ml":
        order_clauses = (
            case((DetectionResult.ml_score.is_(None), 1), else_=0).asc(),
            func.coalesce(DetectionResult.ml_score, -1.0).desc(),
            DetectionResult.risk_score.desc(),
            Account.id.asc(),
        )
    else:
        order_clauses = (
            DetectionResult.risk_score.desc(),
            Account.id.asc(),
        )

    rows = (
        db.query(DetectionResult, Account)
        .join(Account, DetectionResult.account_id == Account.id)
        .filter(DetectionResult.is_flagged.is_(True))
        .order_by(*order_clauses)
        .all()
    )

    return [
        AlertItem(
            account_id=account.id,
            name=account.name,
            account_type=account.account_type,
            created_at=account.created_at,
            risk_score=result.risk_score,
            ml_score=result.ml_score,
            is_flagged=result.is_flagged,
            reasons=list(result.reasons or []),
            reasons_count=len(result.reasons or []),
            computed_at=result.computed_at,
        )
        for result, account in rows
    ]


@router.post("/detection/run", response_model=DetectionRunResponse)
def run_full_detection(db: Session = Depends(get_db)) -> DetectionRunResponse:
    """Recompute fraud detection scores for all accounts in the database."""
    evaluated, flagged, ref_time = run_detection_for_accounts(db)
    return DetectionRunResponse(
        accounts_evaluated=evaluated,
        flagged_accounts=flagged,
        reference_time=ref_time,
    )
