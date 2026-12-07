"""Alerts and full-batch detection endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Account, DetectionResult
from app.schemas import AlertItem, DetectionRunResponse
from app.services.detection import run_detection_for_accounts

router = APIRouter(tags=["alerts"])


@router.get("/alerts", response_model=list[AlertItem])
def list_alerts(db: Session = Depends(get_db)) -> list[AlertItem]:
    """Return all flagged accounts sorted by risk_score descending."""
    rows = (
        db.query(DetectionResult, Account)
        .join(Account, DetectionResult.account_id == Account.id)
        .filter(DetectionResult.is_flagged.is_(True))
        .order_by(DetectionResult.risk_score.desc(), Account.id.asc())
        .all()
    )

    return [
        AlertItem(
            account_id=account.id,
            name=account.name,
            account_type=account.account_type,
            created_at=account.created_at,
            risk_score=result.risk_score,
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
