"""ML scoring and model evaluation metrics endpoints."""

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.database import get_db
from app.detectors.base import AccountSnapshot, TransactionSnapshot
from app.detectors.ml import DEFAULT_MODEL_PATH, MLDetector
from app.ml.evaluate import ARTIFACTS_DIR
from app.models import Account, DetectionResult, Transaction
from app.schemas import AccountScoreResponse, MLFeatureContribution
from app.services.detection import get_reference_time

router = APIRouter(tags=["ml"])


def get_model_path() -> Path:
    """Dependency returning the path to the serialized ML model artifact."""
    return DEFAULT_MODEL_PATH


def get_artifacts_dir() -> Path:
    """Dependency returning the directory containing ML evaluation JSON artifacts."""
    return ARTIFACTS_DIR


@router.get("/score/{account_id}", response_model=AccountScoreResponse)
def get_account_score(
    account_id: str,
    db: Session = Depends(get_db),
    model_path: Path = Depends(get_model_path),
) -> AccountScoreResponse:
    """Return rule score, ML score, and top contributing features for an account."""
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
    rule_score = result.risk_score if result else 0
    is_flagged = result.is_flagged if result else False
    rule_reasons = list(result.reasons or []) if result else []

    detector = MLDetector(model_path=model_path)
    if not detector.is_available:
        return AccountScoreResponse(
            account_id=account.id,
            rule_score=rule_score,
            is_flagged_by_rules=is_flagged,
            rule_reasons=rule_reasons,
            ml_score=None,
            ml_available=False,
            ml_message=detector.load_error or "ML model not available.",
            top_contributing_features=[],
        )

    tx_rows = (
        db.query(Transaction)
        .filter(
            or_(
                Transaction.sender_id == account.id,
                Transaction.receiver_id == account.id,
            )
        )
        .all()
    )
    tx_snaps = [
        TransactionSnapshot(
            id=tx.id,
            sender_id=tx.sender_id,
            receiver_id=tx.receiver_id,
            amount=float(tx.amount),
            timestamp=tx.timestamp,
            status=tx.status,
        )
        for tx in tx_rows
    ]
    acc_snap = AccountSnapshot(
        id=account.id,
        name=account.name,
        created_at=account.created_at,
        account_type=account.account_type,
    )
    ref_time = get_reference_time(db)
    ml_score, top_feats = detector.score_account(acc_snap, tx_snaps, as_of_time=ref_time, top_k=5)

    return AccountScoreResponse(
        account_id=account.id,
        rule_score=rule_score,
        is_flagged_by_rules=is_flagged,
        rule_reasons=rule_reasons,
        ml_score=ml_score,
        ml_available=True,
        ml_message=f"Scored with XGBoost model (trailing {detector.window_days}-day behavioral window).",
        top_contributing_features=[MLFeatureContribution(**f) for f in top_feats],
    )


@router.get("/model/metrics")
def get_model_metrics(
    artifacts_dir: Path = Depends(get_artifacts_dir),
) -> dict[str, Any]:
    """Return saved model evaluation metrics, comparison table, PR curves, and feature importance."""
    metrics_path = artifacts_dir / "metrics.json"
    if not metrics_path.exists():
        return {
            "available": False,
            "message": "Model metrics not found. Run `python -m app.ml.train` to train and evaluate models.",
            "models": None,
            "feature_importance": [],
            "pr_curves": {},
        }

    metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))
    pr_curves_path = artifacts_dir / "pr_curves.json"
    if pr_curves_path.exists():
        pr_curves = json.loads(pr_curves_path.read_text(encoding="utf-8"))
    else:
        pr_curves = {
            key: metrics_data.get("models", {}).get(key, {}).get("pr_curve", [])
            for key in ("rules", "logistic_regression", "xgboost")
        }

    comparison_table = [
        {
            "key": key,
            "label": label,
            **metrics_data["models"][key],
        }
        for key, label in (
            ("rules", "Level 1 Rules"),
            ("logistic_regression", "Logistic Regression"),
            ("xgboost", "XGBoost"),
        )
        if key in metrics_data.get("models", {})
    ]

    return {
        "available": True,
        "message": "Loaded saved evaluation metrics.",
        "comparison_table": comparison_table,
        "pr_curves": pr_curves,
        **metrics_data,
    }
