"""Integration tests for Level 2 ML API endpoints and graceful fallback behavior."""

from collections.abc import Generator
from datetime import datetime, timedelta
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool
from xgboost import XGBClassifier

from app.database import Base, get_db
from app.main import app
from app.ml.features import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS
from app.models import Account, DetectionResult, Transaction
from app.routes.ml import get_artifacts_dir, get_model_path
from app.services.detection import run_detection_for_accounts

SEED_TIME = datetime(2026, 12, 7, 10, 0, 0)


@pytest.fixture()
def ml_test_env(tmp_path: Path) -> Generator[tuple[TestClient, sessionmaker, Path, Path], None, None]:
    """Create isolated DB + temporary model/artifacts directory (initially empty)."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    missing_model_path = tmp_path / "model.joblib"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_model_path] = lambda: missing_model_path
    app.dependency_overrides[get_artifacts_dir] = lambda: artifacts_dir

    with TestingSessionLocal() as db:
        accounts = [
            Account(id="ACC0001", name="Alice", created_at=SEED_TIME - timedelta(days=30), account_type="individual", is_mule=False),
            Account(id="ACC0002", name="Bob", created_at=SEED_TIME - timedelta(days=2), account_type="individual", is_mule=True),
            Account(id="ACC0003", name="Shop", created_at=SEED_TIME - timedelta(days=40), account_type="merchant", is_mule=False),
        ]
        db.add_all(accounts)
        db.flush()

        txs = [
            Transaction(sender_id="ACC0001", receiver_id="ACC0002", amount=25000.0, timestamp=SEED_TIME - timedelta(minutes=10), status="completed"),
            Transaction(sender_id="ACC0002", receiver_id="ACC0003", amount=24000.0, timestamp=SEED_TIME - timedelta(minutes=7), status="completed"),
        ]
        db.add_all(txs)
        db.commit()
        run_detection_for_accounts(db, ml_model_path=missing_model_path)

    with TestClient(app) as client:
        yield client, TestingSessionLocal, missing_model_path, artifacts_dir

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def test_graceful_behavior_without_model_or_metrics(
    ml_test_env: tuple[TestClient, sessionmaker, Path, Path],
) -> None:
    """When model.joblib and metrics.json are absent, endpoints return null ml_score and clear message."""
    client, _, _, _ = ml_test_env

    score_resp = client.get("/api/score/ACC0002")
    assert score_resp.status_code == 200
    score_body = score_resp.json()
    assert score_body["account_id"] == "ACC0002"
    assert score_body["rule_score"] == 85  # Pass-through (35) + Fast-forward (25) + New+High (25)
    assert score_body["is_flagged_by_rules"] is True
    assert score_body["ml_score"] is None
    assert score_body["ml_available"] is False
    assert "not found" in score_body["ml_message"].lower()
    assert score_body["top_contributing_features"] == []

    metrics_resp = client.get("/api/model/metrics")
    assert metrics_resp.status_code == 200
    metrics_body = metrics_resp.json()
    assert metrics_body["available"] is False
    assert "not found" in metrics_body["message"].lower()

    accounts_resp = client.get("/api/accounts?sort_by=ml")
    assert accounts_resp.status_code == 200
    assert all(item["ml_score"] is None for item in accounts_resp.json()["items"])

    alerts_resp = client.get("/api/alerts?sort_by=ml")
    assert alerts_resp.status_code == 200
    assert len(alerts_resp.json()) == 1
    assert alerts_resp.json()[0]["ml_score"] is None

    missing_acc = client.get("/api/score/ACC9999")
    assert missing_acc.status_code == 404


def test_score_metrics_and_ml_sorting_with_trained_model(
    ml_test_env: tuple[TestClient, sessionmaker, Path, Path],
) -> None:
    """With a model and metrics.json present, /api/score, /api/model/metrics, and sort_by=ml work."""
    client, TestingSessionLocal, model_path, artifacts_dir = ml_test_env

    # Fit a tiny XGBoost classifier over FEATURE_COLUMNS
    rng = np.random.default_rng(7)
    X_syn = rng.normal(size=(40, len(FEATURE_COLUMNS)))
    X_syn[:20, FEATURE_COLUMNS.index("outflow_frac_within_10m")] = 0.95
    X_syn[20:, FEATURE_COLUMNS.index("outflow_frac_within_10m")] = 0.05
    y_syn = np.array([1] * 20 + [0] * 20)
    clf = XGBClassifier(n_estimators=10, max_depth=2, eval_metric="logloss", random_state=7)
    clf.fit(X_syn, y_syn)

    joblib.dump(
        {
            "model": clf,
            "feature_columns": FEATURE_COLUMNS,
            "feature_descriptions": FEATURE_DESCRIPTIONS,
            "window_days": 20,
        },
        model_path,
    )

    sample_metrics = {
        "synthetic_data_notice": "Synthetic test metrics",
        "models": {
            "rules": {"pr_auc": 0.6, "precision": 0.7, "recall": 0.2, "pr_curve": []},
            "logistic_regression": {"pr_auc": 0.8, "precision": 0.7, "recall": 0.8, "pr_curve": []},
            "xgboost": {"pr_auc": 0.95, "precision": 0.9, "recall": 0.9, "pr_curve": []},
        },
        "feature_importance": [
            {"feature": "min_holding_minutes", "description": "Minimum holding time", "importance": 0.35}
        ],
    }
    (artifacts_dir / "metrics.json").write_text(json.dumps(sample_metrics), encoding="utf-8")

    # Populate DB ml_score using the new model
    with TestingSessionLocal() as db:
        run_detection_for_accounts(db, ml_model_path=model_path)

    score_resp = client.get("/api/score/ACC0002")
    assert score_resp.status_code == 200
    body = score_resp.json()
    assert body["ml_available"] is True
    assert 0.0 <= body["ml_score"] <= 100.0
    assert len(body["top_contributing_features"]) == 5
    assert "summary" in body["top_contributing_features"][0]

    metrics_resp = client.get("/api/model/metrics")
    assert metrics_resp.status_code == 200
    m_body = metrics_resp.json()
    assert m_body["available"] is True
    assert len(m_body["comparison_table"]) == 3
    assert m_body["models"]["xgboost"]["pr_auc"] == 0.95

    accounts_ml = client.get("/api/accounts?sort_by=ml")
    assert accounts_ml.status_code == 200
    ml_scores = [item["ml_score"] for item in accounts_ml.json()["items"]]
    assert all(s is not None for s in ml_scores)
    assert ml_scores == sorted(ml_scores, reverse=True)
