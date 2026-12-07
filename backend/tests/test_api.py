"""Integration tests for the MuleShield FastAPI endpoints."""

from collections.abc import Generator
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models import Account, Transaction
from app.services.detection import run_detection_for_accounts

SEED_TIME = datetime(2026, 12, 7, 10, 0, 0)


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    """Provide a TestClient backed by an isolated in-memory SQLite database."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestingSessionLocal() as db:
        accounts = [
            Account(id="ACC0001", name="Alice", created_at=SEED_TIME - timedelta(days=30), account_type="individual", is_mule=False),
            Account(id="ACC0002", name="Bob", created_at=SEED_TIME - timedelta(days=20), account_type="individual", is_mule=False),
            Account(id="ACC0003", name="Charlie", created_at=SEED_TIME - timedelta(days=2), account_type="individual", is_mule=True),
            Account(id="ACC0004", name="Daisy", created_at=SEED_TIME - timedelta(days=15), account_type="merchant", is_mule=False),
        ]
        db.add_all(accounts)
        db.flush()

        txs = [
            Transaction(sender_id="ACC0001", receiver_id="ACC0002", amount=500.0, timestamp=SEED_TIME - timedelta(hours=3), status="completed"),
            Transaction(sender_id="ACC0002", receiver_id="ACC0004", amount=250.0, timestamp=SEED_TIME - timedelta(hours=2), status="completed"),
            Transaction(sender_id="ACC0001", receiver_id="ACC0003", amount=22000.0, timestamp=SEED_TIME - timedelta(minutes=2), status="completed"),
        ]
        db.add_all(txs)
        db.commit()
        run_detection_for_accounts(db)

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def test_health_and_stats(client: TestClient) -> None:
    """GET /api/health and /api/stats return expected initial counts."""
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    stats = client.get("/api/stats")
    assert stats.status_code == 200
    data = stats.json()
    assert data["total_accounts"] == 4
    assert data["total_transactions"] == 3
    assert data["flagged_accounts"] == 0
    assert data["total_flagged_amount"] == 0.0


def test_transactions_pagination_and_filter(client: TestClient) -> None:
    """GET /api/transactions supports pagination, newest-first order, and account filtering."""
    resp = client.get("/api/transactions?page=1&page_size=2")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 3
    assert body["total_pages"] == 2
    assert len(body["items"]) == 2
    assert body["items"][0]["receiver_id"] == "ACC0003"

    filtered = client.get("/api/transactions?account_id=ACC0004")
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["receiver_id"] == "ACC0004"


def test_account_detail_and_not_found(client: TestClient) -> None:
    """GET /api/accounts/{id} returns account details or 404 when missing."""
    detail = client.get("/api/accounts/ACC0003")
    assert detail.status_code == 200
    body = detail.json()
    assert body["id"] == "ACC0003"
    assert body["risk_score"] == 25  # New + high activity (<7 days, 22,000 INR)
    assert len(body["recent_transactions"]) == 1
    assert "is_mule" not in body

    missing = client.get("/api/accounts/ACC9999")
    assert missing.status_code == 404


def test_create_transaction_validation_errors(client: TestClient) -> None:
    """POST /api/transactions rejects self-transfers, non-positive amounts, and unknown accounts."""
    same_acc = client.post(
        "/api/transactions",
        json={"sender_id": "ACC0001", "receiver_id": "ACC0001", "amount": 100.0},
    )
    assert same_acc.status_code == 400

    bad_amount = client.post(
        "/api/transactions",
        json={"sender_id": "ACC0001", "receiver_id": "ACC0002", "amount": -50.0},
    )
    assert bad_amount.status_code == 422

    unknown_sender = client.post(
        "/api/transactions",
        json={"sender_id": "ACC9999", "receiver_id": "ACC0002", "amount": 100.0},
    )
    assert unknown_sender.status_code == 404


def test_create_transaction_updates_risk_and_alerts(client: TestClient) -> None:
    """Creating a rapid pass-through transaction re-scores ACC0003 above flag threshold."""
    # ACC0003 received 22,000 at SEED_TIME - 2 min. Forwarding 21,000 now triggers Pass-through + Fast forward.
    create_resp = client.post(
        "/api/transactions",
        json={
            "sender_id": "ACC0003",
            "receiver_id": "ACC0004",
            "amount": 21000.0,
            "timestamp": SEED_TIME.isoformat(),
        },
    )
    assert create_resp.status_code == 201
    payload = create_resp.json()
    assert payload["transaction"]["sender_id"] == "ACC0003"
    assert payload["sender_risk"]["risk_score"] == 85  # 35 + 25 + 25
    assert payload["sender_risk"]["is_flagged"] is True

    alerts = client.get("/api/alerts")
    assert alerts.status_code == 200
    alert_items = alerts.json()
    assert len(alert_items) == 1
    assert alert_items[0]["account_id"] == "ACC0003"

    run_resp = client.post("/api/detection/run")
    assert run_resp.status_code == 200
    assert run_resp.json()["accounts_evaluated"] == 4
    assert run_resp.json()["flagged_accounts"] == 1
