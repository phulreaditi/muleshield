"""Unit and leakage tests for the Level 2 behavioral feature builder."""

from datetime import datetime, timedelta
import math

from app.detectors.base import AccountSnapshot, TransactionSnapshot
from app.ml.features import FEATURE_COLUMNS, compute_account_features

BASE_TIME = datetime(2026, 11, 20, 10, 0, 0)


def _acc(acc_id: str = "ACC1", acc_type: str = "individual", age_days: float = 20.0) -> AccountSnapshot:
    return AccountSnapshot(
        id=acc_id,
        name="Test User",
        created_at=BASE_TIME - timedelta(days=age_days),
        account_type=acc_type,
    )


def _tx(tx_id: int, sender: str, receiver: str, amount: float, minutes_offset: float) -> TransactionSnapshot:
    return TransactionSnapshot(
        id=tx_id,
        sender_id=sender,
        receiver_id=receiver,
        amount=amount,
        timestamp=BASE_TIME + timedelta(minutes=minutes_offset),
    )


def test_hand_built_feature_values() -> None:
    """Verify exact counts, totals, holding times, burstiness, and rapid outflow fractions."""
    acc = _acc("M1", "individual", age_days=20.0)
    as_of = BASE_TIME + timedelta(hours=2)  # age = 20d + 2h

    txs = [
        _tx(1, "V1", "M1", 1000.0, 0),
        _tx(2, "V2", "M1", 2000.0, 10),
        _tx(3, "V3", "M1", 3000.0, 20),
        # Outflow 1: 5 min after tx 3 (within 10m, 30m, 60m)
        _tx(4, "M1", "S1", 2500.0, 25),
        # Outflow 2: 20 min after tx 3 (within 30m, 60m; NOT 10m)
        _tx(5, "M1", "S2", 2500.0, 40),
    ]

    feats = compute_account_features(acc, txs, as_of_time=as_of, window_days=12)

    assert set(feats.keys()) == set(FEATURE_COLUMNS)
    assert feats["n_in"] == 3.0
    assert feats["n_out"] == 2.0
    assert feats["total_in"] == 6000.0
    assert feats["total_out"] == 5000.0
    assert feats["mean_in_amount"] == 2000.0
    assert feats["median_in_amount"] == 2000.0
    assert feats["max_in_amount"] == 3000.0
    assert feats["mean_out_amount"] == 2500.0
    assert feats["median_out_amount"] == 2500.0
    assert feats["max_out_amount"] == 2500.0
    assert feats["unique_senders"] == 3.0
    assert feats["unique_receivers"] == 2.0
    assert math.isclose(feats["in_out_degree_ratio"], 1.5, rel_tol=1e-6)
    assert math.isclose(feats["pass_through_ratio"], 5000.0 / 6000.0, rel_tol=1e-6)

    # Holding times: out 1 is 25-20=5 min; out 2 is 40-20=20 min
    assert math.isclose(feats["min_holding_minutes"], 5.0, rel_tol=1e-6)
    assert math.isclose(feats["median_holding_minutes"], 12.5, rel_tol=1e-6)

    # Outflow fractions
    assert math.isclose(feats["outflow_frac_within_10m"], 0.5, rel_tol=1e-6)
    assert math.isclose(feats["outflow_frac_within_30m"], 1.0, rel_tol=1e-6)
    assert math.isclose(feats["outflow_frac_within_60m"], 1.0, rel_tol=1e-6)

    assert feats["max_distinct_senders_1h"] == 3.0
    assert feats["is_individual"] == 1.0
    assert feats["is_merchant"] == 0.0
    assert math.isclose(feats["account_age_days"], 20.0 + 2.0 / 24.0, rel_tol=1e-5)
    assert math.isclose(feats["tx_per_day"], 5.0 / 12.0, rel_tol=1e-6)


def test_no_future_leakage_when_future_transactions_added() -> None:
    """Adding transactions with timestamp > as_of_time must not change ANY feature value."""
    acc = _acc("M2", "merchant", age_days=30.0)
    as_of = BASE_TIME + timedelta(hours=1)

    past_txs = [
        _tx(1, "C1", "M2", 800.0, 0),
        _tx(2, "C2", "M2", 1200.0, 15),
        _tx(3, "M2", "SUP1", 1500.0, 25),
    ]
    future_txs = [
        _tx(4, "C3", "M2", 50000.0, 61),          # 1 min after as_of
        _tx(5, "C4", "M2", 90000.0, 120),         # 1 hour after as_of
        _tx(6, "M2", "SINK", 130000.0, 122),      # 2 min later
        _tx(7, "C5", "M2", 20000.0, 125),
    ]

    feats_before = compute_account_features(acc, past_txs, as_of_time=as_of, window_days=12)
    feats_after = compute_account_features(acc, past_txs + future_txs, as_of_time=as_of, window_days=12)

    for col in FEATURE_COLUMNS:
        v1, v2 = feats_before[col], feats_after[col]
        if math.isnan(v1):
            assert math.isnan(v2), f"Feature {col} changed from NaN to {v2}"
        else:
            assert v1 == v2, f"Leakage detected in feature {col}: {v1} != {v2}"


def test_fixed_window_excludes_stale_transactions_and_handles_empty() -> None:
    """Transactions older than as_of_time - window_days are excluded; empty txs produce NaN holding."""
    acc = _acc("M3", "individual", age_days=40.0)
    as_of = BASE_TIME + timedelta(days=20)

    old_tx = TransactionSnapshot(
        id=1, sender_id="S1", receiver_id="M3", amount=5000.0, timestamp=BASE_TIME
    )
    recent_tx = TransactionSnapshot(
        id=2, sender_id="S2", receiver_id="M3", amount=300.0, timestamp=as_of - timedelta(days=2)
    )

    feats = compute_account_features(acc, [old_tx, recent_tx], as_of_time=as_of, window_days=12)
    assert feats["n_in"] == 1.0
    assert feats["total_in"] == 300.0
    assert math.isnan(feats["median_holding_minutes"])
    assert math.isnan(feats["min_holding_minutes"])
