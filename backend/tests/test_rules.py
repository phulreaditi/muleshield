"""Unit tests for the five heuristic mule-detection rules."""

from datetime import datetime, timedelta

from app.detectors.base import AccountSnapshot, DetectorContext, TransactionSnapshot
from app.detectors.rules import (
    CIRCULAR_FLOW_POINTS,
    FAN_IN_POINTS_INDIVIDUAL,
    FAN_IN_POINTS_MERCHANT,
    FAST_FORWARD_POINTS,
    FLAG_THRESHOLD,
    NEW_HIGH_ACTIVITY_POINTS,
    PASS_THROUGH_POINTS,
    RuleBasedDetector,
    check_circular_flow,
    check_fan_in,
    check_fast_forward,
    check_new_high_activity,
    check_pass_through,
)

BASE_TIME = datetime(2026, 12, 7, 10, 0, 0)


def _tx(
    tx_id: int,
    sender_id: str,
    receiver_id: str,
    amount: float,
    minutes_offset: float,
) -> TransactionSnapshot:
    return TransactionSnapshot(
        id=tx_id,
        sender_id=sender_id,
        receiver_id=receiver_id,
        amount=amount,
        timestamp=BASE_TIME + timedelta(minutes=minutes_offset),
    )


def test_pass_through_triggers_and_non_trigger() -> None:
    """Rule 1 triggers at >=90% forwarded within 10 min (>=1000 INR), and not below."""
    txs_trigger = [
        _tx(1, "V1", "M1", 2000.0, 0),
        _tx(2, "M1", "M2", 1850.0, 5),
    ]
    triggered, pts, reason = check_pass_through("M1", txs_trigger)
    assert triggered is True
    assert pts == PASS_THROUGH_POINTS
    assert reason is not None and "92.5%" in reason

    # Does not trigger if forwarded after 10 minutes
    txs_late = [
        _tx(1, "V1", "M1", 2000.0, 0),
        _tx(2, "M1", "M2", 1900.0, 15),
    ]
    triggered_late, pts_late, _ = check_pass_through("M1", txs_late)
    assert triggered_late is False
    assert pts_late == 0

    # Does not trigger if received < 1000 INR (noise guard)
    txs_small = [
        _tx(1, "V1", "M1", 500.0, 0),
        _tx(2, "M1", "M2", 490.0, 2),
    ]
    triggered_small, _, _ = check_pass_through("M1", txs_small)
    assert triggered_small is False


def test_fan_in_triggers_and_non_trigger() -> None:
    """Rule 2 triggers on >=5 distinct senders in 1 hour, with reduced merchant points."""
    txs_five = [
        _tx(i + 1, f"S{i}", "TARGET", 500.0, i * 10)
        for i in range(5)
    ]
    triggered_ind, pts_ind, reason = check_fan_in("TARGET", "individual", txs_five)
    assert triggered_ind is True
    assert pts_ind == FAN_IN_POINTS_INDIVIDUAL
    assert reason is not None and "5 distinct senders" in reason

    triggered_merch, pts_merch, _ = check_fan_in("TARGET", "merchant", txs_five)
    assert triggered_merch is True
    assert pts_merch == FAN_IN_POINTS_MERCHANT

    # Only 4 distinct senders does not trigger
    txs_four = txs_five[:4] + [_tx(10, "S0", "TARGET", 300.0, 45)]
    triggered_four, pts_four, _ = check_fan_in("TARGET", "individual", txs_four)
    assert triggered_four is False
    assert pts_four == 0


def test_fast_forward_triggers_and_non_trigger() -> None:
    """Rule 3 triggers when median receive-to-send delay is under 5 minutes."""
    txs_fast = [
        _tx(1, "S1", "M1", 1000.0, 0),
        _tx(2, "M1", "R1", 950.0, 3),
        _tx(3, "S2", "M1", 2000.0, 20),
        _tx(4, "M1", "R2", 1900.0, 22),
    ]
    triggered, pts, reason = check_fast_forward("M1", txs_fast)
    assert triggered is True
    assert pts == FAST_FORWARD_POINTS
    assert reason is not None and "2.5 minutes" in reason

    txs_slow = [
        _tx(1, "S1", "M1", 1000.0, 0),
        _tx(2, "M1", "R1", 950.0, 12),
    ]
    triggered_slow, pts_slow, _ = check_fast_forward("M1", txs_slow)
    assert triggered_slow is False
    assert pts_slow == 0


def test_circular_flow_triggers_and_non_trigger() -> None:
    """Rule 4 triggers on 3-to-4-hop cycles within 6 hours, not on linear chains."""
    txs_cycle = [
        _tx(1, "A", "B", 5000.0, 0),
        _tx(2, "B", "C", 4900.0, 5),
        _tx(3, "C", "A", 4800.0, 10),
    ]
    triggered, pts, reason = check_circular_flow("A", txs_cycle)
    assert triggered is True
    assert pts == CIRCULAR_FLOW_POINTS
    assert reason is not None and "3-hop" in reason

    txs_linear = [
        _tx(1, "A", "B", 5000.0, 0),
        _tx(2, "B", "C", 4900.0, 5),
        _tx(3, "C", "D", 4800.0, 10),
    ]
    triggered_linear, pts_linear, _ = check_circular_flow("A", txs_linear)
    assert triggered_linear is False
    assert pts_linear == 0


def test_new_high_activity_triggers_and_non_trigger() -> None:
    """Rule 5 triggers for accounts <7 days old with high volume or activity."""
    ref_time = BASE_TIME + timedelta(hours=2)
    young_acc = AccountSnapshot(
        id="NEW1",
        name="Fresh Account",
        created_at=ref_time - timedelta(days=2),
        account_type="individual",
    )
    high_txs = [_tx(1, "S1", "NEW1", 25000.0, 0)]
    triggered, pts, reason = check_new_high_activity(young_acc, high_txs, ref_time)
    assert triggered is True
    assert pts == NEW_HIGH_ACTIVITY_POINTS
    assert reason is not None and "2.0 days" in reason

    old_acc = AccountSnapshot(
        id="OLD1",
        name="Old Account",
        created_at=ref_time - timedelta(days=30),
        account_type="individual",
    )
    triggered_old, pts_old, _ = check_new_high_activity(old_acc, high_txs, ref_time)
    assert triggered_old is False
    assert pts_old == 0


def test_busy_merchant_and_family_collection_not_flagged() -> None:
    """Legitimate busy merchant and family-collection look-alikes must stay below flag threshold."""
    detector = RuleBasedDetector()
    ref_time = BASE_TIME + timedelta(days=3)

    # 1. Busy established merchant receiving from 8 customers in 40 min, settling hours later
    merchant = AccountSnapshot(
        id="MERCH1",
        name="CityBakes",
        created_at=ref_time - timedelta(days=60),
        account_type="merchant",
    )
    merchant_txs = [
        _tx(i + 1, f"CUST{i}", "MERCH1", 400.0, i * 5)
        for i in range(8)
    ]
    merchant_txs.append(_tx(20, "MERCH1", "SUPPLIER", 2500.0, 360))

    merch_out = detector.evaluate(
        merchant,
        merchant_txs,
        DetectorContext(reference_time=ref_time, all_transactions=merchant_txs),
    )
    assert merch_out.points < FLAG_THRESHOLD
    assert merch_out.points == FAN_IN_POINTS_MERCHANT

    # 2. Family-collection account receiving from 6 relatives in 40 min, holding 2 days
    family = AccountSnapshot(
        id="FAM1",
        name="Family Pool",
        created_at=ref_time - timedelta(days=90),
        account_type="individual",
    )
    family_txs = [
        _tx(i + 1, f"REL{i}", "FAM1", 1500.0, i * 6)
        for i in range(6)
    ]
    family_txs.append(_tx(20, "FAM1", "CATERER", 8000.0, 2880))

    fam_out = detector.evaluate(
        family,
        family_txs,
        DetectorContext(reference_time=ref_time, all_transactions=family_txs),
    )
    assert fam_out.points < FLAG_THRESHOLD
    assert fam_out.points == FAN_IN_POINTS_INDIVIDUAL
