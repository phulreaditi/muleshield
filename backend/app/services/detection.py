"""Detection orchestration service running registered detectors."""

from collections import defaultdict
from datetime import datetime, timezone

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.detectors.base import AccountSnapshot, DetectorContext, TransactionSnapshot
from app.detectors.rules import (
    FLAG_THRESHOLD,
    MAX_RISK_SCORE,
    RuleBasedDetector,
    build_transfer_adjacency,
)
from app.models import Account, DetectionResult, Transaction


def get_reference_time(db: Session) -> datetime:
    """Return the latest transaction timestamp in the DB for deterministic evaluation."""
    latest_ts = db.query(func.max(Transaction.timestamp)).scalar()
    if latest_ts is not None:
        return latest_ts
    return datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0)


def _to_account_snapshot(account: Account) -> AccountSnapshot:
    """Convert ORM Account into a detector-safe snapshot (never copies is_mule)."""
    return AccountSnapshot(
        id=account.id,
        name=account.name,
        created_at=account.created_at,
        account_type=account.account_type,
    )


def _to_tx_snapshot(tx: Transaction) -> TransactionSnapshot:
    """Convert ORM Transaction into a lightweight snapshot."""
    return TransactionSnapshot(
        id=tx.id,
        sender_id=tx.sender_id,
        receiver_id=tx.receiver_id,
        amount=tx.amount,
        timestamp=tx.timestamp,
        status=tx.status,
    )


def run_detection_for_accounts(
    db: Session,
    account_ids: list[str] | None = None,
) -> tuple[int, int, datetime]:
    """Run all detectors for specified accounts (or all accounts) and persist results.

    Returns:
        Tuple of (accounts_evaluated, flagged_count, reference_time).
    """
    reference_time = get_reference_time(db)

    all_tx_rows = db.query(Transaction).all()
    all_tx_snapshots = [_to_tx_snapshot(tx) for tx in all_tx_rows]

    tx_by_account: dict[str, list[TransactionSnapshot]] = defaultdict(list)
    for tx_snap in all_tx_snapshots:
        tx_by_account[tx_snap.sender_id].append(tx_snap)
        tx_by_account[tx_snap.receiver_id].append(tx_snap)

    adjacency = build_transfer_adjacency(all_tx_snapshots)
    context = DetectorContext(
        reference_time=reference_time,
        all_transactions=all_tx_snapshots,
    )
    detector = RuleBasedDetector()

    account_query = db.query(Account)
    if account_ids is not None:
        account_query = account_query.filter(Account.id.in_(account_ids))
    accounts = account_query.all()

    existing_results = {
        res.account_id: res
        for res in db.query(DetectionResult)
        .filter(DetectionResult.account_id.in_([acc.id for acc in accounts]))
        .all()
    } if accounts else {}

    flagged_count = 0
    for account in accounts:
        snapshot = _to_account_snapshot(account)
        acc_txs = tx_by_account.get(account.id, [])
        output = detector.evaluate(snapshot, acc_txs, context, adjacency=adjacency)

        risk_score = min(MAX_RISK_SCORE, output.points)
        is_flagged = risk_score >= FLAG_THRESHOLD
        if is_flagged:
            flagged_count += 1

        record = existing_results.get(account.id)
        if record is None:
            record = DetectionResult(
                account_id=account.id,
                risk_score=risk_score,
                is_flagged=is_flagged,
                reasons=output.reasons,
                computed_at=reference_time,
            )
            db.add(record)
        else:
            record.risk_score = risk_score
            record.is_flagged = is_flagged
            record.reasons = output.reasons
            record.computed_at = reference_time

    db.commit()
    return len(accounts), flagged_count, reference_time
