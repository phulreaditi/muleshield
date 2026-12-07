"""Rule-based fraud detector for identifying potential UPI mule accounts."""

from collections import defaultdict
from datetime import datetime, timedelta
from statistics import median

from app.detectors.base import (
    AccountSnapshot,
    Detector,
    DetectorContext,
    DetectorOutput,
    TransactionSnapshot,
)

# =============================================================================
# Configurable Rule Thresholds & Scoring Constants
# =============================================================================
FLAG_THRESHOLD = 60
MAX_RISK_SCORE = 100

# Rule 1: Pass-through
PASS_THROUGH_WINDOW_MINUTES = 10
PASS_THROUGH_MIN_RATIO = 0.90
PASS_THROUGH_MIN_RECEIVED_INR = 1000.0
PASS_THROUGH_POINTS = 35

# Rule 2: Fan-in
FAN_IN_WINDOW_MINUTES = 60
FAN_IN_MIN_DISTINCT_SENDERS = 5
FAN_IN_POINTS_INDIVIDUAL = 30
FAN_IN_POINTS_MERCHANT = 10

# Rule 3: Fast forward
FAST_FORWARD_MAX_MEDIAN_MINUTES = 5.0
FAST_FORWARD_MIN_PAIRS = 1
FAST_FORWARD_POINTS = 25

# Rule 4: Circular flow
CIRCULAR_FLOW_MIN_LENGTH = 3
CIRCULAR_FLOW_MAX_LENGTH = 4
CIRCULAR_FLOW_WINDOW_HOURS = 6
CIRCULAR_FLOW_POINTS = 40

# Rule 5: New + high activity
NEW_ACCOUNT_MAX_AGE_DAYS = 7
HIGH_ACTIVITY_MIN_VOLUME_INR = 20000.0
HIGH_ACTIVITY_MIN_TX_COUNT = 15
NEW_HIGH_ACTIVITY_POINTS = 25


# =============================================================================
# Individual Rule Functions
# =============================================================================
def check_pass_through(
    account_id: str,
    account_transactions: list[TransactionSnapshot],
) -> tuple[bool, int, str | None]:
    """Rule 1: Flag if >=90% of funds received in a 10-min window are forwarded."""
    incoming = sorted(
        (tx for tx in account_transactions if tx.receiver_id == account_id),
        key=lambda tx: tx.timestamp,
    )
    outgoing = sorted(
        (tx for tx in account_transactions if tx.sender_id == account_id),
        key=lambda tx: tx.timestamp,
    )

    if not incoming or not outgoing:
        return False, 0, None

    window = timedelta(minutes=PASS_THROUGH_WINDOW_MINUTES)
    best_match: tuple[float, float, float] | None = None

    for start_tx in incoming:
        window_start = start_tx.timestamp
        window_end = window_start + window

        in_total = sum(
            tx.amount
            for tx in incoming
            if window_start <= tx.timestamp <= window_end
        )
        if in_total < PASS_THROUGH_MIN_RECEIVED_INR:
            continue

        out_total = sum(
            tx.amount
            for tx in outgoing
            if window_start <= tx.timestamp <= window_end
        )
        ratio = out_total / in_total
        if ratio >= PASS_THROUGH_MIN_RATIO:
            if best_match is None or in_total > best_match[0]:
                best_match = (in_total, out_total, ratio)

    if best_match is None:
        return False, 0, None

    in_total, out_total, ratio = best_match
    reason = (
        f"Pass-through: forwarded INR {out_total:,.2f} of INR {in_total:,.2f} "
        f"received ({ratio * 100:.1f}%) within a {PASS_THROUGH_WINDOW_MINUTES}-minute window."
    )
    return True, PASS_THROUGH_POINTS, reason


def check_fan_in(
    account_id: str,
    account_type: str,
    account_transactions: list[TransactionSnapshot],
) -> tuple[bool, int, str | None]:
    """Rule 2: Flag if >=5 distinct senders send money within a 1-hour window."""
    incoming = sorted(
        (tx for tx in account_transactions if tx.receiver_id == account_id),
        key=lambda tx: tx.timestamp,
    )
    if len(incoming) < FAN_IN_MIN_DISTINCT_SENDERS:
        return False, 0, None

    window = timedelta(minutes=FAN_IN_WINDOW_MINUTES)
    max_senders = 0

    for idx, start_tx in enumerate(incoming):
        window_end = start_tx.timestamp + window
        senders: set[str] = set()
        for tx in incoming[idx:]:
            if tx.timestamp > window_end:
                break
            senders.add(tx.sender_id)
        if len(senders) > max_senders:
            max_senders = len(senders)

    if max_senders < FAN_IN_MIN_DISTINCT_SENDERS:
        return False, 0, None

    is_merchant = account_type == "merchant"
    points = FAN_IN_POINTS_MERCHANT if is_merchant else FAN_IN_POINTS_INDIVIDUAL
    merchant_note = " (reduced score for merchant account)" if is_merchant else ""
    reason = (
        f"Fan-in: received transfers from {max_senders} distinct senders "
        f"within a {FAN_IN_WINDOW_MINUTES}-minute window{merchant_note}."
    )
    return True, points, reason


def check_fast_forward(
    account_id: str,
    account_transactions: list[TransactionSnapshot],
) -> tuple[bool, int, str | None]:
    """Rule 3: Flag if median holding time from receiving to sending is under 5 minutes."""
    incoming = sorted(
        (tx for tx in account_transactions if tx.receiver_id == account_id),
        key=lambda tx: tx.timestamp,
    )
    outgoing = sorted(
        (tx for tx in account_transactions if tx.sender_id == account_id),
        key=lambda tx: tx.timestamp,
    )

    if not incoming or not outgoing:
        return False, 0, None

    holding_minutes: list[float] = []
    in_idx = 0
    latest_in_ts: datetime | None = None

    for out_tx in outgoing:
        while in_idx < len(incoming) and incoming[in_idx].timestamp <= out_tx.timestamp:
            latest_in_ts = incoming[in_idx].timestamp
            in_idx += 1
        if latest_in_ts is not None:
            delta_minutes = (out_tx.timestamp - latest_in_ts).total_seconds() / 60.0
            holding_minutes.append(delta_minutes)

    if len(holding_minutes) < FAST_FORWARD_MIN_PAIRS:
        return False, 0, None

    med_minutes = median(holding_minutes)
    if med_minutes >= FAST_FORWARD_MAX_MEDIAN_MINUTES:
        return False, 0, None

    reason = (
        f"Fast forward: median holding time between incoming and outgoing "
        f"transfers is {med_minutes:.1f} minutes across {len(holding_minutes)} transfer(s)."
    )
    return True, FAST_FORWARD_POINTS, reason


def build_transfer_adjacency(
    all_transactions: list[TransactionSnapshot],
) -> dict[str, list[tuple[str, datetime]]]:
    """Build a directed adjacency list mapping sender_id -> [(receiver_id, timestamp)]."""
    adjacency: dict[str, list[tuple[str, datetime]]] = defaultdict(list)
    for tx in all_transactions:
        adjacency[tx.sender_id].append((tx.receiver_id, tx.timestamp))
    for edges in adjacency.values():
        edges.sort(key=lambda item: item[1])
    return adjacency


def check_circular_flow(
    account_id: str,
    all_transactions: list[TransactionSnapshot],
    adjacency: dict[str, list[tuple[str, datetime]]] | None = None,
) -> tuple[bool, int, str | None]:
    """Rule 4: Flag if account participates in a time-ordered 3-to-4-hop transfer cycle."""
    if not all_transactions and adjacency is None:
        return False, 0, None

    graph = adjacency if adjacency is not None else build_transfer_adjacency(all_transactions)
    start_edges = graph.get(account_id, [])
    if not start_edges:
        return False, 0, None

    max_window = timedelta(hours=CIRCULAR_FLOW_WINDOW_HOURS)

    def dfs(
        current: str,
        start_ts: datetime,
        prev_ts: datetime,
        path: list[str],
    ) -> list[str] | None:
        depth = len(path)
        for neighbor, ts in graph.get(current, []):
            if ts < prev_ts or (ts - start_ts) > max_window:
                continue
            if neighbor == account_id and CIRCULAR_FLOW_MIN_LENGTH <= depth <= CIRCULAR_FLOW_MAX_LENGTH:
                return [*path, account_id]
            if neighbor not in path and depth < CIRCULAR_FLOW_MAX_LENGTH:
                found = dfs(neighbor, start_ts, ts, [*path, neighbor])
                if found is not None:
                    return found
        return None

    for next_node, first_ts in start_edges:
        if next_node == account_id:
            continue
        cycle = dfs(next_node, first_ts, first_ts, [account_id, next_node])
        if cycle is not None:
            cycle_len = len(cycle) - 1
            cycle_str = " -> ".join(cycle)
            reason = (
                f"Circular flow: participated in a {cycle_len}-hop transfer loop "
                f"within {CIRCULAR_FLOW_WINDOW_HOURS} hours ({cycle_str})."
            )
            return True, CIRCULAR_FLOW_POINTS, reason

    return False, 0, None


def check_new_high_activity(
    account: AccountSnapshot,
    account_transactions: list[TransactionSnapshot],
    reference_time: datetime,
) -> tuple[bool, int, str | None]:
    """Rule 5: Flag accounts younger than 7 days handling unusually high volume or activity."""
    age_days = (reference_time - account.created_at).total_seconds() / 86400.0
    if age_days >= NEW_ACCOUNT_MAX_AGE_DAYS:
        return False, 0, None

    tx_count = len(account_transactions)
    total_volume = sum(tx.amount for tx in account_transactions)

    if total_volume < HIGH_ACTIVITY_MIN_VOLUME_INR and tx_count < HIGH_ACTIVITY_MIN_TX_COUNT:
        return False, 0, None

    effective_age = max(0.0, age_days)
    reason = (
        f"New + high activity: account age is {effective_age:.1f} days (< {NEW_ACCOUNT_MAX_AGE_DAYS} days) "
        f"with {tx_count} transactions totaling INR {total_volume:,.2f}."
    )
    return True, NEW_HIGH_ACTIVITY_POINTS, reason


# =============================================================================
# Detector Class
# =============================================================================
class RuleBasedDetector(Detector):
    """Evaluates all five heuristic rules and aggregates points into a 0-100 score."""

    name = "rules"

    def evaluate(
        self,
        account: AccountSnapshot,
        account_transactions: list[TransactionSnapshot],
        context: DetectorContext,
        adjacency: dict[str, list[tuple[str, datetime]]] | None = None,
    ) -> DetectorOutput:
        """Run all five rules for an account and return aggregated points and reasons."""
        checks = [
            check_pass_through(account.id, account_transactions),
            check_fan_in(account.id, account.account_type, account_transactions),
            check_fast_forward(account.id, account_transactions),
            check_circular_flow(account.id, context.all_transactions, adjacency=adjacency),
            check_new_high_activity(account, account_transactions, context.reference_time),
        ]

        total_points = 0
        reasons: list[str] = []
        for triggered, points, reason in checks:
            if triggered and reason is not None:
                total_points += points
                reasons.append(reason)

        return DetectorOutput(
            points=min(MAX_RISK_SCORE, total_points),
            reasons=reasons,
        )
