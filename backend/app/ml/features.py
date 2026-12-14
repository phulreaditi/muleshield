"""Leakage-free behavioral feature builder for MuleShield Level 2.

Computes per-account features strictly from transactions with timestamp <= as_of_time
(and within a fixed trailing window `[as_of_time - window_days, as_of_time]` when
`window_days` is specified so observation windows match across Train, Val, and Test).
Graph/cycle features are intentionally excluded (reserved for Level 3).
Account IDs, names, is_mule, ring_id, eval_cohort, and rule scores are NEVER used.
"""

from collections import defaultdict
from datetime import datetime, timedelta
from statistics import mean, median

import numpy as np
import pandas as pd

from app.detectors.base import AccountSnapshot, TransactionSnapshot

DEFAULT_WINDOW_DAYS = 20

FEATURE_COLUMNS: list[str] = [
    "n_in",
    "n_out",
    "total_in",
    "total_out",
    "mean_in_amount",
    "median_in_amount",
    "max_in_amount",
    "mean_out_amount",
    "median_out_amount",
    "max_out_amount",
    "unique_senders",
    "unique_receivers",
    "in_out_degree_ratio",
    "pass_through_ratio",
    "median_holding_minutes",
    "min_holding_minutes",
    "outflow_frac_within_10m",
    "outflow_frac_within_30m",
    "outflow_frac_within_60m",
    "max_distinct_senders_1h",
    "account_age_days",
    "is_individual",
    "is_merchant",
    "tx_per_day",
]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "n_in": "Incoming transfer count (window)",
    "n_out": "Outgoing transfer count (window)",
    "total_in": "Total incoming volume (INR)",
    "total_out": "Total outgoing volume (INR)",
    "mean_in_amount": "Average incoming amount (INR)",
    "median_in_amount": "Median incoming amount (INR)",
    "max_in_amount": "Maximum incoming amount (INR)",
    "mean_out_amount": "Average outgoing amount (INR)",
    "median_out_amount": "Median outgoing amount (INR)",
    "max_out_amount": "Maximum outgoing amount (INR)",
    "unique_senders": "Distinct incoming senders",
    "unique_receivers": "Distinct outgoing receivers",
    "in_out_degree_ratio": "Unique senders-to-receivers ratio",
    "pass_through_ratio": "Pass-through ratio (total out / total in)",
    "median_holding_minutes": "Median holding time before forwarding (min)",
    "min_holding_minutes": "Minimum holding time before forwarding (min)",
    "outflow_frac_within_10m": "Share of outflow sent within 10 min of inflow",
    "outflow_frac_within_30m": "Share of outflow sent within 30 min of inflow",
    "outflow_frac_within_60m": "Share of outflow sent within 60 min of inflow",
    "max_distinct_senders_1h": "Peak distinct senders in any 1-hour window",
    "account_age_days": "Account age at evaluation time (days)",
    "is_individual": "Individual account indicator",
    "is_merchant": "Merchant account indicator",
    "tx_per_day": "Transactions per active day",
}


def compute_account_features(
    account: AccountSnapshot,
    account_transactions: list[TransactionSnapshot],
    as_of_time: datetime,
    window_days: int | None = DEFAULT_WINDOW_DAYS,
) -> dict[str, float]:
    """Compute behavioral features for one account using only txs <= as_of_time.

    If `window_days` is provided, only transactions in
    `[as_of_time - timedelta(days=window_days), as_of_time]` are included,
    guaranteeing an identical observation window across splits.
    """
    window_start = (
        as_of_time - timedelta(days=window_days)
        if window_days is not None
        else None
    )

    incoming: list[TransactionSnapshot] = []
    outgoing: list[TransactionSnapshot] = []

    for tx in account_transactions:
        if tx.timestamp > as_of_time:
            continue
        if window_start is not None and tx.timestamp < window_start:
            continue
        if tx.receiver_id == account.id:
            incoming.append(tx)
        if tx.sender_id == account.id:
            outgoing.append(tx)

    incoming.sort(key=lambda t: t.timestamp)
    outgoing.sort(key=lambda t: t.timestamp)

    n_in = len(incoming)
    n_out = len(outgoing)

    in_amounts = [t.amount for t in incoming]
    out_amounts = [t.amount for t in outgoing]

    total_in = float(sum(in_amounts))
    total_out = float(sum(out_amounts))

    mean_in = float(mean(in_amounts)) if in_amounts else 0.0
    median_in = float(median(in_amounts)) if in_amounts else 0.0
    max_in = float(max(in_amounts)) if in_amounts else 0.0

    mean_out = float(mean(out_amounts)) if out_amounts else 0.0
    median_out = float(median(out_amounts)) if out_amounts else 0.0
    max_out = float(max(out_amounts)) if out_amounts else 0.0

    unique_senders = len({t.sender_id for t in incoming})
    unique_receivers = len({t.receiver_id for t in outgoing})
    in_out_degree_ratio = float(unique_senders) / float(max(1, unique_receivers))

    pass_through_ratio = (total_out / total_in) if total_in > 0.0 else 0.0

    # Holding time (receive -> next send) & rapid outflow fractions
    holding_minutes: list[float] = []
    out_10m = 0.0
    out_30m = 0.0
    out_60m = 0.0

    if incoming and outgoing:
        in_idx = 0
        latest_in_ts: datetime | None = None
        for out_tx in outgoing:
            while in_idx < n_in and incoming[in_idx].timestamp <= out_tx.timestamp:
                latest_in_ts = incoming[in_idx].timestamp
                in_idx += 1
            if latest_in_ts is not None:
                delta_min = (out_tx.timestamp - latest_in_ts).total_seconds() / 60.0
                holding_minutes.append(delta_min)
                if delta_min <= 10.0:
                    out_10m += out_tx.amount
                if delta_min <= 30.0:
                    out_30m += out_tx.amount
                if delta_min <= 60.0:
                    out_60m += out_tx.amount

    if holding_minutes:
        median_holding = float(median(holding_minutes))
        min_holding = float(min(holding_minutes))
    else:
        median_holding = float("nan")
        min_holding = float("nan")

    outflow_frac_10m = (out_10m / total_out) if total_out > 0.0 else 0.0
    outflow_frac_30m = (out_30m / total_out) if total_out > 0.0 else 0.0
    outflow_frac_60m = (out_60m / total_out) if total_out > 0.0 else 0.0

    # Burstiness: max distinct senders in any 1-hour sliding window
    max_distinct_1h = 0
    if n_in > 0:
        left = 0
        sender_counts: dict[str, int] = defaultdict(int)
        one_hour = timedelta(minutes=60)
        for right in range(n_in):
            r_tx = incoming[right]
            sender_counts[r_tx.sender_id] += 1
            while incoming[left].timestamp < r_tx.timestamp - one_hour:
                l_sender = incoming[left].sender_id
                sender_counts[l_sender] -= 1
                if sender_counts[l_sender] <= 0:
                    del sender_counts[l_sender]
                left += 1
            if len(sender_counts) > max_distinct_1h:
                max_distinct_1h = len(sender_counts)

    account_age_days = max(0.0, (as_of_time - account.created_at).total_seconds() / 86400.0)
    if window_days is not None:
        effective_days = max(1.0, min(float(window_days), account_age_days if account_age_days > 0 else 1.0))
    else:
        effective_days = max(1.0, account_age_days)
    tx_per_day = float(n_in + n_out) / effective_days

    return {
        "n_in": float(n_in),
        "n_out": float(n_out),
        "total_in": total_in,
        "total_out": total_out,
        "mean_in_amount": mean_in,
        "median_in_amount": median_in,
        "max_in_amount": max_in,
        "mean_out_amount": mean_out,
        "median_out_amount": median_out,
        "max_out_amount": max_out,
        "unique_senders": float(unique_senders),
        "unique_receivers": float(unique_receivers),
        "in_out_degree_ratio": in_out_degree_ratio,
        "pass_through_ratio": pass_through_ratio,
        "median_holding_minutes": median_holding,
        "min_holding_minutes": min_holding,
        "outflow_frac_within_10m": outflow_frac_10m,
        "outflow_frac_within_30m": outflow_frac_30m,
        "outflow_frac_within_60m": outflow_frac_60m,
        "max_distinct_senders_1h": float(max_distinct_1h),
        "account_age_days": account_age_days,
        "is_individual": 1.0 if account.account_type == "individual" else 0.0,
        "is_merchant": 1.0 if account.account_type == "merchant" else 0.0,
        "tx_per_day": tx_per_day,
    }


def build_feature_dataframe(
    accounts: list[AccountSnapshot],
    tx_by_account: dict[str, list[TransactionSnapshot]],
    as_of_times: dict[str, datetime] | datetime,
    window_days: int | None = DEFAULT_WINDOW_DAYS,
) -> pd.DataFrame:
    """Build a feature DataFrame indexed by account_id with columns == FEATURE_COLUMNS."""
    rows: list[dict[str, float]] = []
    index: list[str] = []
    for acc in accounts:
        as_of = as_of_times[acc.id] if isinstance(as_of_times, dict) else as_of_times
        feats = compute_account_features(
            acc,
            tx_by_account.get(acc.id, []),
            as_of_time=as_of,
            window_days=window_days,
        )
        rows.append(feats)
        index.append(acc.id)

    df = pd.DataFrame(rows, index=index, columns=FEATURE_COLUMNS)
    return df.astype(np.float64)
