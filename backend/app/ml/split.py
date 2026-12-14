"""Time-ordered and group-aware train/validation/test splitting with leakage prevention.

Split Strategy & Leakage Prevention
-----------------------------------
1. Fixed-Length Observation Windows (No Horizon Drift):
   Over the 60-day dataset [T_start, T_end], we enforce an identical
   20-day trailing observation window (`window_days = 20`) across all three splits:
   - Train: [T_start, T_start + 20d] (`as_of = T_train = T_start + 20d`).
   - Validation: (T_train, T_train + 20d] (`as_of = T_val = T_start + 40d`).
   - Test: (T_val, T_end] (`as_of = T_test = T_end = T_start + 60d`).

2. Time-Ordered & Group-Aware Assignment:
   - Every fraud group (`ring_id`) is located in time by the peak 4-hour burst
     of transactions touching its member accounts and assigned atomically to
     Train (<= T_train), Validation ((T_train, T_val]), or Test ((T_val, T_test]).
     No `ring_id` can ever span multiple splits.
   - Legitimate look-alike accounts are likewise assigned to the split matching
     their peak 4-hour activity burst.
   - Ordinary accounts are disjointly partitioned across Train / Val / Test
     respecting `account.created_at <= split_as_of` (accounts created before
     T_start are balanced evenly across all three splits; accounts created
     during [T_start, T_end] are placed only into splits at or after creation).
     No account appears in more than one split.

3. Strict `as_of_time` Cutoff & Validation-Only Tuning:
   - Features for every account in a split are computed strictly from
     transactions in `[as_of_time - window_days, as_of_time]` with
     `timestamp <= as_of_time`.
   - Hyperparameter search and decision-threshold selection use Validation ONLY.
   - Level 1 rules are evaluated on the exact same held-out Test accounts at
     `reference_time = T_test` using only transactions `<= T_test`.
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
import random
from typing import Any

import numpy as np
import pandas as pd

from app.detectors.base import AccountSnapshot, TransactionSnapshot
from app.ml.features import DEFAULT_WINDOW_DAYS, build_feature_dataframe


@dataclass
class AccountSplitRecord:
    """Metadata for a single account placed into a split."""

    account: AccountSnapshot
    is_mule: bool
    ring_id: str | None
    eval_cohort: str
    split: str  # "train", "val", "test"
    as_of_time: datetime


@dataclass
class SplitData:
    """Complete split bundle ready for training and evaluation."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    meta_train: list[AccountSplitRecord]

    X_val: pd.DataFrame
    y_val: np.ndarray
    meta_val: list[AccountSplitRecord]

    X_test: pd.DataFrame
    y_test: np.ndarray
    meta_test: list[AccountSplitRecord]

    train_as_of_cutoff: datetime
    val_as_of: datetime
    test_as_of: datetime
    window_days: int
    window_check: dict[str, Any]


def _find_peak_burst_end(
    txs: list[TransactionSnapshot],
    window_hours: int = 4,
) -> datetime | None:
    """Find the end timestamp of the densest `window_hours` cluster of transactions."""
    if not txs:
        return None
    ordered = sorted(txs, key=lambda t: t.timestamp)
    span = timedelta(hours=window_hours)
    left = 0
    best_count = 0
    best_end = ordered[0].timestamp
    for right, r_tx in enumerate(ordered):
        while ordered[left].timestamp < r_tx.timestamp - span:
            left += 1
        count = right - left + 1
        if count > best_count:
            best_count = count
            best_end = r_tx.timestamp
    return best_end


def check_ordinary_window_consistency(
    X_train: pd.DataFrame,
    meta_train: list[AccountSplitRecord],
    X_val: pd.DataFrame,
    meta_val: list[AccountSplitRecord],
    X_test: pd.DataFrame,
    meta_test: list[AccountSplitRecord],
    max_rel_diff: float = 0.20,
) -> dict[str, Any]:
    """Verify medians of n_in, total_in, tx_per_day for ordinary accounts match within 20%."""
    splits = [
        ("train", X_train, meta_train),
        ("val", X_val, meta_val),
        ("test", X_test, meta_test),
    ]
    metrics_to_check = ["n_in", "total_in", "tx_per_day"]
    medians: dict[str, dict[str, float]] = {}

    for split_name, X_df, metas in splits:
        ordinary_ids = [m.account.id for m in metas if m.eval_cohort == "ordinary"]
        sub = X_df.loc[ordinary_ids] if ordinary_ids else X_df.iloc[0:0]
        medians[split_name] = {
            col: float(sub[col].median()) if len(sub) > 0 else 0.0
            for col in metrics_to_check
        }
        medians[split_name]["count"] = float(len(sub))

    rel_diffs: dict[str, float] = {}
    passed = True
    for col in metrics_to_check:
        vals = [medians[s][col] for s in ("train", "val", "test")]
        mean_val = sum(vals) / 3.0
        if mean_val <= 1e-9:
            diff = 0.0
        else:
            diff = (max(vals) - min(vals)) / mean_val
        rel_diffs[col] = diff
        if diff > max_rel_diff:
            passed = False

    return {
        "passed": passed,
        "max_allowed_rel_diff": max_rel_diff,
        "medians": medians,
        "relative_diffs": rel_diffs,
    }


def build_time_group_splits(
    accounts_rows: list[Any],
    tx_rows: list[Any],
    seed: int = 42,
    window_days: int | None = None,
) -> SplitData:
    """Build time-ordered, group-aware Train/Val/Test splits from ORM Account & Transaction rows."""
    if not tx_rows:
        raise ValueError("Cannot build splits: no transactions found in database.")

    all_txs = [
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
    tx_by_account: dict[str, list[TransactionSnapshot]] = defaultdict(list)
    for tx in all_txs:
        tx_by_account[tx.sender_id].append(tx)
        tx_by_account[tx.receiver_id].append(tx)

    t_start = min(tx.timestamp for tx in all_txs)
    t_end = max(tx.timestamp for tx in all_txs)
    total_days = max(1.0, (t_end - t_start).total_seconds() / 86400.0)

    if window_days is None:
        if total_days >= 55.0:
            eff_window_days = DEFAULT_WINDOW_DAYS  # 20 days -> [0,20], (20,40], (40,60]
        else:
            eff_window_days = max(1, int(round(total_days / 3.0)))
    else:
        eff_window_days = window_days

    if total_days >= 55.0 and eff_window_days == 20:
        t_train = t_start + timedelta(days=20)
        t_val = t_start + timedelta(days=40)
        t_test = t_end
    else:
        step = total_days / 3.0
        t_train = t_start + timedelta(days=step)
        t_val = t_start + timedelta(days=2.0 * step)
        t_test = t_end

    # Group accounts by ring_id (for mules), lookalike, or ordinary
    ring_members: dict[str, list[Any]] = defaultdict(list)
    lookalikes: list[Any] = []
    ordinary: list[Any] = []

    for acc in accounts_rows:
        if acc.is_mule:
            gid = acc.ring_id if acc.ring_id else f"singleton_{acc.id}"
            ring_members[gid].append(acc)
        elif getattr(acc, "eval_cohort", None) == "lookalike":
            lookalikes.append(acc)
        else:
            ordinary.append(acc)

    records: list[AccountSplitRecord] = []

    def _split_for_timestamp(ts: datetime) -> tuple[str, datetime]:
        if ts <= t_train:
            return "train", t_train
        if ts <= t_val:
            return "val", t_val
        return "test", t_test

    # 1. Assign each fraud ring atomically by its peak 4-hour burst timestamp
    for gid in sorted(ring_members.keys()):
        members = ring_members[gid]
        ring_txs: list[TransactionSnapshot] = []
        seen_tx_ids: set[int] = set()
        for m in members:
            for tx in tx_by_account.get(m.id, []):
                if tx.id not in seen_tx_ids:
                    seen_tx_ids.add(tx.id)
                    ring_txs.append(tx)
        burst_end = _find_peak_burst_end(ring_txs) or t_test
        split_name, as_of = _split_for_timestamp(burst_end)

        for m in members:
            snap = AccountSnapshot(
                id=m.id,
                name=m.name,
                created_at=m.created_at,
                account_type=m.account_type,
            )
            cohort = getattr(m, "eval_cohort", None) or "easy_mule"
            records.append(
                AccountSplitRecord(
                    account=snap,
                    is_mule=True,
                    ring_id=m.ring_id,
                    eval_cohort=cohort,
                    split=split_name,
                    as_of_time=as_of,
                )
            )

    # 2. Assign look-alikes by their peak 4-hour burst timestamp
    for acc in sorted(lookalikes, key=lambda a: a.id):
        burst_end = _find_peak_burst_end(tx_by_account.get(acc.id, [])) or t_test
        split_name, as_of = _split_for_timestamp(burst_end)
        snap = AccountSnapshot(
            id=acc.id,
            name=acc.name,
            created_at=acc.created_at,
            account_type=acc.account_type,
        )
        records.append(
            AccountSplitRecord(
                account=snap,
                is_mule=False,
                ring_id=None,
                eval_cohort="lookalike",
                split=split_name,
                as_of_time=as_of,
            )
        )

    # 3. Disjointly partition ordinary accounts (~34% train / ~33% val / ~33% test),
    # respecting created_at <= split_as_of while balancing young accounts across splits.
    rng = random.Random(seed)
    ord_sorted = sorted(ordinary, key=lambda a: a.id)
    rng.shuffle(ord_sorted)

    n_ord = len(ord_sorted)
    target_val = n_ord // 3
    target_test = n_ord // 3

    train_ord: list[tuple[Any, datetime]] = []
    val_ord: list[tuple[Any, datetime]] = []
    test_ord: list[tuple[Any, datetime]] = []

    # First place accounts created after t_train into val (if <= t_val) or test,
    # keeping val and test balanced.
    early_ord: list[Any] = []
    for acc in ord_sorted:
        if acc.created_at > t_val:
            test_ord.append((acc, t_test))
        elif acc.created_at > t_train:
            if len(val_ord) <= len(test_ord):
                val_ord.append((acc, t_val))
            else:
                test_ord.append((acc, t_test))
        else:
            early_ord.append(acc)

    for acc in early_ord:
        if len(val_ord) < target_val:
            val_ord.append((acc, t_val))
        elif len(test_ord) < target_test:
            test_ord.append((acc, t_test))
        else:
            train_ord.append((acc, t_train))

    for split_name, bucket in (("train", train_ord), ("val", val_ord), ("test", test_ord)):
        for acc, as_of in bucket:
            snap = AccountSnapshot(
                id=acc.id,
                name=acc.name,
                created_at=acc.created_at,
                account_type=acc.account_type,
            )
            records.append(
                AccountSplitRecord(
                    account=snap,
                    is_mule=False,
                    ring_id=None,
                    eval_cohort="ordinary",
                    split=split_name,
                    as_of_time=as_of,
                )
            )

    meta_train = sorted([r for r in records if r.split == "train"], key=lambda r: r.account.id)
    meta_val = sorted([r for r in records if r.split == "val"], key=lambda r: r.account.id)
    meta_test = sorted([r for r in records if r.split == "test"], key=lambda r: r.account.id)

    def _build_xy(metas: list[AccountSplitRecord]) -> tuple[pd.DataFrame, np.ndarray]:
        accs = [m.account for m in metas]
        as_of_map = {m.account.id: m.as_of_time for m in metas}
        X = build_feature_dataframe(accs, tx_by_account, as_of_map, window_days=eff_window_days)
        y = np.array([1 if m.is_mule else 0 for m in metas], dtype=np.int64)
        return X, y

    X_train, y_train = _build_xy(meta_train)
    X_val, y_val = _build_xy(meta_val)
    X_test, y_test = _build_xy(meta_test)

    window_check = check_ordinary_window_consistency(
        X_train, meta_train, X_val, meta_val, X_test, meta_test
    )

    return SplitData(
        X_train=X_train,
        y_train=y_train,
        meta_train=meta_train,
        X_val=X_val,
        y_val=y_val,
        meta_val=meta_val,
        X_test=X_test,
        y_test=y_test,
        meta_test=meta_test,
        train_as_of_cutoff=t_train,
        val_as_of=t_val,
        test_as_of=t_test,
        window_days=eff_window_days,
        window_check=window_check,
    )
