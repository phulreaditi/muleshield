"""Rigorous evaluation, baseline comparison, sanity checks, and multi-seed aggregation."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import random
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base, SessionLocal
from app.detectors.base import AccountSnapshot, DetectorContext, TransactionSnapshot
from app.detectors.rules import FLAG_THRESHOLD, RuleBasedDetector, build_transfer_adjacency
from app.ml.features import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS
from app.ml.split import AccountSplitRecord, SplitData, build_time_group_splits
from app.models import Account, Transaction

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts"


def select_val_threshold(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    """Choose the classification threshold on Validation ONLY by maximizing F1."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_scores)
    if len(thresholds) == 0:
        return 0.5
    best_f1 = -1.0
    best_thresh = 0.5
    for idx, thresh in enumerate(thresholds):
        p = float(precisions[idx])
        r = float(recalls[idx])
        if p + r <= 0.0:
            continue
        f1 = 2.0 * p * r / (p + r)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)
    return best_thresh


def _downsample_pr_curve(
    precisions: np.ndarray,
    recalls: np.ndarray,
    thresholds: np.ndarray,
    max_points: int = 80,
) -> list[dict[str, float | None]]:
    """Convert sklearn precision_recall_curve arrays into clean JSON points."""
    # Reverse so recall increases from 0 -> 1
    p_rev = precisions[::-1]
    r_rev = recalls[::-1]
    t_rev = list(thresholds[::-1]) + [None]

    n = len(p_rev)
    if n <= max_points:
        indices = list(range(n))
    else:
        indices = sorted(set(np.linspace(0, n - 1, max_points, dtype=int).tolist()))

    return [
        {
            "recall": round(float(r_rev[i]), 4),
            "precision": round(float(p_rev[i]), 4),
            "threshold": round(float(t_rev[i]), 4) if t_rev[i] is not None else None,
        }
        for i in indices
    ]


def evaluate_predictions(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    meta_records: list[AccountSplitRecord],
) -> dict[str, Any]:
    """Compute PR-AUC, precision@k, recall@90%P, confusion counts, and cohort breakdowns."""
    pr_auc = float(average_precision_score(y_true, scores))
    y_pred = (scores >= threshold).astype(np.int64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0

    order = np.argsort(-scores, kind="stable")
    p_at_k: dict[str, float] = {}
    for k in (10, 25, 50):
        top_k = order[: min(k, len(order))]
        p_at_k[f"precision_at_{k}"] = float(np.mean(y_true[top_k])) if len(top_k) > 0 else 0.0

    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    valid_recalls = [
        float(r)
        for p, r in zip(precisions, recalls)
        if p >= 0.90 and r > 0.0
    ]
    recall_at_90p = max(valid_recalls) if valid_recalls else None

    # Cohort breakdowns
    cohort_totals: dict[str, int] = defaultdict(int)
    cohort_flagged: dict[str, int] = defaultdict(int)
    for idx, rec in enumerate(meta_records):
        cohort_totals[rec.eval_cohort] += 1
        if y_pred[idx] == 1:
            cohort_flagged[rec.eval_cohort] += 1

    easy_tot = cohort_totals["easy_mule"]
    hard_tot = cohort_totals["hard_mule"]
    la_tot = cohort_totals["lookalike"]
    ord_tot = cohort_totals["ordinary"]

    return {
        "pr_auc": round(pr_auc, 4),
        "threshold": round(float(threshold), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "precision_at_10": round(p_at_k["precision_at_10"], 4),
        "precision_at_25": round(p_at_k["precision_at_25"], 4),
        "precision_at_50": round(p_at_k["precision_at_50"], 4),
        "recall_at_90_precision": round(recall_at_90p, 4) if recall_at_90p is not None else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "easy_mule_recall": round(cohort_flagged["easy_mule"] / easy_tot, 4) if easy_tot else None,
        "easy_mule_counts": f"{cohort_flagged['easy_mule']}/{easy_tot}",
        "hard_mule_recall": round(cohort_flagged["hard_mule"] / hard_tot, 4) if hard_tot else None,
        "hard_mule_counts": f"{cohort_flagged['hard_mule']}/{hard_tot}",
        "lookalike_fpr": round(cohort_flagged["lookalike"] / la_tot, 4) if la_tot else None,
        "lookalike_counts": f"{cohort_flagged['lookalike']}/{la_tot}",
        "ordinary_fpr": round(cohort_flagged["ordinary"] / ord_tot, 4) if ord_tot else None,
        "ordinary_counts": f"{cohort_flagged['ordinary']}/{ord_tot}",
        "pr_curve": _downsample_pr_curve(precisions, recalls, thresholds),
    }


def compute_rule_scores_for_records(
    records: list[AccountSplitRecord],
    all_txs: list[TransactionSnapshot],
    as_of_time: datetime,
) -> np.ndarray:
    """Evaluate Level 1 rules at `as_of_time` using only transactions <= `as_of_time`."""
    txs_up_to = [tx for tx in all_txs if tx.timestamp <= as_of_time]
    tx_by_acc: dict[str, list[TransactionSnapshot]] = defaultdict(list)
    for tx in txs_up_to:
        tx_by_acc[tx.sender_id].append(tx)
        tx_by_acc[tx.receiver_id].append(tx)

    adjacency = build_transfer_adjacency(txs_up_to)
    context = DetectorContext(reference_time=as_of_time, all_transactions=txs_up_to)
    detector = RuleBasedDetector()

    scores = []
    for rec in records:
        out = detector.evaluate(
            rec.account,
            tx_by_acc.get(rec.account.id, []),
            context,
            adjacency=adjacency,
        )
        scores.append(float(out.points))
    return np.array(scores, dtype=np.float64)


def compute_rule_scores_split_aware(
    records: list[AccountSplitRecord],
    all_txs: list[TransactionSnapshot],
) -> np.ndarray:
    """Compute per-record rule scores strictly <= each record's `as_of_time` (for ablation only)."""
    by_as_of: dict[datetime, list[tuple[int, AccountSplitRecord]]] = defaultdict(list)
    for idx, rec in enumerate(records):
        by_as_of[rec.as_of_time].append((idx, rec))

    out_scores = np.zeros(len(records), dtype=np.float64)
    for as_of, indexed_recs in by_as_of.items():
        subset_scores = compute_rule_scores_for_records(
            [r for _, r in indexed_recs], all_txs, as_of_time=as_of
        )
        for (orig_idx, _), sc in zip(indexed_recs, subset_scores):
            out_scores[orig_idx] = sc
    return out_scores


def summarize_split_positives(split: SplitData) -> dict[str, Any]:
    """Count positives per split and cohort; flag any split with < 20 positives."""
    summary: dict[str, Any] = {}
    warnings: list[str] = []
    for name, metas in (
        ("train", split.meta_train),
        ("val", split.meta_val),
        ("test", split.meta_test),
    ):
        total = len(metas)
        positives = sum(1 for m in metas if m.is_mule)
        easy = sum(1 for m in metas if m.is_mule and m.eval_cohort == "easy_mule")
        hard = sum(1 for m in metas if m.is_mule and m.eval_cohort == "hard_mule")
        lookalikes = sum(1 for m in metas if m.eval_cohort == "lookalike")
        summary[name] = {
            "total": total,
            "positives": positives,
            "base_rate": round(positives / total, 4) if total else 0.0,
            "easy_mules": easy,
            "hard_mules": hard,
            "lookalikes": lookalikes,
        }
        if positives < 20:
            warnings.append(f"Split '{name}' has only {positives} positive accounts (< 20).")
    summary["warnings"] = warnings
    return summary


def print_evaluation_report(report: dict[str, Any]) -> None:
    """Print formatted evaluation tables, window checks, positive counts, and sanity checks."""
    print("\n=== Ordinary Account Observation-Window Check ===")
    wc = report["window_check"]
    for split_name in ("train", "val", "test"):
        m = wc["medians"][split_name]
        print(
            f"  {split_name:<5} (n={int(m['count']):>4}): "
            f"median n_in={m['n_in']:.2f}, total_in={m['total_in']:.2f}, tx_per_day={m['tx_per_day']:.4f}"
        )
    print(f"  Relative diffs: {wc['relative_diffs']} | passed={wc['passed']}")

    print("\n=== Split Positive Counts ===")
    pos = report["split_summary"]
    for split_name in ("train", "val", "test"):
        s = pos[split_name]
        print(
            f"  {split_name:<5}: {s['positives']:>3}/{s['total']:<4} mules "
            f"(base_rate={s['base_rate']:.3f}, easy={s['easy_mules']}, hard={s['hard_mules']}, lookalikes={s['lookalikes']})"
        )
    for w in pos.get("warnings", []):
        print(f"  [WARNING] {w}")

    print("\n=== Test Set Model Comparison (Held-Out Accounts) ===")
    header = (
        f"{'Model':<20} {'PR-AUC':>7} {'Thresh':>7} {'Prec':>7} {'Rec':>7} "
        f"{'P@10':>6} {'P@25':>6} {'P@50':>6} {'R@90P':>7} "
        f"{'EasyR':>7} {'HardR':>7} {'LA_FPR':>7} {'Ord_FPR':>8}"
    )
    print(header)
    print("-" * len(header))
    for key, label in (
        ("rules", "Level 1 Rules"),
        ("logistic_regression", "Logistic Regression"),
        ("xgboost", "XGBoost"),
    ):
        m = report["models"][key]
        r90 = f"{m['recall_at_90_precision']:.3f}" if m["recall_at_90_precision"] is not None else "  N/A"
        print(
            f"{label:<20} {m['pr_auc']:>7.4f} {m['threshold']:>7.3f} {m['precision']:>7.3f} {m['recall']:>7.3f} "
            f"{m['precision_at_10']:>6.2f} {m['precision_at_25']:>6.2f} {m['precision_at_50']:>6.2f} {r90:>7} "
            f"{m['easy_mule_recall'] or 0.0:>7.3f} {m['hard_mule_recall'] or 0.0:>7.3f} "
            f"{m['lookalike_fpr'] or 0.0:>7.3f} {m['ordinary_fpr'] or 0.0:>8.4f}"
        )
        print(
            f"    Confusion: TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']} | "
            f"Easy={m['easy_mule_counts']} Hard={m['hard_mule_counts']} LA={m['lookalike_counts']} Ord={m['ordinary_counts']}"
        )

    sc = report["sanity_checks"]
    print("\n=== Sanity Checks & Ablations ===")
    print(
        f"  Label-shuffle PR-AUC : {sc['label_shuffle_pr_auc']:.4f} "
        f"(test base rate={sc['test_base_rate']:.4f})"
    )
    print(
        f"  Drop top-3 features  : {sc['drop_top3_pr_auc']:.4f} "
        f"(dropped={sc['dropped_features']}, delta={sc['drop_top3_delta']:+.4f})"
    )
    print(
        f"  + Rule score ablation: {sc['with_rule_score_pr_auc']:.4f} "
        f"(delta={sc['with_rule_score_delta']:+.4f})"
    )
    if sc.get("shortcut_warning"):
        print(f"  [SHORTCUT WARNING] {sc['shortcut_warning']}")
    if sc.get("near_perfect_note"):
        print(f"  [ARTIFACT CHECK] {sc['near_perfect_note']}")


def run_multi_seed_evaluation(seeds: list[int]) -> dict[str, Any]:
    """Generate fresh large datasets for each seed, train, evaluate, and aggregate mean +/- std."""
    from app.data_generator import seed_database
    from app.ml.train import train_and_evaluate_split

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        print(f"\n==================== SEED {seed} ====================")
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        try:
            with SessionMaker() as db:
                seed_database(db=db, scale="large", seed=seed)
                accounts = db.query(Account).all()
                txs = db.query(Transaction).all()

            split = build_time_group_splits(accounts, txs, seed=seed)
            all_tx_snaps = [
                TransactionSnapshot(
                    id=t.id,
                    sender_id=t.sender_id,
                    receiver_id=t.receiver_id,
                    amount=float(t.amount),
                    timestamp=t.timestamp,
                    status=t.status,
                )
                for t in txs
            ]
            result = train_and_evaluate_split(split, all_tx_snaps, seed=seed)
            report = result["report"]
            report["seed"] = seed
            print_evaluation_report(report)
            per_seed.append(report)
        finally:
            Base.metadata.drop_all(bind=engine)

    # Aggregate mean +/- std across seeds
    metric_keys = [
        "pr_auc",
        "precision",
        "recall",
        "precision_at_10",
        "precision_at_25",
        "precision_at_50",
        "recall_at_90_precision",
        "easy_mule_recall",
        "hard_mule_recall",
        "lookalike_fpr",
        "ordinary_fpr",
    ]
    aggregated: dict[str, dict[str, Any]] = {}
    for model_key in ("rules", "logistic_regression", "xgboost"):
        aggregated[model_key] = {}
        for mk in metric_keys:
            vals = [r["models"][model_key][mk] for r in per_seed if r["models"][model_key][mk] is not None]
            if vals:
                aggregated[model_key][mk] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "std": round(float(np.std(vals, ddof=0)), 4),
                    "n": len(vals),
                }
            else:
                aggregated[model_key][mk] = None

    print("\n==================== MULTI-SEED SUMMARY (MEAN +/- STD) ====================")
    print(f"Seeds: {seeds}")
    for model_key, label in (
        ("rules", "Level 1 Rules"),
        ("logistic_regression", "Logistic Regression"),
        ("xgboost", "XGBoost"),
    ):
        m = aggregated[model_key]
        r90 = (
            f"{m['recall_at_90_precision']['mean']:.3f}+/-{m['recall_at_90_precision']['std']:.3f}"
            if m["recall_at_90_precision"] is not None
            else "N/A"
        )
        print(
            f"  {label:<20}: PR-AUC={m['pr_auc']['mean']:.4f}+/-{m['pr_auc']['std']:.4f} | "
            f"P={m['precision']['mean']:.3f}+/-{m['precision']['std']:.3f} | "
            f"R={m['recall']['mean']:.3f}+/-{m['recall']['std']:.3f} | "
            f"P@25={m['precision_at_25']['mean']:.3f}+/-{m['precision_at_25']['std']:.3f} | "
            f"R@90P={r90} | "
            f"EasyR={m['easy_mule_recall']['mean']:.3f}+/-{m['easy_mule_recall']['std']:.3f} | "
            f"HardR={m['hard_mule_recall']['mean']:.3f}+/-{m['hard_mule_recall']['std']:.3f}"
        )

    return {"seeds": seeds, "aggregated": aggregated, "per_seed": per_seed}


def main() -> None:
    """CLI entry point: evaluate current DB or run multi-seed evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate MuleShield Level 2 models.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of seeds (e.g. --seeds 7 8 9) for multi-seed evaluation.",
    )
    args = parser.parse_args()

    if args.seeds:
        run_multi_seed_evaluation(args.seeds)
        return

    metrics_path = ARTIFACTS_DIR / "metrics.json"
    model_path = ARTIFACTS_DIR / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python -m app.ml.train` first."
        )

    if metrics_path.exists():
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        print_evaluation_report(report)
        return

    # Fallback: evaluate saved model directly against current DB
    with SessionLocal() as db:
        accounts = db.query(Account).all()
        txs = db.query(Transaction).all()
    split = build_time_group_splits(accounts, txs, seed=7)
    bundle = joblib.load(model_path)
    model = bundle["pipeline"]
    val_probs = model.predict_proba(split.X_val)[:, 1]
    test_probs = model.predict_proba(split.X_test)[:, 1]
    thresh = select_val_threshold(split.y_val, val_probs)
    metrics = evaluate_predictions(split.y_test, test_probs, thresh, split.meta_test)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
