"""Training pipeline for MuleShield Level 2 (Logistic Regression + XGBoost)."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from app.database import SessionLocal
from app.detectors.base import TransactionSnapshot
from app.detectors.rules import FLAG_THRESHOLD
from app.ml.evaluate import (
    ARTIFACTS_DIR,
    compute_rule_scores_for_records,
    compute_rule_scores_split_aware,
    evaluate_predictions,
    print_evaluation_report,
    select_val_threshold,
    summarize_split_positives,
)
from app.ml.features import FEATURE_COLUMNS, FEATURE_DESCRIPTIONS
from app.ml.split import SplitData, build_time_group_splits
from app.models import Account, Transaction
from app.services.detection import run_detection_for_accounts


def _build_logistic_model(seed: int) -> Pipeline:
    """Build Logistic Regression pipeline with median imputation and standardization."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    C=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )


def _build_xgb_model(
    scale_pos_weight: float,
    params: dict[str, Any],
    seed: int,
) -> XGBClassifier:
    """Instantiate an XGBClassifier with explicit imbalance handling."""
    return XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
        **params,
    )


def train_and_evaluate_split(
    split: SplitData,
    all_txs: list[TransactionSnapshot],
    seed: int = 7,
    enforce_window_check: bool = True,
) -> dict[str, Any]:
    """Train Logistic Regression & XGBoost on Train, tune on Val, evaluate all on Test."""
    if enforce_window_check and not split.window_check["passed"]:
        raise RuntimeError(
            "Ordinary-account observation-window consistency check failed (>20% median drift): "
            f"{split.window_check}"
        )

    pos_count = int(split.y_train.sum())
    neg_count = int(len(split.y_train) - pos_count)
    scale_pos_weight = float(neg_count) / float(max(1, pos_count))

    # 1. Baseline B: Logistic Regression
    lr_model = _build_logistic_model(seed)
    lr_model.fit(split.X_train, split.y_train)
    lr_val_probs = lr_model.predict_proba(split.X_val)[:, 1]
    lr_thresh = select_val_threshold(split.y_val, lr_val_probs)
    lr_test_probs = lr_model.predict_proba(split.X_test)[:, 1]
    lr_metrics = evaluate_predictions(split.y_test, lr_test_probs, lr_thresh, split.meta_test)

    # 2. Main Model: XGBoost with small fixed validation-only grid search
    grid = [
        {"max_depth": d, "learning_rate": lr, "n_estimators": n}
        for d in (3, 4)
        for lr in (0.05, 0.1)
        for n in (100, 200)
    ]
    best_val_ap = -1.0
    best_params: dict[str, Any] = grid[0]
    best_xgb: XGBClassifier | None = None

    for params in grid:
        candidate = _build_xgb_model(scale_pos_weight, params, seed)
        candidate.fit(split.X_train, split.y_train)
        val_probs = candidate.predict_proba(split.X_val)[:, 1]
        val_ap = float(average_precision_score(split.y_val, val_probs))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_params = params
            best_xgb = candidate

    assert best_xgb is not None
    xgb_val_probs = best_xgb.predict_proba(split.X_val)[:, 1]
    xgb_thresh = select_val_threshold(split.y_val, xgb_val_probs)
    xgb_test_probs = best_xgb.predict_proba(split.X_test)[:, 1]
    xgb_metrics = evaluate_predictions(split.y_test, xgb_test_probs, xgb_thresh, split.meta_test)

    # 3. Baseline A: Fair Level 1 Rules evaluated on the exact same Test accounts at T_test
    rule_test_scores = compute_rule_scores_for_records(
        split.meta_test, all_txs, as_of_time=split.test_as_of
    )
    rules_metrics = evaluate_predictions(
        split.y_test, rule_test_scores, float(FLAG_THRESHOLD), split.meta_test
    )

    # 4. Feature importance (sorted descending)
    raw_imp = best_xgb.feature_importances_
    feature_importance = sorted(
        [
            {
                "feature": col,
                "description": FEATURE_DESCRIPTIONS.get(col, col),
                "importance": round(float(val), 6),
            }
            for col, val in zip(FEATURE_COLUMNS, raw_imp)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    top_feature = feature_importance[0]["feature"]
    shortcut_warning = None
    if top_feature in ("account_age_days", "is_merchant", "is_individual"):
        shortcut_warning = (
            f"Top XGBoost feature is '{top_feature}' ({feature_importance[0]['importance']:.4f}). "
            "Investigate potential generator shortcut."
        )

    near_perfect_note = None
    if xgb_metrics["pr_auc"] >= 0.98:
        near_perfect_note = (
            f"XGBoost PR-AUC is {xgb_metrics['pr_auc']:.4f} (>=0.98). "
            "Possible synthetic generator artifact: check hard-mule separability vs background."
        )

    # 5. Sanity Checks
    # 5a. Label-shuffle test
    rng = np.random.default_rng(seed + 100)
    y_train_shuffled = rng.permutation(split.y_train)
    shuffled_xgb = _build_xgb_model(scale_pos_weight, best_params, seed)
    shuffled_xgb.fit(split.X_train, y_train_shuffled)
    shuffled_test_probs = shuffled_xgb.predict_proba(split.X_test)[:, 1]
    label_shuffle_ap = float(average_precision_score(split.y_test, shuffled_test_probs))
    test_base_rate = float(np.mean(split.y_test))

    # 5b. Ablation: drop top-3 most important features
    top3_features = [item["feature"] for item in feature_importance[:3]]
    keep_cols = [c for c in FEATURE_COLUMNS if c not in top3_features]
    drop_xgb = _build_xgb_model(scale_pos_weight, best_params, seed)
    drop_xgb.fit(split.X_train[keep_cols], split.y_train)
    drop_test_probs = drop_xgb.predict_proba(split.X_test[keep_cols])[:, 1]
    drop_top3_ap = float(average_precision_score(split.y_test, drop_test_probs))

    # 5c. Clearly labeled ablation: add Level 1 rule score as an extra feature
    train_rule_col = compute_rule_scores_split_aware(split.meta_train, all_txs)
    val_rule_col = compute_rule_scores_split_aware(split.meta_val, all_txs)
    test_rule_col = rule_test_scores

    X_train_rule = split.X_train.copy()
    X_val_rule = split.X_val.copy()
    X_test_rule = split.X_test.copy()
    X_train_rule["level1_rule_score"] = train_rule_col
    X_val_rule["level1_rule_score"] = val_rule_col
    X_test_rule["level1_rule_score"] = test_rule_col

    ablation_xgb = _build_xgb_model(scale_pos_weight, best_params, seed)
    ablation_xgb.fit(X_train_rule, split.y_train)
    _ = select_val_threshold(split.y_val, ablation_xgb.predict_proba(X_val_rule)[:, 1])
    ablation_ap = float(average_precision_score(split.y_test, ablation_xgb.predict_proba(X_test_rule)[:, 1]))

    split_summary = summarize_split_positives(split)

    report = {
        "generated_at": datetime.now(timezone.utc).replace(tzinfo=None, microsecond=0).isoformat(),
        "synthetic_data_notice": (
            "All metrics are evaluated on a synthetic UPI simulation, not production banking data."
        ),
        "split_config": {
            "window_days": split.window_days,
            "train_as_of_cutoff": split.train_as_of_cutoff.isoformat(),
            "val_as_of": split.val_as_of.isoformat(),
            "test_as_of": split.test_as_of.isoformat(),
        },
        "window_check": split.window_check,
        "split_summary": split_summary,
        "xgboost_best_params": best_params,
        "xgboost_val_pr_auc": round(best_val_ap, 4),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "models": {
            "rules": rules_metrics,
            "logistic_regression": lr_metrics,
            "xgboost": xgb_metrics,
        },
        "feature_importance": feature_importance,
        "sanity_checks": {
            "label_shuffle_pr_auc": round(label_shuffle_ap, 4),
            "test_base_rate": round(test_base_rate, 4),
            "dropped_features": top3_features,
            "drop_top3_pr_auc": round(drop_top3_ap, 4),
            "drop_top3_delta": round(drop_top3_ap - xgb_metrics["pr_auc"], 4),
            "with_rule_score_pr_auc": round(ablation_ap, 4),
            "with_rule_score_delta": round(ablation_ap - xgb_metrics["pr_auc"], 4),
            "shortcut_warning": shortcut_warning,
            "near_perfect_note": near_perfect_note,
        },
    }

    feature_medians = {
        col: float(split.X_train[col].median()) if not split.X_train[col].dropna().empty else 0.0
        for col in FEATURE_COLUMNS
    }
    feature_stds = {
        col: float(split.X_train[col].std(ddof=0)) if not split.X_train[col].dropna().empty else 1.0
        for col in FEATURE_COLUMNS
    }

    return {
        "report": report,
        "xgb_model": best_xgb,
        "lr_model": lr_model,
        "xgb_threshold": xgb_thresh,
        "feature_importance": feature_importance,
        "feature_medians": feature_medians,
        "feature_stds": feature_stds,
    }


def save_artifacts(result: dict[str, Any], seed: int) -> None:
    """Persist trained model (git-ignored) and JSON evaluation artifacts (committed)."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    report = result["report"]

    model_bundle = {
        "model": result["xgb_model"],
        "model_type": "xgboost",
        "feature_columns": FEATURE_COLUMNS,
        "feature_descriptions": FEATURE_DESCRIPTIONS,
        "feature_medians": result["feature_medians"],
        "feature_stds": result["feature_stds"],
        "feature_importance": result["feature_importance"],
        "threshold": result["xgb_threshold"],
        "window_days": report["split_config"]["window_days"],
        "seed": seed,
    }
    joblib.dump(model_bundle, ARTIFACTS_DIR / "model.joblib")

    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (ARTIFACTS_DIR / "feature_importance.json").write_text(
        json.dumps(result["feature_importance"], indent=2), encoding="utf-8"
    )
    pr_curves = {
        model_key: report["models"][model_key]["pr_curve"]
        for model_key in ("rules", "logistic_regression", "xgboost")
    }
    (ARTIFACTS_DIR / "pr_curves.json").write_text(
        json.dumps(pr_curves, indent=2), encoding="utf-8"
    )


def main() -> None:
    """Train Level 2 models on the seeded database and save artifacts."""
    parser = argparse.ArgumentParser(description="Train MuleShield Level 2 ML models.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for split/training.")
    args = parser.parse_args()

    with SessionLocal() as db:
        accounts = db.query(Account).all()
        txs = db.query(Transaction).all()

    if len(accounts) < 100 or not txs:
        raise RuntimeError(
            "Database is empty or too small. Run `python -m app.data_generator --scale large --seed 7` first."
        )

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
    split = build_time_group_splits(accounts, txs, seed=args.seed)
    result = train_and_evaluate_split(split, all_tx_snaps, seed=args.seed)
    save_artifacts(result, seed=args.seed)

    # Populate ml_score and ml_top_features in the current DB so uvicorn immediately serves ML scores
    with SessionLocal() as db:
        evaluated, flagged, _ = run_detection_for_accounts(db)
        print(f"Updated DB detection results with ML scores ({evaluated} accounts, {flagged} rule-flagged).")

    print_evaluation_report(result["report"])
    print(f"\nSaved artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
