"""Machine-learning fraud detector wrapping the trained XGBoost artifact."""

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from app.detectors.base import (
    AccountSnapshot,
    Detector,
    DetectorContext,
    DetectorOutput,
    TransactionSnapshot,
)
from app.ml.features import (
    DEFAULT_WINDOW_DAYS,
    FEATURE_COLUMNS,
    FEATURE_DESCRIPTIONS,
    build_feature_dataframe,
    compute_account_features,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "artifacts" / "model.joblib"


def _format_feature_value(name: str, value: float | None) -> str:
    """Format a feature value into a concise human-readable string."""
    if value is None or np.isnan(value):
        return "N/A (no matched inflow-outflow pairs)"
    if name in ("total_in", "total_out", "mean_in_amount", "median_in_amount", "max_in_amount", "mean_out_amount", "median_out_amount", "max_out_amount"):
        return f"INR {value:,.2f}"
    if name in ("outflow_frac_within_10m", "outflow_frac_within_30m", "outflow_frac_within_60m"):
        return f"{value * 100:.1f}%"
    if name in ("pass_through_ratio", "in_out_degree_ratio", "tx_per_day"):
        return f"{value:.2f}"
    if name in ("median_holding_minutes", "min_holding_minutes"):
        return f"{value:.1f} min"
    if name == "account_age_days":
        return f"{value:.1f} days"
    if name in ("is_individual", "is_merchant"):
        return "Yes" if value >= 0.5 else "No"
    return f"{int(round(value))}"


class MLDetector(Detector):
    """Loads the persisted XGBoost model and scores accounts on behavioral features."""

    name = "ml"

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.bundle: dict[str, Any] | None = None
        self.model: xgb.XGBClassifier | None = None
        self.feature_columns: list[str] = FEATURE_COLUMNS
        self.window_days: int = DEFAULT_WINDOW_DAYS
        self.load_error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            self.bundle = None
            self.model = None
            self.load_error = (
                f"ML model file not found at {self.model_path.name}. "
                "Run `python -m app.ml.train` to enable ML scoring."
            )
            return
        try:
            bundle = joblib.load(self.model_path)
            self.bundle = bundle
            self.model = bundle["model"]
            self.feature_columns = bundle.get("feature_columns", FEATURE_COLUMNS)
            self.window_days = int(bundle.get("window_days", DEFAULT_WINDOW_DAYS))
            self.load_error = None
        except Exception as exc:  # pragma: no cover - defensive fallback
            self.bundle = None
            self.model = None
            self.load_error = f"Failed to load ML model: {exc}"

    @property
    def is_available(self) -> bool:
        """Return True when a trained model artifact is loaded and ready."""
        return self.model is not None

    def _explain_row(
        self,
        row_values: pd.Series,
        contribs: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Extract top-k contributing features from TreeSHAP log-odds contributions."""
        items: list[dict[str, Any]] = []
        # Last entry in contribs is bias term; skip it
        for idx, col in enumerate(self.feature_columns):
            raw_val = float(row_values[col])
            val_clean = None if np.isnan(raw_val) else round(raw_val, 4)
            contrib = float(contribs[idx])
            desc = FEATURE_DESCRIPTIONS.get(col, col)
            val_str = _format_feature_value(col, val_clean)
            direction = "increases_risk" if contrib >= 0.0 else "decreases_risk"
            effect = "pushes risk up" if contrib >= 0.0 else "pushes risk down"
            items.append(
                {
                    "feature": col,
                    "description": desc,
                    "value": val_clean,
                    "display_value": val_str,
                    "contribution": round(contrib, 4),
                    "direction": direction,
                    "summary": f"{desc}: {val_str} ({effect})",
                }
            )
        items.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        return items[:top_k]

    def score_batch(
        self,
        accounts: list[AccountSnapshot],
        tx_by_account: dict[str, list[TransactionSnapshot]],
        as_of_time: datetime,
        top_k: int = 5,
    ) -> dict[str, tuple[float, list[dict[str, Any]]]]:
        """Score a batch of accounts, returning {account_id: (ml_score_0_100, top_features)}."""
        if not self.is_available or not accounts:
            return {}

        assert self.model is not None
        X = build_feature_dataframe(
            accounts,
            tx_by_account,
            as_of_times=as_of_time,
            window_days=self.window_days,
        )[self.feature_columns]

        probs = self.model.predict_proba(X)[:, 1]
        booster = self.model.get_booster()
        dmat = xgb.DMatrix(X, feature_names=self.feature_columns)
        all_contribs = booster.predict(dmat, pred_contribs=True)

        results: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        for idx, acc in enumerate(accounts):
            score_0_100 = round(float(probs[idx]) * 100.0, 2)
            top_feats = self._explain_row(X.iloc[idx], all_contribs[idx], top_k=top_k)
            results[acc.id] = (score_0_100, top_feats)
        return results

    def score_account(
        self,
        account: AccountSnapshot,
        account_transactions: list[TransactionSnapshot],
        as_of_time: datetime,
        top_k: int = 5,
    ) -> tuple[float | None, list[dict[str, Any]]]:
        """Score one account and return (ml_score_0_100, top_contributing_features)."""
        if not self.is_available:
            return None, []
        batch = self.score_batch(
            [account],
            {account.id: account_transactions},
            as_of_time=as_of_time,
            top_k=top_k,
        )
        score, top_feats = batch[account.id]
        return score, top_feats

    def evaluate(
        self,
        account: AccountSnapshot,
        account_transactions: list[TransactionSnapshot],
        context: DetectorContext,
    ) -> DetectorOutput:
        """Implement the standard Detector interface (returns 0-100 rounded points & reasons)."""
        if not self.is_available:
            return DetectorOutput(points=0, reasons=[])

        score, top_feats = self.score_account(
            account, account_transactions, as_of_time=context.reference_time
        )
        if score is None:
            return DetectorOutput(points=0, reasons=[])
        reasons = [feat["summary"] for feat in top_feats]
        return DetectorOutput(points=int(round(score)), reasons=reasons)
