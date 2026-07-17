from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)


def regression_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    actual = frame["actual"].astype(float)
    prediction = frame["prediction"].astype(float)
    metrics = {
        "rows": int(len(frame)),
        "mae": float(mean_absolute_error(actual, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(actual, prediction))),
        "bias": float((prediction - actual).mean()),
    }
    baseline_error = frame.get("baseline_abs_error")
    if baseline_error is not None and float(np.abs(baseline_error).sum()) > 0.0:
        metrics["relative_mae_vs_baseline"] = float(metrics["mae"] / np.abs(baseline_error).mean())
    return metrics


def classification_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    actual = frame["actual"].astype(int)
    prediction = frame["prediction"].astype(int)
    metrics = {
        "rows": int(len(frame)),
        "precision": float(precision_score(actual, prediction, zero_division=0)),
        "recall": float(recall_score(actual, prediction, zero_division=0)),
        "f1": float(f1_score(actual, prediction, zero_division=0)),
    }
    if "probability" in frame.columns:
        metrics["brier_score"] = float(brier_score_loss(actual, frame["probability"].astype(float)))
    return metrics


def summarize_metrics(frame: pd.DataFrame, *, task_kind: str) -> dict[str, Any]:
    summary: dict[str, Any] = {"overall": {}}
    if task_kind == "classification":
        summary["overall"] = classification_metrics(frame)
    else:
        summary["overall"] = regression_metrics(frame)

    by_horizon: dict[str, Any] = {}
    if "horizon" in frame.columns:
        for horizon, group in frame.groupby("horizon"):
            by_horizon[str(horizon)] = (
                classification_metrics(group) if task_kind == "classification" else regression_metrics(group)
            )
    summary["by_horizon"] = by_horizon
    return summary
