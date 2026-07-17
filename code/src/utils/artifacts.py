from __future__ import annotations

import os
from hashlib import md5
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.io import write_json
from src.utils.paths import RESEARCH_DIR, ensure_dir


def init_experiment_dir(experiment_id: str) -> Path:
    root = ensure_dir(RESEARCH_DIR / experiment_id)
    ensure_dir(root / "plots")
    return root


def write_predictions(path: Path, predictions: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)


def write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    write_json(path, metrics)


def write_prediction_plots(experiment_dir: Path, predictions: pd.DataFrame, *, task_kind: str) -> list[str]:
    if predictions.empty:
        return []

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = experiment_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for existing in plots_dir.glob("*.png"):
        existing.unlink()
    written: list[str] = []

    if task_kind == "classification":
        ordered = predictions.sort_values("issue_date").copy()
        aggregated = (
            ordered.groupby("issue_date", as_index=False)
            .agg(
                actual_rate=("actual", "mean"),
                predicted_rate=("prediction", "mean"),
                probability=("probability", "mean") if "probability" in ordered.columns else ("prediction", "mean"),
            )
        )
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(aggregated["issue_date"], aggregated["actual_rate"], label="Actual positive rate", linewidth=2)
        ax.plot(aggregated["issue_date"], aggregated["predicted_rate"], label="Predicted positive rate", linewidth=2)
        if "probability" in ordered.columns:
            ax.plot(aggregated["issue_date"], aggregated["probability"], label="Mean predicted probability", linewidth=2, linestyle="--")
        ax.set_title("Peak Prediction Summary Over Issue Dates")
        ax.set_xlabel("Issue date")
        ax.set_ylabel("Rate / probability")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        path = plots_dir / "peak_prediction_summary.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path.name)
        return written

    ordered = predictions.sort_values(["horizon", "target_date", "geo_id", "age_group"]).copy()

    for horizon, horizon_frame in ordered.groupby("horizon"):
        aggregated = (
            horizon_frame.groupby("target_date", as_index=False)
            .agg(actual=("actual", "mean"), prediction=("prediction", "mean"))
            .sort_values("target_date")
        )
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(aggregated["target_date"], aggregated["actual"], label="Actual", linewidth=2)
        ax.plot(aggregated["target_date"], aggregated["prediction"], label="Prediction", linewidth=2)
        ax.set_title(f"Forecast Summary, Horizon {horizon}")
        ax.set_xlabel("Target date")
        ax.set_ylabel("Target value")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        path = plots_dir / f"forecast_h{horizon}_summary.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path.name)

    series_counts = ordered["series_id"].value_counts()
    top_series = series_counts.index[: min(4, len(series_counts))]
    for series_index, series_id in enumerate(top_series, start=1):
        series_frame = ordered[ordered["series_id"] == series_id].copy()
        if series_frame.empty:
            continue
        horizons = sorted(series_frame["horizon"].dropna().unique().tolist())
        fig, axes = plt.subplots(len(horizons), 1, figsize=(12, max(4, 3 * len(horizons))), sharex=False)
        if len(horizons) == 1:
            axes = [axes]
        for ax, horizon in zip(axes, horizons):
            horizon_frame = series_frame[series_frame["horizon"] == horizon].sort_values("target_date")
            ax.plot(horizon_frame["target_date"], horizon_frame["actual"], label="Actual", linewidth=2)
            ax.plot(horizon_frame["target_date"], horizon_frame["prediction"], label="Prediction", linewidth=2)
            ax.set_title(f"{series_id} | Horizon {horizon}")
            ax.set_xlabel("Target date")
            ax.set_ylabel("Target value")
            ax.legend()
            ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        series_hash = md5(series_id.encode("utf-8")).hexdigest()[:10]
        path = plots_dir / f"series_{series_index:02d}_{series_hash}_trajectories.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path.name)

    return written
