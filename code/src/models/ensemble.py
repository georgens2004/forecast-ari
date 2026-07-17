from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def combine_prediction_files(
    prediction_paths: list[Path],
    *,
    method: str = "mean",
    weights: list[float] | None = None,
) -> pd.DataFrame:
    frames = []
    join_cols = [
        "series_id",
        "geo_id",
        "geo_unit_name",
        "age_group",
        "syndrome",
        "issue_date",
        "target_date",
        "horizon",
        "actual",
    ]
    for idx, path in enumerate(prediction_paths):
        frame = pd.read_csv(path, parse_dates=["issue_date", "target_date"])
        frame = frame.rename(columns={"prediction": f"prediction_{idx}"})
        available_join_cols = [column for column in join_cols if column in frame.columns]
        frame = frame[available_join_cols + [f"prediction_{idx}"]].copy()
        frames.append(frame)

    base_cols = [column for column in join_cols if column in frames[0].columns]
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=base_cols, how="inner")

    pred_cols = [column for column in merged.columns if column.startswith("prediction_")]
    values = merged[pred_cols].to_numpy(dtype=float)

    if method == "mean":
        merged["prediction"] = values.mean(axis=1)
    elif method == "median":
        merged["prediction"] = np.median(values, axis=1)
    elif method == "weighted":
        w = np.asarray(weights if weights is not None else [1.0] * len(pred_cols), dtype=float)
        w = w / w.sum()
        merged["prediction"] = values @ w
    elif method == "adaptive":
        merged = merged.sort_values(["series_id", "horizon", "issue_date", "target_date"]).reset_index(drop=True)
        merged["prediction"] = np.nan
        lookback = 8
        epsilon = 1e-6

        for _, idxs in merged.groupby(["series_id", "horizon"], sort=False).groups.items():
            history_errors = [[] for _ in pred_cols]
            for idx in idxs:
                row = merged.loc[idx]
                usable_weights = []
                for model_idx, errors in enumerate(history_errors):
                    recent = errors[-lookback:]
                    if recent:
                        usable_weights.append(1.0 / (float(np.mean(recent)) + epsilon))
                    else:
                        usable_weights.append(1.0)
                w = np.asarray(usable_weights, dtype=float)
                w = w / w.sum()
                merged.at[idx, "prediction"] = float(merged.loc[idx, pred_cols].to_numpy(dtype=float) @ w)
                actual = float(row["actual"])
                for model_idx, pred_col in enumerate(pred_cols):
                    pred = float(row[pred_col])
                    history_errors[model_idx].append(abs(pred - actual))
    elif method == "adaptive_horizon":
        merged = merged.sort_values(["horizon", "issue_date", "target_date", "series_id"]).reset_index(drop=True)
        merged["prediction"] = np.nan
        lookback = 64
        epsilon = 1e-6

        for _, idxs in merged.groupby(["horizon"], sort=False).groups.items():
            history_errors = [[] for _ in pred_cols]
            for idx in idxs:
                row = merged.loc[idx]
                usable_weights = []
                for errors in history_errors:
                    recent = errors[-lookback:]
                    if recent:
                        usable_weights.append(1.0 / (float(np.mean(recent)) + epsilon))
                    else:
                        usable_weights.append(1.0)
                w = np.asarray(usable_weights, dtype=float)
                w = w / w.sum()
                merged.at[idx, "prediction"] = float(merged.loc[idx, pred_cols].to_numpy(dtype=float) @ w)
                actual = float(row["actual"])
                for model_idx, pred_col in enumerate(pred_cols):
                    pred = float(row[pred_col])
                    history_errors[model_idx].append(abs(pred - actual))
    else:
        raise ValueError(f"Unsupported ensemble method '{method}'.")

    return merged[base_cols + ["prediction"]]
