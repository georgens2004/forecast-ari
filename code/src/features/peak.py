from __future__ import annotations

import numpy as np
import pandas as pd


def add_peak_labels(df: pd.DataFrame, *, target_col: str) -> pd.DataFrame:
    out = df.copy()
    out["smoothed_target"] = (
        out.groupby("series_id")[target_col]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    peak_rows = (
        out.groupby(["series_id", "season_id"])["smoothed_target"]
        .idxmax()
        .dropna()
        .astype(int)
        .tolist()
    )
    peak_frame = out.loc[peak_rows, ["series_id", "season_id", "week_start_date", "smoothed_target"]].rename(
        columns={"week_start_date": "season_peak_date", "smoothed_target": "season_peak_value"}
    )
    out = out.merge(peak_frame, on=["series_id", "season_id"], how="left")
    out["weeks_to_peak"] = ((out["season_peak_date"] - out["week_start_date"]).dt.days / 7.0).round().astype("Int64")
    for k in (1, 2, 4):
        out[f"peak_within_{k}_weeks"] = np.where(
            out["weeks_to_peak"].notna() & out["weeks_to_peak"].between(0, k),
            1,
            0,
        )
    return out
