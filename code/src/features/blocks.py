from __future__ import annotations

import numpy as np
import pandas as pd


def add_lag_features(df: pd.DataFrame, *, target_col: str, lags: list[int]) -> pd.DataFrame:
    out = df.copy()
    for lag in sorted(set(lags)):
        out[f"{target_col}_lag_{lag}"] = out.groupby("series_id")[target_col].shift(lag)
    return out


def add_rolling_features(df: pd.DataFrame, *, target_col: str, windows: list[int]) -> pd.DataFrame:
    out = df.copy()
    grouped = out.groupby("series_id")[target_col]
    for window in sorted(set(windows)):
        shifted = grouped.shift(1)
        out[f"{target_col}_roll_mean_{window}"] = shifted.groupby(out["series_id"]).rolling(window).mean().reset_index(level=0, drop=True)
        out[f"{target_col}_roll_std_{window}"] = shifted.groupby(out["series_id"]).rolling(window).std().reset_index(level=0, drop=True)
    return out


def add_growth_features(df: pd.DataFrame, *, target_col: str) -> pd.DataFrame:
    out = df.copy()
    lag_1 = out[f"{target_col}_lag_1"]
    lag_2 = out[f"{target_col}_lag_2"]
    out[f"{target_col}_growth_1w"] = lag_1 - lag_2
    out[f"{target_col}_pct_growth_1w"] = np.where(lag_2.abs() > 1e-9, (lag_1 - lag_2) / lag_2, 0.0)
    return out


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    iso = out["week_start_date"].dt.isocalendar()
    week = iso.week.astype(int)
    out["week_of_year"] = week
    out["month"] = out["week_start_date"].dt.month
    out["year_num"] = out["week_start_date"].dt.year
    out["week_sin"] = np.sin(2 * np.pi * week / 52.0)
    out["week_cos"] = np.cos(2 * np.pi * week / 52.0)
    out["season_progress"] = np.where(week >= 40, week - 39, week + 13)
    return out


def add_aggregate_features(df: pd.DataFrame, *, target_col: str) -> pd.DataFrame:
    out = df.copy()
    group_cols = ["week_start_date", "age_group", "syndrome"]
    national = (
        out.groupby(group_cols, as_index=False)[target_col]
        .sum()
        .rename(columns={target_col: "national_target"})
    )
    out = out.merge(national, on=group_cols, how="left")
    out["share_of_national_target"] = np.where(out["national_target"] > 0, out[target_col] / out["national_target"], 0.0)
    return out


def add_future_targets(df: pd.DataFrame, *, target_col: str, horizons: list[int]) -> pd.DataFrame:
    out = df.copy()
    for horizon in sorted(set(horizons)):
        out[f"target_t_plus_{horizon}"] = out.groupby("series_id")[target_col].shift(-horizon)
        out[f"target_date_h{horizon}"] = out.groupby("series_id")["week_start_date"].shift(-horizon)
    return out


def add_shifted_covariate_features(df: pd.DataFrame, *, columns: list[str], lags: list[int]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column not in out.columns:
            continue
        for lag in sorted(set(lags)):
            out[f"{column}_lag_{lag}"] = out.groupby("series_id")[column].shift(lag)
    return out
