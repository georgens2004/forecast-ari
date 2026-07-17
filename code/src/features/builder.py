from __future__ import annotations

import pandas as pd

from src.features.blocks import (
    add_aggregate_features,
    add_calendar_features,
    add_future_targets,
    add_growth_features,
    add_lag_features,
    add_rolling_features,
    add_shifted_covariate_features,
)
from src.features.peak import add_peak_labels


def prepare_base_frame(
    df: pd.DataFrame,
    *,
    target_col: str,
    syndrome: str = "ARI",
    age_groups: list[str] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    out = out[out["syndrome"].eq(syndrome)].copy()
    if age_groups:
        out = out[out["age_group"].isin(age_groups)].copy()
    out = out.sort_values(["geo_id", "age_group", "week_start_date"]).reset_index(drop=True)
    out["series_id"] = out["geo_id"] + "::" + out["age_group"] + "::" + out["syndrome"]
    if target_col not in out.columns:
        raise KeyError(f"Target column '{target_col}' is not available in the dataset.")
    return out


def build_feature_table(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, list[str]]:
    dataset_cfg = config["dataset"]
    features_cfg = config.get("features", {})
    target_col = dataset_cfg["target_column"]
    horizons = config["task"]["horizons"]

    base = prepare_base_frame(
        df,
        target_col=target_col,
        syndrome=dataset_cfg.get("syndrome", "ARI"),
        age_groups=dataset_cfg.get("age_groups"),
    )

    feature_columns: list[str] = []
    lag_cfg = features_cfg.get("lag", {})
    if lag_cfg.get("enabled", True):
        lags = lag_cfg.get("lags", [1, 2, 3, 4, 8, 12, 26, 52])
        base = add_lag_features(base, target_col=target_col, lags=lags)
        feature_columns.extend([f"{target_col}_lag_{lag}" for lag in lags])
        if lag_cfg.get("rolling_windows"):
            base = add_rolling_features(base, target_col=target_col, windows=lag_cfg["rolling_windows"])
            for window in lag_cfg["rolling_windows"]:
                feature_columns.extend([f"{target_col}_roll_mean_{window}", f"{target_col}_roll_std_{window}"])
        if lag_cfg.get("include_growth", True):
            base = add_growth_features(base, target_col=target_col)
            feature_columns.extend([f"{target_col}_growth_1w", f"{target_col}_pct_growth_1w"])

    if features_cfg.get("calendar", {}).get("enabled", True):
        base = add_calendar_features(base)
        feature_columns.extend(["week_of_year", "month", "year_num", "week_sin", "week_cos", "season_progress"])

    if features_cfg.get("aggregate", {}).get("enabled", False):
        base = add_aggregate_features(base, target_col=target_col)
        feature_columns.extend(["national_target", "share_of_national_target"])

    weather_cfg = features_cfg.get("weather", {})
    if weather_cfg.get("enabled", False):
        weather_columns = [column for column in weather_cfg.get("columns", []) if column in base.columns]
        feature_columns.extend(weather_columns)
        lag_list = weather_cfg.get("lags", [])
        if weather_columns and lag_list:
            base = add_shifted_covariate_features(base, columns=weather_columns, lags=lag_list)
            for column in weather_columns:
                feature_columns.extend([f"{column}_lag_{lag}" for lag in lag_list])

    if features_cfg.get("peak_labels", {}).get("enabled", False):
        base = add_peak_labels(base, target_col=target_col)

    base = add_future_targets(base, target_col=target_col, horizons=horizons)
    deduped_feature_columns = [column for index, column in enumerate(feature_columns) if column not in feature_columns[:index]]
    return base, deduped_feature_columns
