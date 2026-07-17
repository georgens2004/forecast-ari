from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd

from src.data.load import load_canonical_dataset
from src.evaluation.conformal import add_symmetric_conformal_intervals
from src.evaluation.metrics import summarize_metrics
from src.evaluation.splits import build_time_masks
from src.features.builder import build_feature_table
from src.models.registry import get_model_class
from src.utils.artifacts import (
    init_experiment_dir,
    write_metrics,
    write_prediction_plots,
    write_predictions,
)
from src.utils.io import write_json


STATIC_ID_COLUMNS = [
    "series_id",
    "geo_id",
    "geo_unit_name",
    "age_group",
    "syndrome",
    "week_start_date",
    "year",
    "week",
]


def _prepare_metadata_columns(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    output = frame.copy()
    output["issue_date"] = output["week_start_date"]
    output["target_date"] = output[f"target_date_h{horizon}"]
    output["horizon"] = horizon
    return output


def _run_tabular_regression(config: dict, feature_table: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    predictions: list[pd.DataFrame] = []
    model_cfg = deepcopy(config["model"])
    target_col = config["dataset"]["target_column"]
    train_mask, eval_mask = build_time_masks(feature_table, config["split"])
    model_cls = get_model_class(model_cfg["name"])

    base_feature_columns = feature_columns + config.get("extra_feature_columns", [])
    meta_columns = ["geo_id", "age_group", "week_of_year"] if model_cfg["name"] == "historical_average" else []

    for horizon in config["task"]["horizons"]:
        target_name = f"target_t_plus_{horizon}"
        working = feature_table.copy()
        working = _prepare_metadata_columns(working, horizon)
        working = working[working[target_name].notna()].copy()
        train_rows = working[train_mask.loc[working.index]]
        eval_rows = working[eval_mask.loc[working.index]]
        if train_rows.empty or eval_rows.empty:
            continue

        X_train = train_rows[base_feature_columns + meta_columns]
        y_train = train_rows[target_name]
        X_eval = eval_rows[base_feature_columns + meta_columns]

        if model_cfg["name"] == "last_value":
            model_cfg["feature_name"] = f"{target_col}_lag_1"
        elif model_cfg["name"] == "moving_average":
            model_cfg["feature_names"] = [f"{target_col}_lag_{lag}" for lag in config["features"]["lag"]["lags"][:4]]
        elif model_cfg["name"] == "seasonal_naive":
            model_cfg["feature_name"] = f"{target_col}_lag_52"
        elif model_cfg["name"] == "drift":
            model_cfg["current_feature"] = f"{target_col}_lag_1"
            model_cfg["past_feature"] = f"{target_col}_lag_4"
            model_cfg["past_lag"] = 4
            model_cfg["horizon"] = horizon

        model = model_cls(model_cfg).fit(X_train, y_train)
        pred = model.predict(X_eval)
        frame = eval_rows[
            ["series_id", "geo_id", "geo_unit_name", "age_group", "syndrome", "issue_date", "target_date", target_name]
        ].copy()
        frame = frame.rename(columns={target_name: "actual"})
        frame["prediction"] = pred.values
        frame["model_name"] = model_cfg["name"]
        frame["horizon"] = horizon
        if model_cfg["name"] != "last_value":
            frame["baseline_abs_error"] = (
                eval_rows[f"{target_col}_lag_1"].astype(float) - eval_rows[target_name].astype(float)
            ).abs()
        predictions.append(frame)

    return pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def _run_peak_task(config: dict, feature_table: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    predictions: list[pd.DataFrame] = []
    model_cfg = deepcopy(config["model"])
    model_cls = get_model_class(model_cfg["name"])
    label_column = config["task"]["label_column"]
    train_mask, eval_mask = build_time_masks(feature_table, config["split"])

    usable = feature_table[feature_table[label_column].notna()].copy()
    train_rows = usable[train_mask.loc[usable.index]]
    eval_rows = usable[eval_mask.loc[usable.index]]
    if train_rows.empty or eval_rows.empty:
        return pd.DataFrame()

    X_train = train_rows[feature_columns]
    y_train = train_rows[label_column]
    X_eval = eval_rows[feature_columns]

    model = model_cls(model_cfg).fit(X_train, y_train)
    pred = model.predict(X_eval)
    frame = eval_rows[
        ["series_id", "geo_id", "geo_unit_name", "age_group", "syndrome", "week_start_date", "season_peak_date", label_column]
    ].copy()
    frame = frame.rename(columns={"week_start_date": "issue_date", label_column: "actual"})
    frame["target_date"] = frame["season_peak_date"]
    frame["prediction"] = pred.values
    if getattr(model, "task_kind", "regression") == "classification" and hasattr(model, "predict_proba"):
        frame["probability"] = model.predict_proba(X_eval).values
        frame["prediction"] = (frame["probability"] >= 0.5).astype(int)
    frame["model_name"] = model_cfg["name"]
    frame["horizon"] = config["task"].get("horizons", [None])[0]
    return frame.drop(columns=["season_peak_date"])


def _run_statistical_local(config: dict, feature_table: pd.DataFrame) -> pd.DataFrame:
    model_cfg = deepcopy(config["model"])
    model_cls = get_model_class(model_cfg["name"])
    target_col = config["dataset"]["target_column"]
    _, eval_mask = build_time_masks(feature_table, config["split"])
    eval_rows = feature_table[eval_mask].copy()
    runner = model_cls(model_cfg)
    if hasattr(runner, "fit_predict_many_horizons"):
        return runner.fit_predict_many_horizons(
            feature_table,
            eval_rows,
            target_col=target_col,
            horizons=config["task"]["horizons"],
        )
    pieces = []
    for horizon in config["task"]["horizons"]:
        usable = eval_rows[eval_rows[f"target_t_plus_{horizon}"].notna()].copy()
        if usable.empty:
            continue
        piece = runner.fit_predict(feature_table, usable, target_col=target_col, horizon=horizon)
        pieces.append(piece)
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def run_experiment(config: dict) -> dict:
    dataset_path = Path(config["dataset"]["path"])
    data = load_canonical_dataset(dataset_path)
    feature_table, feature_columns = build_feature_table(data, config)

    model_name = config["model"]["name"]
    model_cls = get_model_class(model_name)
    model_kind = getattr(model_cls, "model_kind", "tabular")
    task_mode = config["task"].get("mode", "forecast")

    if task_mode == "peak":
        predictions = _run_peak_task(config, feature_table, feature_columns)
        metric_task_kind = getattr(model_cls, "task_kind", "classification")
    elif model_kind == "statistical_local":
        predictions = _run_statistical_local(config, feature_table)
        metric_task_kind = "regression"
    else:
        predictions = _run_tabular_regression(config, feature_table, feature_columns)
        metric_task_kind = getattr(model_cls, "task_kind", "regression")

    experiment_dir = init_experiment_dir(config["experiment_id"])
    write_json(experiment_dir / "config.json", config)

    if predictions.empty:
        metrics = {"overall": {"rows": 0}, "by_horizon": {}}
        write_metrics(experiment_dir / "metrics.json", metrics)
        return {"experiment_dir": str(experiment_dir), "metrics": metrics, "rows": 0}

    if config.get("probabilistic", {}).get("enabled", False):
        calibration_mask = (predictions["issue_date"] >= pd.Timestamp(config["split"]["eval_start"])) & (
            predictions["issue_date"] <= pd.Timestamp(config["split"]["eval_end"])
        )
        predictions = add_symmetric_conformal_intervals(
            predictions,
            predictions[calibration_mask],
            alpha=float(config["probabilistic"].get("alpha", 0.2)),
        )

    metrics = summarize_metrics(predictions, task_kind=metric_task_kind)
    write_predictions(experiment_dir / "predictions.csv", predictions)
    write_metrics(experiment_dir / "metrics.json", metrics)
    plot_files = write_prediction_plots(experiment_dir, predictions, task_kind=metric_task_kind)
    metrics["plot_files"] = plot_files
    write_metrics(experiment_dir / "metrics.json", metrics)
    return {"experiment_dir": str(experiment_dir), "metrics": metrics, "rows": len(predictions)}
