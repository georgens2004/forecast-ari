from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


class LocalSarimaxRunner:
    model_kind = "statistical_local"
    task_kind = "regression"

    def __init__(self, config: dict):
        self.config = config

    def fit_predict(
        self,
        base_df: pd.DataFrame,
        eval_rows: pd.DataFrame,
        *,
        target_col: str,
        horizon: int,
    ) -> pd.DataFrame:
        return self.fit_predict_many_horizons(
            base_df,
            eval_rows,
            target_col=target_col,
            horizons=[horizon],
        )

    def fit_predict_many_horizons(
        self,
        base_df: pd.DataFrame,
        eval_rows: pd.DataFrame,
        *,
        target_col: str,
        horizons: list[int],
    ) -> pd.DataFrame:
        predictions: list[dict] = []
        order = tuple(self.config.get("order", [1, 0, 1]))
        seasonal_order = tuple(self.config.get("seasonal_order", [1, 0, 0, 52]))
        max_horizon = max(horizons)
        min_history = max(order[0] + order[2] + 5, 12, seasonal_order[3] + 5 if seasonal_order[3] else 0)

        for series_id, series_eval in eval_rows.groupby("series_id", sort=False):
            series_eval = series_eval.sort_values("week_start_date")
            series_history = base_df[base_df["series_id"] == series_id].sort_values("week_start_date")
            if series_history.empty:
                continue

            full_series = series_history.set_index("week_start_date")[target_col].astype(float).asfreq("W-MON")
            first_issue_date = pd.Timestamp(series_eval["week_start_date"].min())
            initial_history = full_series.loc[full_series.index <= first_issue_date]
            if len(initial_history) < min_history:
                continue

            fitted = None
            current_end = initial_history.index.max()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = SARIMAX(
                        initial_history,
                        order=order,
                        seasonal_order=seasonal_order,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(
                        disp=False,
                        maxiter=int(self.config.get("maxiter", 50)),
                    )
            except Exception:
                fitted = None

            for _, row in series_eval.iterrows():
                issue_date = pd.Timestamp(row["week_start_date"])
                history_to_issue = full_series.loc[full_series.index <= issue_date]
                if len(history_to_issue) < min_history:
                    continue

                if fitted is not None and issue_date > current_end:
                    try:
                        new_obs = full_series.loc[(full_series.index > current_end) & (full_series.index <= issue_date)]
                        if not new_obs.empty:
                            fitted = fitted.append(new_obs, refit=False)
                            current_end = issue_date
                    except Exception:
                        fitted = None

                if fitted is None:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            fitted = SARIMAX(
                                history_to_issue,
                                order=order,
                                seasonal_order=seasonal_order,
                                enforce_stationarity=False,
                                enforce_invertibility=False,
                            ).fit(
                                disp=False,
                                maxiter=int(self.config.get("maxiter", 50)),
                            )
                        current_end = issue_date
                    except Exception:
                        fitted = None

                if fitted is not None:
                    try:
                        horizon_forecast = fitted.forecast(steps=max_horizon)
                    except Exception:
                        horizon_forecast = None
                else:
                    horizon_forecast = None

                for horizon in horizons:
                    target_name = f"target_t_plus_{horizon}"
                    target_date_name = f"target_date_h{horizon}"
                    if target_name not in row or pd.isna(row[target_name]):
                        continue

                    if horizon_forecast is not None:
                        try:
                            pred = float(horizon_forecast.iloc[horizon - 1])
                        except Exception:
                            pred = float(history_to_issue.iloc[-1])
                    else:
                        pred = float(history_to_issue.iloc[-1])

                    predictions.append(
                        {
                            "series_id": row["series_id"],
                            "geo_id": row["geo_id"],
                            "geo_unit_name": row["geo_unit_name"],
                            "age_group": row["age_group"],
                            "syndrome": row["syndrome"],
                            "issue_date": row["week_start_date"],
                            "target_date": row[target_date_name],
                            "horizon": horizon,
                            "actual": row[target_name],
                            "prediction": pred,
                            "model_name": self.config.get("name", "sarimax"),
                        }
                    )

        return pd.DataFrame(predictions)


class LocalArimaRunner(LocalSarimaxRunner):
    def fit_predict(
        self,
        base_df: pd.DataFrame,
        eval_rows: pd.DataFrame,
        *,
        target_col: str,
        horizon: int,
    ) -> pd.DataFrame:
        arima_config = dict(self.config)
        arima_config.setdefault("order", [2, 0, 1])
        arima_config["seasonal_order"] = [0, 0, 0, 0]
        self.config = arima_config
        return super().fit_predict(base_df, eval_rows, target_col=target_col, horizon=horizon)
