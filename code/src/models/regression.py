from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from xgboost import XGBRegressor

from src.models.base import BaseResearchModel


class SklearnTabularModel(BaseResearchModel):
    estimator_name = "ridge"
    task_kind = "regression"

    def __init__(self, config: dict):
        super().__init__(config)
        self.pipeline: Pipeline | None = None

    def _make_estimator(self):
        if self.estimator_name == "ridge":
            return Ridge(alpha=float(self.config.get("alpha", 1.0)))
        if self.estimator_name == "gam":
            return Ridge(alpha=float(self.config.get("alpha", 1.0)))
        if self.estimator_name == "hist_gbrt":
            return HistGradientBoostingRegressor(
                learning_rate=float(self.config.get("learning_rate", 0.05)),
                max_depth=self.config.get("max_depth"),
                max_iter=int(self.config.get("max_iter", 300)),
            )
        if self.estimator_name == "random_forest":
            return RandomForestRegressor(
                n_estimators=int(self.config.get("n_estimators", 400)),
                max_depth=self.config.get("max_depth"),
                min_samples_leaf=int(self.config.get("min_samples_leaf", 1)),
                random_state=int(self.config.get("random_state", 42)),
                n_jobs=int(self.config.get("n_jobs", -1)),
            )
        if self.estimator_name == "xgboost":
            return XGBRegressor(
                n_estimators=int(self.config.get("n_estimators", 400)),
                max_depth=int(self.config.get("max_depth", 6)),
                learning_rate=float(self.config.get("learning_rate", 0.05)),
                subsample=float(self.config.get("subsample", 0.9)),
                colsample_bytree=float(self.config.get("colsample_bytree", 0.9)),
                reg_lambda=float(self.config.get("reg_lambda", 1.0)),
                random_state=int(self.config.get("random_state", 42)),
                n_jobs=int(self.config.get("n_jobs", -1)),
                tree_method=self.config.get("tree_method", "hist"),
                device=self.config.get("device", "cpu"),
                verbosity=int(self.config.get("verbosity", 0)),
            )
        if self.estimator_name == "lightgbm":
            return LGBMRegressor(
                n_estimators=int(self.config.get("n_estimators", 400)),
                max_depth=int(self.config.get("max_depth", -1)),
                learning_rate=float(self.config.get("learning_rate", 0.05)),
                subsample=float(self.config.get("subsample", 0.9)),
                colsample_bytree=float(self.config.get("colsample_bytree", 0.9)),
                min_child_samples=int(self.config.get("min_child_samples", 20)),
                random_state=int(self.config.get("random_state", 42)),
                n_jobs=int(self.config.get("n_jobs", -1)),
                device_type=self.config.get("device_type", "cpu"),
                verbosity=int(self.config.get("verbosity", -1)),
            )
        if self.estimator_name == "catboost":
            return CatBoostRegressor(
                iterations=int(self.config.get("iterations", self.config.get("n_estimators", 400))),
                depth=int(self.config.get("depth", self.config.get("max_depth", 6))),
                learning_rate=float(self.config.get("learning_rate", 0.05)),
                l2_leaf_reg=float(self.config.get("l2_leaf_reg", 3.0)),
                loss_function=self.config.get("loss_function", "RMSE"),
                random_seed=int(self.config.get("random_seed", self.config.get("random_state", 42))),
                verbose=self.config.get("verbose", False),
                thread_count=int(self.config.get("thread_count", self.config.get("n_jobs", -1))),
                task_type=self.config.get("task_type", "CPU"),
            )
        if self.estimator_name == "logistic":
            return LogisticRegression(max_iter=int(self.config.get("max_iter", 500)))
        if self.estimator_name == "hist_gb_classifier":
            return HistGradientBoostingClassifier(
                learning_rate=float(self.config.get("learning_rate", 0.05)),
                max_depth=self.config.get("max_depth"),
                max_iter=int(self.config.get("max_iter", 300)),
            )
        raise ValueError(f"Unknown estimator '{self.estimator_name}'.")

    def _make_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        categorical = [column for column in X.columns if X[column].dtype == "object"]
        numeric = [column for column in X.columns if column not in categorical]

        if self.estimator_name == "gam":
            return ColumnTransformer(
                transformers=[
                    (
                        "numeric",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="median")),
                                (
                                    "spline",
                                    SplineTransformer(
                                        n_knots=int(self.config.get("n_knots", 6)),
                                        degree=int(self.config.get("degree", 3)),
                                        include_bias=bool(self.config.get("include_bias", False)),
                                    ),
                                ),
                                ("scaler", StandardScaler()),
                            ]
                        ),
                        numeric,
                    ),
                    (
                        "categorical",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                            ]
                        ),
                        categorical,
                    ),
                ],
                sparse_threshold=0.0,
            )

        return ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric,
                ),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    categorical,
                ),
            ]
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SklearnTabularModel":
        preprocessor = self._make_preprocessor(X)
        self.pipeline = Pipeline([("preprocessor", preprocessor), ("estimator", self._make_estimator())])
        self.pipeline.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError("Model must be fitted before prediction.")
        values = self.pipeline.predict(X)
        return pd.Series(np.asarray(values).reshape(-1), index=X.index)

    def predict_proba(self, X: pd.DataFrame) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError("Model must be fitted before prediction.")
        estimator = self.pipeline.named_steps["estimator"]
        if hasattr(estimator, "predict_proba"):
            values = self.pipeline.predict_proba(X)[:, 1]
        else:
            raw = self.pipeline.predict(X)
            values = 1.0 / (1.0 + np.exp(-raw))
        return pd.Series(np.asarray(values).reshape(-1), index=X.index)


class RidgeForecastModel(SklearnTabularModel):
    estimator_name = "ridge"


class HistGBRTForecastModel(SklearnTabularModel):
    estimator_name = "hist_gbrt"


class GAMForecastModel(SklearnTabularModel):
    estimator_name = "gam"


class RandomForestForecastModel(SklearnTabularModel):
    estimator_name = "random_forest"


class XGBoostForecastModel(SklearnTabularModel):
    estimator_name = "xgboost"


class LightGBMForecastModel(SklearnTabularModel):
    estimator_name = "lightgbm"


class CatBoostForecastModel(SklearnTabularModel):
    estimator_name = "catboost"


class LogisticPeakModel(SklearnTabularModel):
    estimator_name = "logistic"
    task_kind = "classification"


class HistGBPeakClassifier(SklearnTabularModel):
    estimator_name = "hist_gb_classifier"
    task_kind = "classification"
