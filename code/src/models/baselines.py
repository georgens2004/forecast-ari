from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import BaseResearchModel


class LastValueModel(BaseResearchModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LastValueModel":
        self.feature_name = self.config.get("feature_name")
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return X[self.feature_name].astype(float)


class MovingAverageModel(BaseResearchModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MovingAverageModel":
        self.feature_names = list(self.config.get("feature_names", []))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return X[self.feature_names].astype(float).mean(axis=1)


class SeasonalNaiveModel(BaseResearchModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SeasonalNaiveModel":
        self.feature_name = self.config.get("feature_name")
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return X[self.feature_name].astype(float)


class DriftModel(BaseResearchModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DriftModel":
        self.current_feature = self.config.get("current_feature")
        self.past_feature = self.config.get("past_feature")
        self.horizon = int(self.config.get("horizon", 1))
        self.past_lag = int(self.config.get("past_lag", 2))
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        current = X[self.current_feature].astype(float)
        past = X[self.past_feature].astype(float)
        slope = (current - past) / max(self.past_lag - 1, 1)
        return current + slope * self.horizon


class HistoricalAverageModel(BaseResearchModel):
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HistoricalAverageModel":
        key_cols = self.config.get("groupby", ["geo_id", "age_group", "week_of_year"])
        training = X[key_cols].copy()
        training["target"] = y.values
        self.key_cols = key_cols
        self.lookup = training.groupby(key_cols)["target"].mean().to_dict()
        self.global_mean = float(y.mean())
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        def _lookup(row: pd.Series) -> float:
            return float(self.lookup.get(tuple(row[col] for col in self.key_cols), self.global_mean))

        return X.apply(_lookup, axis=1)
