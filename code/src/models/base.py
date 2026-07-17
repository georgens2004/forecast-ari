from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseResearchModel(ABC):
    model_kind = "tabular"
    task_kind = "regression"

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseResearchModel":
        raise NotImplementedError

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.Series:
        raise NotImplementedError
