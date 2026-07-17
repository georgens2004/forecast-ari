from __future__ import annotations


MODEL_PATHS = {
    "arima": ("src.models.statistical", "LocalArimaRunner"),
    "last_value": ("src.models.baselines", "LastValueModel"),
    "moving_average": ("src.models.baselines", "MovingAverageModel"),
    "seasonal_naive": ("src.models.baselines", "SeasonalNaiveModel"),
    "historical_average": ("src.models.baselines", "HistoricalAverageModel"),
    "drift": ("src.models.baselines", "DriftModel"),
    "ridge": ("src.models.regression", "RidgeForecastModel"),
    "gam": ("src.models.regression", "GAMForecastModel"),
    "hist_gbrt": ("src.models.regression", "HistGBRTForecastModel"),
    "random_forest": ("src.models.regression", "RandomForestForecastModel"),
    "xgboost": ("src.models.regression", "XGBoostForecastModel"),
    "lightgbm": ("src.models.regression", "LightGBMForecastModel"),
    "catboost": ("src.models.regression", "CatBoostForecastModel"),
    "peak_logistic": ("src.models.regression", "LogisticPeakModel"),
    "peak_hist_gb": ("src.models.regression", "HistGBPeakClassifier"),
    "sarimax": ("src.models.statistical", "LocalSarimaxRunner"),
    "lstm": ("src.models.neural", "LSTMForecastModel"),
    "transformer": ("src.models.neural", "TransformerForecastModel"),
    "dlinear": ("src.models.neural", "DLinearForecastModel"),
    "tide": ("src.models.neural", "TiDEForecastModel"),
}


def get_model_class(name: str):
    if name not in MODEL_PATHS:
        raise KeyError(f"Unknown model '{name}'.")
    module_name, class_name = MODEL_PATHS[name]
    module = __import__(module_name, fromlist=[class_name])
    return getattr(module, class_name)
