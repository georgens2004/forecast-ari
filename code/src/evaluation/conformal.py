from __future__ import annotations

import numpy as np
import pandas as pd


def add_symmetric_conformal_intervals(
    predictions: pd.DataFrame,
    calibration_frame: pd.DataFrame,
    *,
    alpha: float = 0.2,
) -> pd.DataFrame:
    out = predictions.copy()
    residual = (calibration_frame["prediction"] - calibration_frame["actual"]).abs().dropna()
    if residual.empty:
        out["lower"] = out["prediction"]
        out["upper"] = out["prediction"]
        return out
    qhat = float(np.quantile(residual, 1 - alpha))
    out["lower"] = out["prediction"] - qhat
    out["upper"] = out["prediction"] + qhat
    out["interval_width"] = out["upper"] - out["lower"]
    return out
