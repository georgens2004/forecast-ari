from __future__ import annotations

import pandas as pd


def build_time_masks(df: pd.DataFrame, split_config: dict) -> tuple[pd.Series, pd.Series]:
    issue_dates = pd.to_datetime(df["week_start_date"])
    train_end = pd.Timestamp(split_config["train_end"])
    eval_start = pd.Timestamp(split_config["eval_start"])
    eval_end = pd.Timestamp(split_config["eval_end"])
    train_mask = issue_dates <= train_end
    eval_mask = (issue_dates >= eval_start) & (issue_dates <= eval_end)
    return train_mask, eval_mask
