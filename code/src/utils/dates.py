from __future__ import annotations

import datetime as dt

import pandas as pd


def iso_week_start(year: int, week: int) -> pd.Timestamp:
    return pd.Timestamp(dt.date.fromisocalendar(int(year), int(week), 1))


def make_season_id(week_start_date: pd.Timestamp) -> str:
    if week_start_date.isocalendar().week >= 40:
        start_year = week_start_date.year
        end_year = week_start_date.year + 1
    else:
        start_year = week_start_date.year - 1
        end_year = week_start_date.year
    return f"{start_year}-{end_year}"
