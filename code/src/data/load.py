from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.schema import AGE_GROUP_MAP
from src.utils.dates import iso_week_start, make_season_id


def _normalize_wide_weekly_dataset(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    age_suffix_to_label = AGE_GROUP_MAP
    syndrome_prefixes = ["ari", "ili"]

    out = df.copy()
    out.columns = [column.strip() for column in out.columns]
    out = out.rename(columns={column: column.lower() for column in out.columns})

    if "year" not in out.columns or "week" not in out.columns:
        raise KeyError("Wide weekly datasets must include 'year' and 'week' columns.")

    if "epi_week_start_date" in out.columns:
        out["week_start_date"] = pd.to_datetime(out["epi_week_start_date"], errors="coerce")
    elif "week_start_date" in out.columns:
        out["week_start_date"] = pd.to_datetime(out["week_start_date"], utc=True, errors="coerce").dt.tz_localize(None)
    else:
        out["week_start_date"] = out.apply(lambda row: iso_week_start(int(row["year"]), int(row["week"])), axis=1)

    if "federal_district" in out.columns:
        out["geo_unit_name"] = out["federal_district"].astype(str)
        out["geo_id"] = out["federal_district"].astype(str).str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    elif "region" in out.columns:
        out["geo_unit_name"] = out["region"].astype(str)
        out["geo_id"] = out["region"].astype(str).str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    else:
        out["geo_unit_name"] = "Global"
        out["geo_id"] = "global"

    rows: list[pd.DataFrame] = []
    shared_columns = [column for column in out.columns if column not in {"week_end_date"}]

    for syndrome in syndrome_prefixes:
        for suffix, age_label in age_suffix_to_label.items():
            cases_col = f"{syndrome.lower()}_{suffix.lower()}"
            pop_col = f"pop_{suffix.lower()}"
            if cases_col not in out.columns or pop_col not in out.columns:
                continue
            piece = out[shared_columns].copy()
            piece["age_group"] = age_label
            piece["syndrome"] = syndrome.upper()
            piece["cases"] = pd.to_numeric(out[cases_col], errors="coerce")
            piece["population"] = pd.to_numeric(out[pop_col], errors="coerce")
            piece["incidence_per_100k"] = piece["cases"] / piece["population"].where(piece["population"] > 0) * 100_000.0
            rows.append(piece)

    if not rows:
        raise ValueError(f"Could not infer wide epi columns from dataset: {path}")

    normalized = pd.concat(rows, ignore_index=True)
    normalized["season_id"] = normalized["week_start_date"].map(make_season_id)
    normalized["source_file"] = path.name
    normalized["data_version"] = "derived_wide_v1"
    normalized = normalized.sort_values(["geo_id", "age_group", "syndrome", "week_start_date"]).reset_index(drop=True)
    return normalized


def load_canonical_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "week_start_date" in df.columns:
        df["week_start_date"] = pd.to_datetime(df["week_start_date"], errors="coerce")
    canonical_columns = {"geo_id", "age_group", "syndrome", "week_start_date"}
    if canonical_columns.issubset(df.columns):
        df = df.sort_values(["geo_id", "age_group", "syndrome", "week_start_date"]).reset_index(drop=True)
        return df
    return _normalize_wide_weekly_dataset(df, path)
