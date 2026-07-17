from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.data.schema import AGE_GROUP_MAP, SUPPORTED_SYNDROMES
from src.utils.dates import iso_week_start, make_season_id
from src.utils.io import write_json


def _slugify(value: str) -> str:
    slug = re.sub(r"[^0-9a-zA-Zа-яА-Я]+", "_", value.strip().lower())
    return slug.strip("_")


def _normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.rename(columns={column: column.strip().upper() for column in frame.columns})
    return renamed


def build_canonical_epi_dataset(
    input_path: Path,
    output_path: Path,
    summary_path: Path | None = None,
    *,
    data_version: str = "v1",
) -> pd.DataFrame:
    raw = pd.read_excel(input_path)
    raw = _normalize_columns(raw)

    id_columns = ["REGION_NAME", "DISTRICT_NAME", "LPU_NAME", "YEAR", "WEEK"]
    frames: list[pd.DataFrame] = []

    for syndrome in SUPPORTED_SYNDROMES:
        case_columns = [f"{syndrome}_{suffix}" for suffix in AGE_GROUP_MAP]
        population_columns = [f"POP_{suffix}" for suffix in AGE_GROUP_MAP]
        subset = raw[id_columns + case_columns + population_columns].copy()

        cases_long = subset.melt(
            id_vars=id_columns + population_columns,
            value_vars=case_columns,
            var_name="case_key",
            value_name="cases",
        )
        cases_long["age_suffix"] = cases_long["case_key"].str.replace(f"{syndrome}_", "", regex=False)
        population_lookup = {f"POP_{suffix}": suffix for suffix in AGE_GROUP_MAP}
        population_long = subset.melt(
            id_vars=id_columns,
            value_vars=population_columns,
            var_name="pop_key",
            value_name="population",
        )
        population_long["age_suffix"] = population_long["pop_key"].map(population_lookup)

        merged = cases_long.merge(
            population_long[id_columns + ["age_suffix", "population"]],
            on=id_columns + ["age_suffix"],
            how="left",
        )
        merged["age_group"] = merged["age_suffix"].map(AGE_GROUP_MAP)
        merged["syndrome"] = syndrome
        frames.append(merged)

    canonical = pd.concat(frames, ignore_index=True)
    canonical["federal_district_name"] = canonical["REGION_NAME"].astype(str).str.strip()
    canonical["geo_unit_name"] = canonical["DISTRICT_NAME"].astype(str).str.strip()
    canonical["facility_name"] = canonical["LPU_NAME"].astype(str).str.strip()
    canonical["geo_id"] = (
        canonical["federal_district_name"].map(_slugify) + "__" + canonical["geo_unit_name"].map(_slugify)
    )
    canonical["year"] = canonical["YEAR"].astype(int)
    canonical["week"] = canonical["WEEK"].astype(int)
    canonical["week_start_date"] = canonical.apply(
        lambda row: iso_week_start(int(row["year"]), int(row["week"])),
        axis=1,
    )
    canonical["season_id"] = canonical["week_start_date"].map(make_season_id)
    canonical["cases"] = pd.to_numeric(canonical["cases"], errors="coerce").fillna(0.0)
    canonical["population"] = pd.to_numeric(canonical["population"], errors="coerce").fillna(0.0)
    canonical["incidence_per_100k"] = canonical["cases"] / canonical["population"].where(
        canonical["population"] > 0, pd.NA
    ) * 100_000.0
    canonical["source_file"] = Path(input_path).name
    canonical["data_version"] = data_version

    canonical = canonical[
        [
            "geo_id",
            "geo_unit_name",
            "federal_district_name",
            "facility_name",
            "year",
            "week",
            "week_start_date",
            "season_id",
            "age_group",
            "syndrome",
            "cases",
            "population",
            "incidence_per_100k",
            "source_file",
            "data_version",
        ]
    ].sort_values(["geo_id", "age_group", "syndrome", "week_start_date"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canonical.to_csv(output_path, index=False)

    if summary_path is not None:
        summary = {
            "rows": int(len(canonical)),
            "geo_units": int(canonical["geo_id"].nunique()),
            "syndromes": sorted(canonical["syndrome"].dropna().unique().tolist()),
            "age_groups": sorted(canonical["age_group"].dropna().unique().tolist()),
            "min_date": str(canonical["week_start_date"].min().date()),
            "max_date": str(canonical["week_start_date"].max().date()),
        }
        write_json(summary_path, summary)

    return canonical.reset_index(drop=True)
