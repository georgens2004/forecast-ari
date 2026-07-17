from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.region_weather_merge import build_and_save_federal_district_weather_epi_dataset
from src.utils.io import write_json
from src.utils.paths import FINAL_DIR, PROCESSED_DIR, RAW_DIR, ensure_dir


EPI_SUM_COLUMNS = [
    "ari_0_2",
    "ari_3_6",
    "ari_7_14",
    "ari_15",
    "ari_total",
    "ili_0_2",
    "ili_3_6",
    "ili_7_14",
    "ili_15",
    "ili_total",
    "pop_0_2",
    "pop_3_6",
    "pop_7_14",
    "pop_15",
    "pop_total",
]


def _add_incidence_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pairs = {
        "ari_0_2": "pop_0_2",
        "ari_3_6": "pop_3_6",
        "ari_7_14": "pop_7_14",
        "ari_15": "pop_15",
        "ari_total": "pop_total",
        "ili_0_2": "pop_0_2",
        "ili_3_6": "pop_3_6",
        "ili_7_14": "pop_7_14",
        "ili_15": "pop_15",
        "ili_total": "pop_total",
    }
    for cases_col, pop_col in pairs.items():
        out[f"{cases_col}_per_100k"] = out[cases_col] / out[pop_col].where(out[pop_col] > 0) * 100_000.0
    return out


def build_global_epi_dataset_from_federal(final_federal_epi_path: Path, output_path: Path) -> pd.DataFrame:
    fd_epi = pd.read_csv(final_federal_epi_path)
    global_epi = (
        fd_epi.groupby(["year", "week"], as_index=False)
        .agg(
            federal_district=("federal_district", lambda _: "Global"),
            epi_week_start_date=("epi_week_start_date", "min"),
            source_city_count=("source_city_count", "sum"),
            **{column: (column, "sum") for column in EPI_SUM_COLUMNS},
        )
        .sort_values(["year", "week"])
        .reset_index(drop=True)
    )
    global_epi = _add_incidence_columns(global_epi)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    global_epi.to_csv(output_path, index=False)
    return global_epi


def build_research_datasets(
    *,
    epi_source_path: Path | None = None,
    weather_weekly_path: Path | None = None,
) -> dict:
    ensure_dir(PROCESSED_DIR)
    ensure_dir(FINAL_DIR)

    epi_source_path = epi_source_path or (RAW_DIR / "epi_weekly_2015_2019.csv")
    if not epi_source_path.exists():
        epi_source_path = RAW_DIR / "epi_weekly_2025_2019.xlsx"

    weather_weekly_path = weather_weekly_path or (PROCESSED_DIR / "regions_weekly_weather_2015_2019.csv")

    processed_federal_epi = PROCESSED_DIR / "federal_districts_weekly_epi_2015_2019.csv"
    processed_federal_weather = PROCESSED_DIR / "federal_districts_weekly_weather_2015_2019.csv"

    final_federal_epi = FINAL_DIR / "federal_districts_weekly_epi_2015_2019.csv"
    final_merged = FINAL_DIR / "federal_districts_weekly_weather_epi_2015_2019.csv"
    final_global = FINAL_DIR / "global_weekly_epi_2015_2019.csv"

    summary = build_and_save_federal_district_weather_epi_dataset(
        epi_path=epi_source_path,
        weather_path=weather_weekly_path,
        output_epi_path=processed_federal_epi,
        output_weather_path=processed_federal_weather,
        output_merged_path=final_merged,
        summary_path=FINAL_DIR / "federal_districts_weekly_weather_epi_2015_2019.summary.json",
    )

    processed_epi_df = pd.read_csv(processed_federal_epi)
    processed_epi_df.to_csv(final_federal_epi, index=False)

    global_df = build_global_epi_dataset_from_federal(final_federal_epi, final_global)

    combined_summary = {
        "epi_source_path": str(epi_source_path),
        "weather_weekly_path": str(weather_weekly_path),
        "processed_outputs": {
            "federal_districts_weekly_epi_2015_2019": str(processed_federal_epi),
            "federal_districts_weekly_weather_2015_2019": str(processed_federal_weather),
        },
        "final_outputs": {
            "global_weekly_epi_2015_2019": str(final_global),
            "federal_districts_weekly_epi_2015_2019": str(final_federal_epi),
            "federal_districts_weekly_weather_epi_2015_2019": str(final_merged),
        },
        "global_rows": int(len(global_df)),
        "federal_epi_rows": int(len(processed_epi_df)),
        "federal_weather_epi_rows": int(pd.read_csv(final_merged).shape[0]),
        "merge_summary": summary,
    }
    write_json(FINAL_DIR / "research_datasets_2015_2019.summary.json", combined_summary)
    return combined_summary


if __name__ == "__main__":
    print(build_research_datasets())
