import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.utils.io import write_json
from src.utils.paths import FINAL_DIR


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


def build_global_datasets() -> dict:
    fd_epi_path = FINAL_DIR / "federal_districts_weekly_epi_2015_2019_en.csv"
    fd_weather_epi_path = FINAL_DIR / "federal_districts_weekly_weather_epi_2015_2019.csv"

    fd_epi = pd.read_csv(fd_epi_path)
    fd_weather_epi = pd.read_csv(fd_weather_epi_path)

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
    global_epi.to_csv(FINAL_DIR / "global_weekly_epi_2015_2019.csv", index=False)

    global_weather_epi = (
        fd_weather_epi.groupby(["year", "week"], as_index=False)
        .agg(
            federal_district=("federal_district", lambda _: "Global"),
            epi_week_start_date=("epi_week_start_date", "min"),
            week_start_date=("week_start_date", "min"),
            week_end_date=("week_end_date", "max"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            avg_week_temperature=("avg_week_temperature", "mean"),
            min_week_temperature=("min_week_temperature", "min"),
            max_week_temperature=("max_week_temperature", "max"),
            average_humidity=("average_humidity", "mean"),
            air_pressure=("air_pressure", "mean"),
            source_city_count=("source_city_count", "sum"),
            source_region_count=("source_region_count", "sum"),
            **{column: (column, "sum") for column in EPI_SUM_COLUMNS},
        )
        .sort_values(["year", "week"])
        .reset_index(drop=True)
    )
    global_weather_epi = _add_incidence_columns(global_weather_epi)
    global_weather_epi.to_csv(FINAL_DIR / "global_weekly_weather_epi_2015_2019.csv", index=False)

    summary = {
        "global_epi_rows": int(len(global_epi)),
        "global_weather_epi_rows": int(len(global_weather_epi)),
        "min_year": int(global_weather_epi["year"].min()),
        "max_year": int(global_weather_epi["year"].max()),
    }
    write_json(FINAL_DIR / "global_weekly_2015_2019.summary.json", summary)
    return summary


if __name__ == "__main__":
    print(build_global_datasets())
