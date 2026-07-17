from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.dates import iso_week_start
from src.utils.io import write_json


FEDERAL_DISTRICT_RU_TO_EN = {
    "Центральный ФО": "Central Federal District",
    "Северо-Западный ФО": "Northwestern Federal District",
    "Южный ФО": "Southern Federal District",
    "Северо-Кавказский ФО": "North Caucasian Federal District",
    "Приволжский ФО": "Volga Federal District",
    "Уральский ФО": "Ural Federal District",
    "Сибирский ФО": "Siberian Federal District",
    "Дальневосточный ФО": "Far Eastern Federal District",
}

WEATHER_REGION_TO_FEDERAL_DISTRICT = {
    "Adygea": "Southern Federal District",
    "Altai Krai": "Siberian Federal District",
    "Altai Republic": "Siberian Federal District",
    "Amur Oblast": "Far Eastern Federal District",
    "Arkhangelsk Oblast": "Northwestern Federal District",
    "Astrakhan Oblast": "Southern Federal District",
    "Bashkortostan": "Volga Federal District",
    "Belgorod Oblast": "Central Federal District",
    "Bryansk Oblast": "Central Federal District",
    "Buryatia": "Far Eastern Federal District",
    "Chechen Republic": "North Caucasian Federal District",
    "Chelyabinsk Oblast": "Ural Federal District",
    "Chukotka Autonomous Okrug": "Far Eastern Federal District",
    "Chuvash Republic": "Volga Federal District",
    "Dagestan": "North Caucasian Federal District",
    "Ingushetia": "North Caucasian Federal District",
    "Irkutsk Oblast": "Siberian Federal District",
    "Ivanovo Oblast": "Central Federal District",
    "Jewish Autonomous Oblast": "Far Eastern Federal District",
    "Kabardino-Balkaria": "North Caucasian Federal District",
    "Kaliningrad Oblast": "Northwestern Federal District",
    "Kalmykia": "Southern Federal District",
    "Kaluga Oblast": "Central Federal District",
    "Kamchatka Krai": "Far Eastern Federal District",
    "Karachay-Cherkessia": "North Caucasian Federal District",
    "Karelia": "Northwestern Federal District",
    "Kemerovo Oblast": "Siberian Federal District",
    "Khabarovsk Krai": "Far Eastern Federal District",
    "Khakassia": "Siberian Federal District",
    "Khanty-Mansi Autonomous Okrug": "Ural Federal District",
    "Kirov Oblast": "Volga Federal District",
    "Komi Republic": "Northwestern Federal District",
    "Kostroma Oblast": "Central Federal District",
    "Krasnodar Krai": "Southern Federal District",
    "Krasnoyarsk Krai": "Siberian Federal District",
    "Kurgan Oblast": "Ural Federal District",
    "Kursk Oblast": "Central Federal District",
    "Leningrad Oblast": "Northwestern Federal District",
    "Lipetsk Oblast": "Central Federal District",
    "Magadan Oblast": "Far Eastern Federal District",
    "Mari El": "Volga Federal District",
    "Mordovia": "Volga Federal District",
    "Moscow": "Central Federal District",
    "Moscow Oblast": "Central Federal District",
    "Murmansk Oblast": "Northwestern Federal District",
    "Nenets Autonomous Okrug": "Northwestern Federal District",
    "Nizhny Novgorod Oblast": "Volga Federal District",
    "North Ossetia-Alania": "North Caucasian Federal District",
    "Novgorod Oblast": "Northwestern Federal District",
    "Novosibirsk Oblast": "Siberian Federal District",
    "Omsk Oblast": "Siberian Federal District",
    "Orenburg Oblast": "Volga Federal District",
    "Oryol Oblast": "Central Federal District",
    "Penza Oblast": "Volga Federal District",
    "Perm Krai": "Volga Federal District",
    "Primorsky Krai": "Far Eastern Federal District",
    "Pskov Oblast": "Northwestern Federal District",
    "Rostov Oblast": "Southern Federal District",
    "Ryazan Oblast": "Central Federal District",
    "Saint Petersburg": "Northwestern Federal District",
    "Sakha Republic": "Far Eastern Federal District",
    "Sakhalin Oblast": "Far Eastern Federal District",
    "Samara Oblast": "Volga Federal District",
    "Saratov Oblast": "Volga Federal District",
    "Sevastopol": "Southern Federal District",
    "Smolensk Oblast": "Central Federal District",
    "Stavropol Krai": "North Caucasian Federal District",
    "Sverdlovsk Oblast": "Ural Federal District",
    "Tambov Oblast": "Central Federal District",
    "Tatarstan": "Volga Federal District",
    "Tomsk Oblast": "Siberian Federal District",
    "Tula Oblast": "Central Federal District",
    "Tuva": "Siberian Federal District",
    "Tver Oblast": "Central Federal District",
    "Tyumen Oblast": "Ural Federal District",
    "Udmurtia": "Volga Federal District",
    "Ulyanovsk Oblast": "Volga Federal District",
    "Vladimir Oblast": "Central Federal District",
    "Volgograd Oblast": "Southern Federal District",
    "Vologda Oblast": "Northwestern Federal District",
    "Voronezh Oblast": "Central Federal District",
    "Yamalo-Nenets Autonomous Okrug": "Ural Federal District",
    "Yaroslavl Oblast": "Central Federal District",
    "Zabaykalsky Krai": "Far Eastern Federal District",
}

EPI_VALUE_COLUMNS = [
    "ARI_0_2",
    "ARI_3_6",
    "ARI_7_14",
    "ARI_15",
    "ARI_TOTAL",
    "ILI_0_2",
    "ILI_3_6",
    "ILI_7_14",
    "ILI_15",
    "ILI_TOTAL",
    "POP_0_2",
    "POP_3_6",
    "POP_7_14",
    "POP_15",
    "POP_TOTAL",
]

WEATHER_NUMERIC_COLUMNS = [
    "latitude",
    "longitude",
    "avg_week_temperature",
    "min_week_temperature",
    "max_week_temperature",
    "std_week_temperature",
    "temperature_weekly_range",
    "cold_hours_below_minus_5",
    "hot_hours_above_25",
    "average_humidity",
    "min_week_humidity",
    "max_week_humidity",
    "std_week_humidity",
    "humidity_weekly_range",
    "air_pressure",
    "min_week_pressure",
    "max_week_pressure",
    "std_week_pressure",
    "pressure_weekly_range",
]


def _rename_epi_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.rename(columns={column: column.lower() for column in EPI_VALUE_COLUMNS})
    incidence_pairs = {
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
    for cases_col, pop_col in incidence_pairs.items():
        renamed[f"{cases_col}_per_100k"] = (
            renamed[cases_col] / renamed[pop_col].where(renamed[pop_col] > 0) * 100_000.0
        )
    return renamed


def _read_epi_source(epi_path: Path) -> pd.DataFrame:
    suffix = epi_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(epi_path)
    if suffix == ".csv":
        return pd.read_csv(epi_path)
    raise ValueError(f"Unsupported epidemiological source format: {epi_path}")


def build_federal_district_epi_dataset(epi_path: Path) -> pd.DataFrame:
    epi = _read_epi_source(epi_path)
    epi["federal_district_ru"] = epi["REGION_NAME"].astype(str).str.strip()
    epi["federal_district"] = epi["federal_district_ru"].map(FEDERAL_DISTRICT_RU_TO_EN)
    epi["epi_week_start_date"] = epi.apply(lambda row: iso_week_start(int(row["YEAR"]), int(row["WEEK"])), axis=1)

    missing_mapping = sorted(epi.loc[epi["federal_district"].isna(), "federal_district_ru"].dropna().unique().tolist())
    if missing_mapping:
        raise ValueError(f"Missing federal district translations for: {missing_mapping}")

    aggregated = (
        epi.groupby(["federal_district", "YEAR", "WEEK"], as_index=False)[EPI_VALUE_COLUMNS]
        .sum()
        .rename(columns={"YEAR": "year", "WEEK": "week"})
    )
    source_counts = (
        epi.groupby(["federal_district", "YEAR", "WEEK"], as_index=False)["DISTRICT_NAME"]
        .nunique()
        .rename(columns={"YEAR": "year", "WEEK": "week", "DISTRICT_NAME": "source_city_count"})
    )
    epi_dates = (
        epi.groupby(["federal_district", "YEAR", "WEEK"], as_index=False)["epi_week_start_date"]
        .min()
        .rename(columns={"YEAR": "year", "WEEK": "week"})
    )

    aggregated = aggregated.merge(source_counts, on=["federal_district", "year", "week"], how="left")
    aggregated = aggregated.merge(epi_dates, on=["federal_district", "year", "week"], how="left")
    aggregated = _rename_epi_columns(aggregated)
    aggregated = aggregated.sort_values(["federal_district", "year", "week"]).reset_index(drop=True)
    return aggregated


def build_federal_district_weather_dataset(weather_path: Path) -> pd.DataFrame:
    weather = pd.read_csv(weather_path)
    weather["federal_district"] = weather["region"].map(WEATHER_REGION_TO_FEDERAL_DISTRICT)

    missing_mapping = sorted(weather.loc[weather["federal_district"].isna(), "region"].dropna().unique().tolist())
    if missing_mapping:
        raise ValueError(f"Missing weather region to federal district mappings for: {missing_mapping}")

    agg_spec = {
        "week_start_date": ("week_start_date", "min"),
        "week_end_date": ("week_end_date", "max"),
        "latitude": ("latitude", "mean"),
        "longitude": ("longitude", "mean"),
        "avg_week_temperature": ("avg_week_temperature", "mean"),
        "min_week_temperature": ("min_week_temperature", "min"),
        "max_week_temperature": ("max_week_temperature", "max"),
        "average_humidity": ("average_humidity", "mean"),
        "air_pressure": ("air_pressure", "mean"),
        "source_region_count": ("region", "nunique"),
    }
    optional_agg_spec = {
        "std_week_temperature": ("std_week_temperature", "mean"),
        "temperature_weekly_range": ("temperature_weekly_range", "mean"),
        "cold_hours_below_minus_5": ("cold_hours_below_minus_5", "mean"),
        "hot_hours_above_25": ("hot_hours_above_25", "mean"),
        "min_week_humidity": ("min_week_humidity", "min"),
        "max_week_humidity": ("max_week_humidity", "max"),
        "std_week_humidity": ("std_week_humidity", "mean"),
        "humidity_weekly_range": ("humidity_weekly_range", "mean"),
        "min_week_pressure": ("min_week_pressure", "min"),
        "max_week_pressure": ("max_week_pressure", "max"),
        "std_week_pressure": ("std_week_pressure", "mean"),
        "pressure_weekly_range": ("pressure_weekly_range", "mean"),
    }
    agg_spec.update({key: value for key, value in optional_agg_spec.items() if value[0] in weather.columns})

    aggregated = (
        weather.groupby(["federal_district", "year", "week"], as_index=False)
        .agg(**agg_spec)
        .sort_values(["federal_district", "year", "week"])
        .reset_index(drop=True)
    )
    if {"min_week_temperature", "max_week_temperature"}.issubset(aggregated.columns):
        aggregated["temperature_weekly_range"] = (
            aggregated["max_week_temperature"] - aggregated["min_week_temperature"]
        )
    if {"min_week_humidity", "max_week_humidity"}.issubset(aggregated.columns):
        aggregated["humidity_weekly_range"] = (
            aggregated["max_week_humidity"] - aggregated["min_week_humidity"]
        )
    if {"min_week_pressure", "max_week_pressure"}.issubset(aggregated.columns):
        aggregated["pressure_weekly_range"] = (
            aggregated["max_week_pressure"] - aggregated["min_week_pressure"]
        )
    return aggregated


def merge_federal_district_weather_and_epi(
    weather_fd_df: pd.DataFrame,
    epi_fd_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    merged = epi_fd_df.merge(
        weather_fd_df,
        on=["federal_district", "year", "week"],
        how="left",
        validate="1:1",
        suffixes=("_epi", ""),
    )

    matched_districts = sorted(
        set(merged.loc[merged["avg_week_temperature"].notna(), "federal_district"].dropna().unique().tolist())
    )
    epi_districts = set(epi_fd_df["federal_district"].dropna().unique().tolist())
    weather_districts = set(weather_fd_df["federal_district"].dropna().unique().tolist())
    summary = {
        "weather_federal_districts": len(weather_districts),
        "epi_federal_districts": len(epi_districts),
        "matched_federal_districts": len(matched_districts),
        "unmatched_epi_federal_districts": sorted(epi_districts - weather_districts),
        "weather_only_federal_districts": sorted(weather_districts - epi_districts),
        "merged_rows": int(len(merged)),
        "rows_with_weather_data": int(merged["avg_week_temperature"].notna().sum()),
        "rows_missing_weather_data": int(merged["avg_week_temperature"].isna().sum()),
        "min_year": int(merged["year"].min()),
        "max_year": int(merged["year"].max()),
    }
    return merged, summary


def build_and_save_federal_district_weather_epi_dataset(
    *,
    epi_path: Path,
    weather_path: Path,
    output_epi_path: Path,
    output_weather_path: Path,
    output_merged_path: Path,
    summary_path: Path,
) -> dict:
    aggregated_epi = build_federal_district_epi_dataset(epi_path)
    aggregated_weather = build_federal_district_weather_dataset(weather_path)
    merged, summary = merge_federal_district_weather_and_epi(aggregated_weather, aggregated_epi)

    output_epi_path.parent.mkdir(parents=True, exist_ok=True)
    output_weather_path.parent.mkdir(parents=True, exist_ok=True)
    output_merged_path.parent.mkdir(parents=True, exist_ok=True)
    aggregated_epi.to_csv(output_epi_path, index=False)
    aggregated_weather.to_csv(output_weather_path, index=False)
    merged.to_csv(output_merged_path, index=False)
    write_json(summary_path, summary)
    return summary
