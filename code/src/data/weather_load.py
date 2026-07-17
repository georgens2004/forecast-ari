import time
import json
import requests
import pandas as pd
from pathlib import Path

from warnings import filterwarnings
filterwarnings("ignore", category=FutureWarning)

from src.utils.paths import PROCESSED_DIR, ensure_dir


START_DATE = "2015-01-01"
END_DATE = "2019-12-31"

OUTPUT_DIR = ensure_dir(PROCESSED_DIR / "weather_weekly")

OUTPUT_FILE = PROCESSED_DIR / "regions_weekly_weather_2015_2019.csv"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

WEEK_FREQ = "W-MON"
TEMPERATURE_COLD_THRESHOLD = -5.0
TEMPERATURE_HOT_THRESHOLD = 25.0


def download_hourly_weather_for_point(
    region: str,
    city: str,
    latitude: float,
    longitude: float,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    timeout: int = 60,
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "surface_pressure",
        ],
        "timezone": "UTC",
    }

    response = requests.get(
        OPEN_METEO_ARCHIVE_URL,
        params=params,
        timeout=timeout,
    )
    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError(f"No hourly data returned for {region}. Response: {data}")

    df = pd.DataFrame(data["hourly"])

    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["region"] = region
    df["city"] = city
    df["latitude"] = latitude
    df["longitude"] = longitude

    return df


def aggregate_hourly_to_weekly(df_hourly: pd.DataFrame) -> pd.DataFrame:
    df = df_hourly.copy()
    df = df.set_index("time").sort_index()
    df["temperature_cold_hour"] = (df["temperature_2m"] <= TEMPERATURE_COLD_THRESHOLD).astype(int)
    df["temperature_hot_hour"] = (df["temperature_2m"] >= TEMPERATURE_HOT_THRESHOLD).astype(int)

    weekly = (
        df
        .groupby(["region", "city", "latitude", "longitude"])
        .resample(WEEK_FREQ)
        .agg(
            avg_week_temperature=("temperature_2m", "mean"),
            min_week_temperature=("temperature_2m", "min"),
            max_week_temperature=("temperature_2m", "max"),
            std_week_temperature=("temperature_2m", "std"),
            average_humidity=("relative_humidity_2m", "mean"),
            min_week_humidity=("relative_humidity_2m", "min"),
            max_week_humidity=("relative_humidity_2m", "max"),
            std_week_humidity=("relative_humidity_2m", "std"),
            air_pressure=("surface_pressure", "mean"),
            min_week_pressure=("surface_pressure", "min"),
            max_week_pressure=("surface_pressure", "max"),
            std_week_pressure=("surface_pressure", "std"),
            cold_hours_below_minus_5=("temperature_cold_hour", "sum"),
            hot_hours_above_25=("temperature_hot_hour", "sum"),
        )
        .reset_index()
    )

    weekly["temperature_weekly_range"] = (
        weekly["max_week_temperature"] - weekly["min_week_temperature"]
    )
    weekly["humidity_weekly_range"] = (
        weekly["max_week_humidity"] - weekly["min_week_humidity"]
    )
    weekly["pressure_weekly_range"] = (
        weekly["max_week_pressure"] - weekly["min_week_pressure"]
    )

    weekly = weekly.rename(columns={"time": "week_end_date"})

    weekly["week_start_date"] = weekly["week_end_date"] - pd.to_timedelta(6, unit="D")
    weekly["year"] = weekly["week_end_date"].dt.isocalendar().year.astype(int)
    weekly["week"] = weekly["week_end_date"].dt.isocalendar().week.astype(int)

    weekly = weekly[
        [
            "region",
            "city",
            "latitude",
            "longitude",
            "week_start_date",
            "week_end_date",
            "year",
            "week",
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
    ]

    numeric_cols = [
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
    weekly[numeric_cols] = weekly[numeric_cols].round(3)

    return weekly


def download_all_regions_weekly_weather(
    region_points_config_file: Path = None,
    output_file: Path = OUTPUT_FILE,
    sleep_seconds: float = 3.0,
) -> pd.DataFrame:
    region_points = {}
    with open(region_points_config_file, "r", encoding="utf-8") as f:
        region_points = json.load(f)["region_points"]

    all_weekly = []
    failed = []

    for i, point in enumerate(region_points, start=1):
        if isinstance(point, str):
            continue
        region = point["region"]
        city = point["city"]
        lat = point["latitude"]
        lon = point["longitude"]

        print(f"[{i}/{len(region_points)}] Downloading: {region} ({city})")

        try:
            hourly = download_hourly_weather_for_point(
                region=region,
                city=city,
                latitude=lat,
                longitude=lon,
            )

            weekly = aggregate_hourly_to_weekly(hourly)
            all_weekly.append(weekly)

            safe_region_name = (
                region.lower()
                .replace(" ", "_")
                .replace("-", "_")
                .replace("/", "_")
            )
            per_region_file = OUTPUT_DIR / f"{safe_region_name}_weekly_weather.csv"
            weekly.to_csv(per_region_file, index=False)
        except Exception as e:
            print(f"FAILED: {region} ({city}) -> {e}")
            failed.append(
                {
                    "region": region,
                    "city": city,
                    "latitude": lat,
                    "longitude": lon,
                    "error": str(e),
                }
            )

        time.sleep(sleep_seconds)

    if not all_weekly:
        raise RuntimeError("No regions were downloaded successfully.")

    result = pd.concat(all_weekly, ignore_index=True)
    result.to_csv(output_file, index=False)

    if failed:
        failed_df = pd.DataFrame(failed)
        failed_file = OUTPUT_DIR / "failed_regions.csv"
        failed_df.to_csv(failed_file, index=False)
        print(f"\nSome regions failed. Saved failed list to: {failed_file}")

    print(f"\nDone. Combined weekly dataset saved to: {output_file}")
    print(f"Rows: {len(result):,}")
    print(f"Regions downloaded: {result['region'].nunique()}")

    return result


if __name__ == "__main__":
    config_path = Path(__file__).resolve().parent / "weather-config.json"
    download_all_regions_weekly_weather(region_points_config_file=config_path, output_file=OUTPUT_FILE)
