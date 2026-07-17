import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TRAIN_END = "2018-10-01"
EVAL_START = "2018-10-08"
EVAL_END = "2019-12-31"

WEATHER_COLUMNS = {
    "all_weather": [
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
    ],
    "temperature_family": [
        "avg_week_temperature",
        "min_week_temperature",
        "max_week_temperature",
        "std_week_temperature",
        "temperature_weekly_range",
        "cold_hours_below_minus_5",
        "hot_hours_above_25",
    ],
    "humidity_family": [
        "average_humidity",
        "min_week_humidity",
        "max_week_humidity",
        "std_week_humidity",
        "humidity_weekly_range",
    ],
    "pressure_family": [
        "air_pressure",
        "min_week_pressure",
        "max_week_pressure",
        "std_week_pressure",
        "pressure_weekly_range",
    ],
    "temp_humidity_core": [
        "avg_week_temperature",
        "min_week_temperature",
        "max_week_temperature",
        "std_week_humidity",
        "humidity_weekly_range",
        "cold_hours_below_minus_5",
    ],
    "temp_humidity_extended": [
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
    ],
}

MODEL_SPECS = [
    {
        "slug": "ridge",
        "template_dir": "federal_epi_ridge_lag_calendar_total_w40split",
    },
    {
        "slug": "hist_gbrt",
        "template_dir": "federal_epi_hist_gbrt_total_w40split",
    },
    {
        "slug": "lightgbm",
        "template_dir": "federal_epi_lightgbm_total_w40split",
    },
    {
        "slug": "gam",
        "template_dir": "federal_epi_gam_total_w40split",
    },
    {
        "slug": "dlinear",
        "template_dir": "federal_epi_dlinear_total_w40split",
    },
    {
        "slug": "tide",
        "template_dir": "federal_epi_tide_total_w40split",
    },
    {
        "slug": "random_forest",
        "template_dir": "federal_epi_random_forest_total_w40split",
    },
    {
        "slug": "catboost",
        "template_dir": "federal_epi_catboost_total_w40split",
    },
]


def main() -> None:
    group_root = ROOT / "configs" / "experiments" / "federal_weather_epi"
    for model_spec in MODEL_SPECS:
        template_path = (
            ROOT / "configs" / "experiments" / "federal_epi" / model_spec["template_dir"] / "config.json"
        )
        template = json.loads(template_path.read_text(encoding="utf-8"))

        for subset_name, subset_columns in WEATHER_COLUMNS.items():
            experiment_id = f"federal_weather_{model_spec['slug']}_{subset_name}_total_w40split"
            experiment_dir = group_root / experiment_id
            experiment_dir.mkdir(parents=True, exist_ok=True)

            config = json.loads(json.dumps(template))
            config["experiment_id"] = experiment_id
            config["dataset"]["path"] = "data/final/federal_districts_weekly_weather_epi.csv"
            config["dataset"]["age_groups"] = ["total"]
            config["split"] = {
                "train_end": TRAIN_END,
                "eval_start": EVAL_START,
                "eval_end": EVAL_END,
            }
            config.setdefault("features", {})
            config["features"]["weather"] = {
                "enabled": True,
                "columns": subset_columns,
                "lags": [1, 2, 4],
            }

            (experiment_dir / "config.json").write_text(
                json.dumps(config, ensure_ascii=True, indent=2) + "\n",
                encoding="utf-8",
            )
            print(experiment_dir)


if __name__ == "__main__":
    main()
