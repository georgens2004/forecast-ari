import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TRAIN_END = "2018-10-01"
EVAL_START = "2018-10-08"
EVAL_END = "2019-12-31"

SELECTED_WEATHER_COLUMNS = [
    "avg_week_temperature",
    "min_week_temperature",
    "max_week_temperature",
    "std_week_temperature",
    "temperature_weekly_range",
    "cold_hours_below_minus_5",
    "hot_hours_above_25",
]

MODEL_SPECS = [
    {
        "slug": "baseline_last_value",
        "template_dir": "federal_epi_baseline_last_value_total_w40split",
        "weather_enabled": False,
    },
    {
        "slug": "arima",
        "template_dir": "federal_epi_arima_total_w40split",
        "weather_enabled": False,
    },
    {
        "slug": "sarimax",
        "template_dir": "federal_epi_sarimax_total_w40split",
        "weather_enabled": False,
    },
    {
        "slug": "ridge",
        "template_dir": "federal_epi_ridge_lag_calendar_total_w40split",
        "weather_enabled": True,
    },
    {
        "slug": "hist_gbrt",
        "template_dir": "federal_epi_hist_gbrt_total_w40split",
        "weather_enabled": True,
    },
    {
        "slug": "random_forest",
        "template_dir": "federal_epi_random_forest_total_w40split",
        "weather_enabled": True,
    },
    {
        "slug": "lightgbm",
        "template_dir": "federal_epi_lightgbm_total_w40split",
        "weather_enabled": True,
    },
    {
        "slug": "gam",
        "template_dir": "federal_epi_gam_total_w40split",
        "weather_enabled": True,
    },
    {
        "slug": "dlinear",
        "template_dir": "federal_epi_dlinear_total_w40split",
        "weather_enabled": True,
    },
    {
        "slug": "tide",
        "template_dir": "federal_epi_tide_total_w40split",
        "weather_enabled": True,
    },
    {
        "slug": "catboost",
        "template_dir": "federal_epi_catboost_total_w40split",
        "weather_enabled": True,
    },
]


def main() -> None:
    group_root = ROOT / "configs" / "experiments" / "federal_weather_epi"
    for model_spec in MODEL_SPECS:
        template_path = ROOT / "configs" / "experiments" / "federal_epi" / model_spec["template_dir"] / "config.json"
        template = json.loads(template_path.read_text(encoding="utf-8"))

        experiment_id = f"federal_weather_{model_spec['slug']}_selected_weather_total_w40split"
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
        if model_spec["weather_enabled"]:
            config.setdefault("features", {})
            config["features"]["weather"] = {
                "enabled": True,
                "columns": SELECTED_WEATHER_COLUMNS,
                "lags": [1, 2, 4],
            }
        else:
            config.setdefault("features", {})
            config["features"]["weather"] = {"enabled": False, "columns": [], "lags": []}

        (experiment_dir / "config.json").write_text(
            json.dumps(config, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
        print(experiment_dir)


if __name__ == "__main__":
    main()
