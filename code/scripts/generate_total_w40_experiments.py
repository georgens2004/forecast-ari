import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TRAIN_END = "2018-10-01"
EVAL_START = "2018-10-08"
EVAL_END = "2019-12-31"

EXPERIMENT_SPECS = [
    {
        "group": "global_epi",
        "template_dir": "global_epi_baseline_last_value",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "baseline_last_value",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_arima",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "arima",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_sarimax",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "sarimax",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_ridge_lag_calendar",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "ridge_lag_calendar",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_hist_gbrt",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "hist_gbrt",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_gam",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "gam",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_dlinear",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "dlinear",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_tide",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "tide",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_lstm",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "lstm",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_transformer",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "transformer",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_baseline_last_value",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "baseline_last_value",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_arima",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "arima",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_sarimax",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "sarimax",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_ridge_lag_calendar",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "ridge_lag_calendar",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_hist_gbrt_lag_calendar",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "hist_gbrt",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_gam",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "gam",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_dlinear",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "dlinear",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_tide",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "tide",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_lstm",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "lstm",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_transformer",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "transformer",
    },
]


def main() -> None:
    for spec in EXPERIMENT_SPECS:
        template_path = ROOT / "configs" / "experiments" / spec["group"] / spec["template_dir"] / "config.json"
        template = json.loads(template_path.read_text(encoding="utf-8"))
        group_root = ROOT / "configs" / "experiments" / spec["group"]

        experiment_dir = group_root / f"{spec['group']}_{spec['slug']}_total_w40split"
        experiment_dir.mkdir(parents=True, exist_ok=True)

        config = json.loads(json.dumps(template))
        config["experiment_id"] = f"{spec['group']}_{spec['slug']}_total_w40split"
        config["dataset"]["path"] = spec["dataset_path"]
        config["dataset"]["age_groups"] = ["total"]
        config["split"] = {
            "train_end": TRAIN_END,
            "eval_start": EVAL_START,
            "eval_end": EVAL_END,
        }

        (experiment_dir / "config.json").write_text(
            json.dumps(config, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
        print(experiment_dir)


if __name__ == "__main__":
    main()
