import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


AGE_GROUPS = [
    ("0-2", "0_2"),
    ("3-6", "3_6"),
    ("7-14", "7_14"),
    ("15+", "15_plus"),
]

TRAIN_END = "2018-10-01"
EVAL_START = "2018-10-08"
EVAL_END = "2019-12-31"

EXPERIMENT_SPECS = [
    {
        "group": "global_epi",
        "template_dir": "global_epi_random_forest_total_w40split",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "random_forest",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_lightgbm_total_w40split",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "lightgbm",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_catboost_total_w40split",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "catboost",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_gam_total_w40split",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "gam",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_dlinear_total_w40split",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "dlinear",
    },
    {
        "group": "global_epi",
        "template_dir": "global_epi_tide_total_w40split",
        "dataset_path": "data/final/global_weekly_epi.csv",
        "slug": "tide",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_random_forest_total_w40split",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "random_forest",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_lightgbm_total_w40split",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "lightgbm",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_catboost_total_w40split",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "catboost",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_gam_total_w40split",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "gam",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_dlinear_total_w40split",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "dlinear",
    },
    {
        "group": "federal_epi",
        "template_dir": "federal_epi_tide_total_w40split",
        "dataset_path": "data/final/federal_districts_weekly_epi.csv",
        "slug": "tide",
    },
]


def main() -> None:
    for spec in EXPERIMENT_SPECS:
        template_path = ROOT / "configs" / "experiments" / spec["group"] / spec["template_dir"] / "config.json"
        template = json.loads(template_path.read_text(encoding="utf-8"))
        group_root = ROOT / "configs" / "experiments" / spec["group"]

        for age_group_label, age_group_slug in AGE_GROUPS:
            experiment_dir = group_root / f"{spec['group']}_{spec['slug']}_age_{age_group_slug}_w40split"
            experiment_dir.mkdir(parents=True, exist_ok=True)

            config = json.loads(json.dumps(template))
            config["experiment_id"] = f"{spec['group']}_{spec['slug']}_age_{age_group_slug}_w40split"
            config["dataset"]["path"] = spec["dataset_path"]
            config["dataset"]["age_groups"] = [age_group_label]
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
