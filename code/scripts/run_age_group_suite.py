import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.config import load_experiment_config
from src.experiments.runner import run_experiment
from src.utils.io import write_json
from src.utils.paths import RESEARCH_DIR


GROUPS = {
    "global_epi": ROOT / "configs" / "experiments" / "global_epi",
    "federal_epi": ROOT / "configs" / "experiments" / "federal_epi",
}


def discover_configs() -> list[Path]:
    configs: list[Path] = []
    for group_root in GROUPS.values():
        for path in sorted(group_root.glob("*_age_*_w40split/config.json")):
            configs.append(path)
    return configs


def main() -> None:
    os.chdir(ROOT)
    configs = discover_configs()
    summary_rows: list[dict] = []

    for config_path in configs:
        config = load_experiment_config(config_path)
        result = run_experiment(config)
        overall = result["metrics"]["overall"]
        summary_rows.append(
            {
                "group": config_path.parent.parent.name,
                "experiment_name": config_path.parent.name,
                "experiment_id": config["experiment_id"],
                "model": config["model"]["name"],
                "dataset_path": config["dataset"]["path"],
                "age_group": config["dataset"]["age_groups"][0],
                "split_train_end": config["split"]["train_end"],
                "rows": overall.get("rows", 0),
                "mae": overall.get("mae"),
                "rmse": overall.get("rmse"),
                "bias": overall.get("bias"),
                "relative_mae_vs_baseline": overall.get("relative_mae_vs_baseline"),
                "experiment_dir": result["experiment_dir"],
            }
        )
        print(summary_rows[-1])

    summary_frame = pd.DataFrame(summary_rows).sort_values(
        ["group", "age_group", "mae"],
        na_position="last",
    )
    summary_path = RESEARCH_DIR / "age_group_suite_w40split_summary.csv"
    summary_frame.to_csv(summary_path, index=False)
    write_json(
        RESEARCH_DIR / "age_group_suite_w40split_summary.json",
        {"rows": summary_rows},
    )
    print({"summary_csv": str(summary_path), "experiments": len(summary_rows)})


if __name__ == "__main__":
    main()
