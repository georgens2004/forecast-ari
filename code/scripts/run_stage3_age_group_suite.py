import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import summarize_metrics
from src.experiments.config import load_experiment_config
from src.experiments.runner import run_experiment
from src.models.ensemble import combine_prediction_files
from src.utils.artifacts import init_experiment_dir, write_metrics, write_predictions
from src.utils.io import write_json
from src.utils.paths import RESEARCH_DIR


AGE_GROUPS = [
    ("0-2", "0_2"),
    ("3-6", "3_6"),
    ("7-14", "7_14"),
    ("15+", "15_plus"),
    ("total", "total"),
]

GROUPS = ["global_epi", "federal_epi"]
MODELS = ["sarimax", "hist_gbrt", "random_forest", "lightgbm", "catboost", "gam", "dlinear", "tide"]
NEW_CONFIG_MODELS = ["random_forest", "lightgbm", "catboost", "gam", "dlinear", "tide"]


def experiment_id_for(group: str, model: str, age_slug: str) -> str:
    if age_slug == "total":
        if model in {"random_forest", "lightgbm", "catboost", "gam", "dlinear", "tide"}:
            return f"{group}_{model}_total_w40split"
        return f"{group}_{model}_total_w40split"
    return f"{group}_{model}_age_{age_slug}_w40split"


def ensemble_experiment_id(group: str, age_slug: str) -> str:
    if age_slug == "total":
        return f"{group}_adaptive_ensemble_total_w40split"
    return f"{group}_adaptive_ensemble_age_{age_slug}_w40split"


def ensure_generated_configs() -> None:
    script_path = ROOT / "scripts" / "generate_stage3_age_group_experiments.py"
    namespace = {"__name__": "__main__", "__file__": str(script_path)}
    exec(compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec"), namespace)


def run_missing_individual_experiments() -> None:
    for group in GROUPS:
        for model in NEW_CONFIG_MODELS:
            for _, age_slug in AGE_GROUPS:
                if age_slug == "total":
                    continue
                config_path = (
                    ROOT
                    / "configs"
                    / "experiments"
                    / group
                    / f"{group}_{model}_age_{age_slug}_w40split"
                    / "config.json"
                )
                experiment_dir = RESEARCH_DIR / f"{group}_{model}_age_{age_slug}_w40split"
                metrics_path = experiment_dir / "metrics.json"
                if metrics_path.exists():
                    continue
                run_experiment(load_experiment_config(config_path))


def run_age_group_ensembles() -> None:
    for group in GROUPS:
        for age_label, age_slug in AGE_GROUPS:
            if age_slug == "total":
                continue
            experiment_id = ensemble_experiment_id(group, age_slug)
            experiment_dir = RESEARCH_DIR / experiment_id
            metrics_path = experiment_dir / "metrics.json"
            if metrics_path.exists():
                continue

            prediction_paths = [
                RESEARCH_DIR / experiment_id_for(group, "hist_gbrt", age_slug) / "predictions.csv",
                RESEARCH_DIR / experiment_id_for(group, "random_forest", age_slug) / "predictions.csv",
                RESEARCH_DIR / experiment_id_for(group, "sarimax", age_slug) / "predictions.csv",
            ]
            combined = combine_prediction_files(prediction_paths, method="adaptive")
            out_dir = init_experiment_dir(experiment_id)
            write_predictions(out_dir / "predictions.csv", combined)
            metrics = summarize_metrics(combined, task_kind="regression")
            write_metrics(out_dir / "metrics.json", metrics)


def load_metrics(experiment_id: str) -> dict:
    return json.loads((RESEARCH_DIR / experiment_id / "metrics.json").read_text(encoding="utf-8"))


def build_summary() -> None:
    rows = []
    for group in GROUPS:
        for age_label, age_slug in AGE_GROUPS:
            for model in MODELS:
                experiment_id = experiment_id_for(group, model, age_slug)
                metrics = load_metrics(experiment_id)["overall"]
                rows.append(
                    {
                        "group": group,
                        "age_group": age_label,
                        "model": model,
                        "experiment_id": experiment_id,
                        "rows": metrics["rows"],
                        "mae": metrics["mae"],
                        "rmse": metrics["rmse"],
                        "bias": metrics["bias"],
                    }
                )

            ensemble_id = ensemble_experiment_id(group, age_slug)
            metrics = load_metrics(ensemble_id)["overall"]
            rows.append(
                {
                    "group": group,
                    "age_group": age_label,
                    "model": "adaptive_ensemble",
                    "experiment_id": ensemble_id,
                    "rows": metrics["rows"],
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "bias": metrics["bias"],
                }
            )

    summary = pd.DataFrame(rows).sort_values(["group", "age_group", "mae", "model"]).reset_index(drop=True)
    summary_path = RESEARCH_DIR / "stage3_age_group_summary.csv"
    summary.to_csv(summary_path, index=False)

    best = (
        summary.sort_values(["group", "age_group", "mae", "model"])
        .groupby(["group", "age_group"], as_index=False)
        .first()
    )
    best_path = RESEARCH_DIR / "stage3_age_group_best_models.csv"
    best.to_csv(best_path, index=False)

    write_json(
        RESEARCH_DIR / "stage3_age_group_summary.json",
        {
            "summary_csv": str(summary_path),
            "best_models_csv": str(best_path),
            "rows": summary.to_dict("records"),
            "best_rows": best.to_dict("records"),
        },
    )


def main() -> None:
    os.chdir(ROOT)
    ensure_generated_configs()
    run_missing_individual_experiments()
    run_age_group_ensembles()
    build_summary()


if __name__ == "__main__":
    main()
