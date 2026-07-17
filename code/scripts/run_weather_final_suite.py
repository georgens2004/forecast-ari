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

from scripts.generate_weather_final_experiments import MODEL_SPECS


def ensure_generated_configs() -> None:
    script_path = ROOT / "scripts" / "generate_weather_final_experiments.py"
    namespace = {"__name__": "__main__", "__file__": str(script_path)}
    exec(compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec"), namespace)


def run_missing_experiments() -> None:
    for model_spec in MODEL_SPECS:
        config_path = (
            ROOT
            / "configs"
            / "experiments"
            / "federal_weather_epi"
            / f"federal_weather_{model_spec['slug']}_selected_weather_total_w40split"
            / "config.json"
        )
        experiment_dir = RESEARCH_DIR / f"federal_weather_{model_spec['slug']}_selected_weather_total_w40split"
        if (experiment_dir / "metrics.json").exists():
            continue
        run_experiment(load_experiment_config(config_path))


def run_final_ensemble() -> None:
    experiment_id = "federal_weather_adaptive_ensemble_selected_weather_total_w40split"
    experiment_dir = RESEARCH_DIR / experiment_id
    if (experiment_dir / "metrics.json").exists():
        return

    prediction_paths = [
        RESEARCH_DIR / "federal_weather_hist_gbrt_selected_weather_total_w40split" / "predictions.csv",
        RESEARCH_DIR / "federal_weather_random_forest_selected_weather_total_w40split" / "predictions.csv",
        RESEARCH_DIR / "federal_weather_sarimax_selected_weather_total_w40split" / "predictions.csv",
    ]
    combined = combine_prediction_files(prediction_paths, method="adaptive")
    out_dir = init_experiment_dir(experiment_id)
    write_predictions(out_dir / "predictions.csv", combined)
    metrics = summarize_metrics(combined, task_kind="regression")
    write_metrics(out_dir / "metrics.json", metrics)


def load_metrics(experiment_id: str) -> dict:
    return json.loads((RESEARCH_DIR / experiment_id / "metrics.json").read_text(encoding="utf-8"))


def build_summaries() -> None:
    rows = []
    horizon_rows = []
    for model_spec in MODEL_SPECS:
        experiment_id = f"federal_weather_{model_spec['slug']}_selected_weather_total_w40split"
        metrics = load_metrics(experiment_id)
        overall = metrics["overall"]
        rows.append(
            {
                "model": model_spec["slug"],
                "experiment_id": experiment_id,
                "rows": overall["rows"],
                "mae": overall["mae"],
                "rmse": overall["rmse"],
                "bias": overall["bias"],
            }
        )
        for horizon, horizon_metrics in metrics["by_horizon"].items():
            horizon_rows.append(
                {
                    "model": model_spec["slug"],
                    "experiment_id": experiment_id,
                    "horizon": int(horizon),
                    "rows": horizon_metrics["rows"],
                    "mae": horizon_metrics["mae"],
                    "rmse": horizon_metrics["rmse"],
                    "bias": horizon_metrics["bias"],
                }
            )

    ensemble_id = "federal_weather_adaptive_ensemble_selected_weather_total_w40split"
    metrics = load_metrics(ensemble_id)
    rows.append(
        {
            "model": "adaptive_ensemble",
            "experiment_id": ensemble_id,
            "rows": metrics["overall"]["rows"],
            "mae": metrics["overall"]["mae"],
            "rmse": metrics["overall"]["rmse"],
            "bias": metrics["overall"]["bias"],
        }
    )
    for horizon, horizon_metrics in metrics["by_horizon"].items():
        horizon_rows.append(
            {
                "model": "adaptive_ensemble",
                "experiment_id": ensemble_id,
                "horizon": int(horizon),
                "rows": horizon_metrics["rows"],
                "mae": horizon_metrics["mae"],
                "rmse": horizon_metrics["rmse"],
                "bias": horizon_metrics["bias"],
            }
        )

    overall_df = pd.DataFrame(rows).sort_values(["mae", "model"]).reset_index(drop=True)
    horizon_df = pd.DataFrame(horizon_rows).sort_values(["horizon", "mae", "model"]).reset_index(drop=True)
    overall_path = RESEARCH_DIR / "weather_final_summary.csv"
    horizon_path = RESEARCH_DIR / "weather_final_by_horizon.csv"
    overall_df.to_csv(overall_path, index=False)
    horizon_df.to_csv(horizon_path, index=False)
    write_json(
        RESEARCH_DIR / "weather_final_summary.json",
        {
            "overall_summary_csv": str(overall_path),
            "horizon_summary_csv": str(horizon_path),
            "overall_rows": overall_df.to_dict("records"),
            "horizon_rows": horizon_df.to_dict("records"),
        },
    )


def main() -> None:
    os.chdir(ROOT)
    ensure_generated_configs()
    run_missing_experiments()
    run_final_ensemble()
    build_summaries()


if __name__ == "__main__":
    main()
