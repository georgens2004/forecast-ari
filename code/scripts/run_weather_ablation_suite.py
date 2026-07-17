import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.config import load_experiment_config
from src.experiments.runner import run_experiment
from src.evaluation.metrics import summarize_metrics
from src.models.ensemble import combine_prediction_files
from src.utils.artifacts import init_experiment_dir, write_metrics, write_predictions
from src.utils.io import write_json
from src.utils.paths import RESEARCH_DIR

from scripts.generate_weather_ablation_experiments import MODEL_SPECS, WEATHER_COLUMNS


BASELINE_EXPERIMENTS = {
    "ridge": "federal_epi_ridge_lag_calendar_total_w40split",
    "hist_gbrt": "federal_epi_hist_gbrt_total_w40split",
    "lightgbm": "federal_epi_lightgbm_total_w40split",
    "gam": "federal_epi_gam_total_w40split",
    "dlinear": "federal_epi_dlinear_total_w40split",
    "tide": "federal_epi_tide_total_w40split",
    "random_forest": "federal_epi_random_forest_total_w40split",
    "catboost": "federal_epi_catboost_total_w40split",
    "adaptive_ensemble": "federal_epi_adaptive_ensemble_total_w40split",
}


def ensure_generated_configs() -> None:
    script_path = ROOT / "scripts" / "generate_weather_ablation_experiments.py"
    namespace = {"__name__": "__main__", "__file__": str(script_path)}
    exec(compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec"), namespace)


def run_missing_experiments() -> None:
    for model_spec in MODEL_SPECS:
        for subset_name in WEATHER_COLUMNS:
            config_path = (
                ROOT
                / "configs"
                / "experiments"
                / "federal_weather_epi"
                / f"federal_weather_{model_spec['slug']}_{subset_name}_total_w40split"
                / "config.json"
            )
            experiment_dir = RESEARCH_DIR / f"federal_weather_{model_spec['slug']}_{subset_name}_total_w40split"
            if (experiment_dir / "metrics.json").exists():
                continue
            run_experiment(load_experiment_config(config_path))


def compute_importance_for_full_weather() -> None:
    python_bin = ROOT.parent / "env" / "bin" / "python"
    for model_slug in ["ridge", "hist_gbrt"]:
        config_path = (
            ROOT
            / "configs"
            / "experiments"
            / "federal_weather_epi"
            / f"federal_weather_{model_slug}_all_weather_total_w40split"
            / "config.json"
        )
        experiment_dir = RESEARCH_DIR / f"federal_weather_{model_slug}_all_weather_total_w40split"
        if (experiment_dir / "feature_importance.csv").exists():
            continue
        subprocess.run(
            [str(python_bin), "scripts/compute_feature_importance.py", str(config_path)],
            cwd=ROOT,
            check=True,
        )


def run_adaptive_subset_ensembles() -> None:
    for subset_name in WEATHER_COLUMNS:
        experiment_id = f"federal_weather_adaptive_ensemble_{subset_name}_total_w40split"
        prediction_paths = [
            RESEARCH_DIR / f"federal_weather_hist_gbrt_{subset_name}_total_w40split" / "predictions.csv",
            RESEARCH_DIR / f"federal_weather_random_forest_{subset_name}_total_w40split" / "predictions.csv",
            RESEARCH_DIR / "federal_epi_sarimax_total_w40split" / "predictions.csv",
        ]
        combined = combine_prediction_files(prediction_paths, method="adaptive")
        out_dir = init_experiment_dir(experiment_id)
        write_predictions(out_dir / "predictions.csv", combined)
        metrics = summarize_metrics(combined, task_kind="regression")
        write_metrics(out_dir / "metrics.json", metrics)


def load_overall_metrics(experiment_id: str) -> dict:
    return json.loads((RESEARCH_DIR / experiment_id / "metrics.json").read_text(encoding="utf-8"))["overall"]


def load_horizon_metrics(experiment_id: str) -> dict:
    return json.loads((RESEARCH_DIR / experiment_id / "metrics.json").read_text(encoding="utf-8"))["by_horizon"]


def build_summaries() -> None:
    overall_rows = []
    horizon_rows = []
    for model_spec in MODEL_SPECS:
        baseline = load_overall_metrics(BASELINE_EXPERIMENTS[model_spec["slug"]])
        for subset_name in WEATHER_COLUMNS:
            experiment_id = f"federal_weather_{model_spec['slug']}_{subset_name}_total_w40split"
            overall = load_overall_metrics(experiment_id)
            overall_rows.append(
                {
                    "model": model_spec["slug"],
                    "weather_subset": subset_name,
                    "experiment_id": experiment_id,
                    "rows": overall["rows"],
                    "mae": overall["mae"],
                    "rmse": overall["rmse"],
                    "bias": overall["bias"],
                    "baseline_mae_without_weather": baseline["mae"],
                    "mae_delta_vs_no_weather": overall["mae"] - baseline["mae"],
                }
            )
            for horizon, metrics in load_horizon_metrics(experiment_id).items():
                horizon_rows.append(
                    {
                        "model": model_spec["slug"],
                        "weather_subset": subset_name,
                        "experiment_id": experiment_id,
                        "horizon": int(horizon),
                        "rows": metrics["rows"],
                        "mae": metrics["mae"],
                        "rmse": metrics["rmse"],
                        "bias": metrics["bias"],
                    }
                )

    adaptive_baseline = load_overall_metrics(BASELINE_EXPERIMENTS["adaptive_ensemble"])
    for subset_name in WEATHER_COLUMNS:
        experiment_id = f"federal_weather_adaptive_ensemble_{subset_name}_total_w40split"
        overall = load_overall_metrics(experiment_id)
        overall_rows.append(
            {
                "model": "adaptive_ensemble",
                "weather_subset": subset_name,
                "experiment_id": experiment_id,
                "rows": overall["rows"],
                "mae": overall["mae"],
                "rmse": overall["rmse"],
                "bias": overall["bias"],
                "baseline_mae_without_weather": adaptive_baseline["mae"],
                "mae_delta_vs_no_weather": overall["mae"] - adaptive_baseline["mae"],
            }
        )
        for horizon, metrics in load_horizon_metrics(experiment_id).items():
            horizon_rows.append(
                {
                    "model": "adaptive_ensemble",
                    "weather_subset": subset_name,
                    "experiment_id": experiment_id,
                    "horizon": int(horizon),
                    "rows": metrics["rows"],
                    "mae": metrics["mae"],
                    "rmse": metrics["rmse"],
                    "bias": metrics["bias"],
                }
            )

    overall_df = pd.DataFrame(overall_rows).sort_values(["model", "mae", "weather_subset"]).reset_index(drop=True)
    horizon_df = pd.DataFrame(horizon_rows).sort_values(["model", "horizon", "mae", "weather_subset"]).reset_index(
        drop=True
    )

    overall_path = RESEARCH_DIR / "weather_ablation_summary.csv"
    horizon_path = RESEARCH_DIR / "weather_ablation_by_horizon.csv"
    overall_df.to_csv(overall_path, index=False)
    horizon_df.to_csv(horizon_path, index=False)
    write_json(
        RESEARCH_DIR / "weather_ablation_summary.json",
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
    compute_importance_for_full_weather()
    run_adaptive_subset_ensembles()
    build_summaries()


if __name__ == "__main__":
    main()
