import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import summarize_metrics
from src.models.ensemble import combine_prediction_files
from src.utils.artifacts import init_experiment_dir, write_metrics, write_predictions


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(
            "Usage: ../env/bin/python scripts/run_ensemble.py <experiment_id> <mean|median|weighted|adaptive|adaptive_horizon> <predictions...>"
        )

    os.chdir(ROOT)
    experiment_id = sys.argv[1]
    method = sys.argv[2]
    prediction_paths = [Path(arg).resolve() for arg in sys.argv[3:]]

    combined = combine_prediction_files(prediction_paths, method=method)
    experiment_dir = init_experiment_dir(experiment_id)
    write_predictions(experiment_dir / "predictions.csv", combined)
    metrics = summarize_metrics(combined, task_kind="regression")
    write_metrics(experiment_dir / "metrics.json", metrics)
    print({"experiment_dir": str(experiment_dir), "rows": len(combined), "metrics": metrics})


if __name__ == "__main__":
    main()
