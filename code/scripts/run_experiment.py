import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.config import load_experiment_config
from src.experiments.runner import run_experiment


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: ./env/bin/python scripts/run_experiment.py <config.json>")
    config_path = Path(sys.argv[1]).resolve()
    result = run_experiment(load_experiment_config(config_path))
    print(result)


if __name__ == "__main__":
    main()
