from __future__ import annotations

from pathlib import Path

from src.utils.io import read_json


def load_experiment_config(path: Path) -> dict:
    config = read_json(path)
    config["config_path"] = str(path)
    return config
