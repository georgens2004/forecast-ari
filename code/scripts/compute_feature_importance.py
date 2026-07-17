import sys
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load import load_canonical_dataset
from src.evaluation.splits import build_time_masks
from src.experiments.config import load_experiment_config
from src.features.builder import build_feature_table
from src.models.registry import get_model_class
from src.utils.io import write_json
from src.utils.paths import RESEARCH_DIR


def infer_feature_family(name: str) -> str:
    if "temperature" in name or "humidity" in name or "pressure" in name:
        return "weather"
    if "national_target" in name or "share_of_national_target" in name:
        return "aggregate"
    if "week_" in name or name in {"month", "year_num", "season_progress"}:
        return "calendar"
    if "_lag_" in name or "_roll_" in name or "_growth_" in name:
        return "lag"
    return "other"


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: ../env/bin/python scripts/compute_feature_importance.py <config.json>")

    config_path = Path(sys.argv[1]).resolve()
    config = load_experiment_config(config_path)
    if config["model"]["name"] not in {"ridge", "hist_gbrt"}:
        raise SystemExit("Feature importance is currently supported for ridge and hist_gbrt experiments only.")

    dataset_path = Path(config["dataset"]["path"])
    data = load_canonical_dataset(dataset_path)
    feature_table, feature_columns = build_feature_table(data, config)
    train_mask, eval_mask = build_time_masks(feature_table, config["split"])

    model_cls = get_model_class(config["model"]["name"])
    rows: list[dict] = []
    target_col = config["dataset"]["target_column"]
    base_feature_columns = feature_columns + config.get("extra_feature_columns", [])

    for horizon in config["task"]["horizons"]:
        target_name = f"target_t_plus_{horizon}"
        working = feature_table[feature_table[target_name].notna()].copy()
        train_rows = working[train_mask.loc[working.index]]
        eval_rows = working[eval_mask.loc[working.index]]
        if train_rows.empty or eval_rows.empty:
            continue

        X_train = train_rows[base_feature_columns]
        y_train = train_rows[target_name]
        X_eval = eval_rows[base_feature_columns]
        y_eval = eval_rows[target_name]

        model = model_cls(config["model"]).fit(X_train, y_train)
        if not hasattr(model, "pipeline") or model.pipeline is None:
            continue

        importance = permutation_importance(
            model.pipeline,
            X_eval,
            y_eval,
            n_repeats=10,
            random_state=42,
            scoring="neg_mean_absolute_error",
        )
        for feature_name, mean_value, std_value in zip(
            X_eval.columns,
            importance.importances_mean,
            importance.importances_std,
            strict=True,
        ):
            rows.append(
                {
                    "horizon": horizon,
                    "feature": feature_name,
                    "family": infer_feature_family(feature_name),
                    "importance_mean": float(mean_value),
                    "importance_std": float(std_value),
                }
            )

    if not rows:
        raise SystemExit("No feature importance rows were produced.")

    importance_df = pd.DataFrame(rows).sort_values(["horizon", "importance_mean"], ascending=[True, False])
    experiment_dir = RESEARCH_DIR / config["experiment_id"]
    experiment_dir.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(experiment_dir / "feature_importance.csv", index=False)

    family_summary = (
        importance_df.groupby(["horizon", "family"], as_index=False)["importance_mean"]
        .sum()
        .sort_values(["horizon", "importance_mean"], ascending=[True, False])
    )
    family_summary.to_csv(experiment_dir / "feature_importance_by_family.csv", index=False)
    write_json(
        experiment_dir / "feature_importance_summary.json",
        {
            "experiment_id": config["experiment_id"],
            "top_features_overall": importance_df.head(20).to_dict("records"),
            "family_summary": family_summary.to_dict("records"),
            "target_column": target_col,
        },
    )
    print(
        {
            "experiment_id": config["experiment_id"],
            "feature_importance_csv": str(experiment_dir / "feature_importance.csv"),
            "family_summary_csv": str(experiment_dir / "feature_importance_by_family.csv"),
        }
    )


if __name__ == "__main__":
    main()
