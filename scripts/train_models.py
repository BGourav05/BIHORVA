"""CLI script to run BIHORVA Phase 4 failure prediction experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_failure_model import run_failure_experiments


def main() -> None:
    """Load engineered features and execute Experiment A & B model training."""
    engineered_path = PROJECT_ROOT / "data" / "processed" / "engineered_features.parquet"
    if not engineered_path.exists():
        raise FileNotFoundError(
            f"Engineered dataset not found at '{engineered_path}'. "
            "Run Phase 3 feature engineering first."
        )

    df = pd.read_parquet(engineered_path, engine="pyarrow")
    results = run_failure_experiments(
        df=df,
        models_dir=PROJECT_ROOT / "models",
        evaluation_dir=PROJECT_ROOT / "reports" / "evaluation",
        test_size=0.20,
        random_state=42,
    )

    best = results["best_model"]
    print("BIHORVA Failure Prediction Experiments Complete")
    print(f"Train/Test split: {results['split_summary']['train_records']} / {results['split_summary']['test_records']}")
    print(
        f"Best model (selected via training CV PR-AUC): "
        f"{best['selected_experiment']} :: {best['selected_model']} "
        f"(CV PR-AUC={best['oof_cv_pr_auc']:.4f}, Test PR-AUC={best['test_pr_auc']:.4f})"
    )


if __name__ == "__main__":
    main()
