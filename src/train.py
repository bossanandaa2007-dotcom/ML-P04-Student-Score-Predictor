"""Train a student score prediction model and save evaluation outputs."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from generate_data import ensure_dataset_exists


# Project-level paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "student_scores.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "student_score_model.joblib"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.txt"


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load dataset from CSV with a simple safety check."""
    df = pd.read_csv(csv_path)
    required_columns = {
        "hours_studied",
        "attendance_percent",
        "previous_score",
        "final_score",
    }

    if not required_columns.issubset(df.columns):
        missing = required_columns - set(df.columns)
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    return df


def build_pipeline() -> Pipeline:
    """Create preprocessing + model pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )


def write_metrics(metrics_path: Path, mae: float, rmse: float, r2: float) -> None:
    """Persist model evaluation metrics in a readable text file."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Student Score Predictor Metrics",
        "=" * 32,
        f"MAE:  {mae:.4f}",
        f"RMSE: {rmse:.4f}",
        f"R2:   {r2:.4f}",
    ]
    metrics_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_evaluate() -> None:
    """Run end-to-end training workflow."""
    csv_path = ensure_dataset_exists(DATA_PATH)
    df = load_dataset(csv_path)

    feature_columns = ["hours_studied", "attendance_percent", "previous_score"]
    target_column = "final_score"

    X = df[feature_columns]
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    write_metrics(METRICS_PATH, mae, rmse, r2)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {METRICS_PATH}")
    print(f"MAE={mae:.4f} | RMSE={rmse:.4f} | R2={r2:.4f}")


if __name__ == "__main__":
    train_and_evaluate()
