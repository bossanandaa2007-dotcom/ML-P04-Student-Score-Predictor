"""Generate mock student score data for regression training."""

from pathlib import Path

import numpy as np
import pandas as pd


# Project-level paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "student_scores.csv"


def generate_student_data(n_rows: int = 300, random_seed: int = 42) -> pd.DataFrame:
    """Create realistic mock student data with a noisy final score formula."""
    rng = np.random.default_rng(random_seed)

    hours_studied = rng.uniform(0.0, 10.0, n_rows)
    attendance_percent = rng.uniform(50.0, 100.0, n_rows)
    previous_score = rng.uniform(35.0, 100.0, n_rows)

    # Weighted relationship + noise so the target correlates with features.
    noise = rng.normal(0.0, 5.0, n_rows)
    final_score = (
        2.2 * hours_studied
        + 0.35 * attendance_percent
        + 0.45 * previous_score
        - 20.0
        + noise
    )
    final_score = np.clip(final_score, 0.0, 100.0)

    df = pd.DataFrame(
        {
            "hours_studied": hours_studied,
            "attendance_percent": attendance_percent,
            "previous_score": previous_score,
            "final_score": final_score,
        }
    )

    return df.round(2)


def ensure_dataset_exists(csv_path: Path = DATA_PATH, n_rows: int = 300) -> Path:
    """Generate CSV when missing or empty."""
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return csv_path

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_student_data(n_rows=n_rows)
    dataset.to_csv(csv_path, index=False)
    print(f"Generated dataset at: {csv_path}")
    return csv_path


if __name__ == "__main__":
    path = ensure_dataset_exists()
    print(f"Dataset is ready: {path}")
