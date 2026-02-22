"""Load trained model, take user input, and save predictions."""

from pathlib import Path

import joblib
import pandas as pd


# Project-level paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_score_model.joblib"
PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "predictions.csv"


def prompt_float(label: str, min_value: float, max_value: float) -> float:
    """Prompt user until a valid float in range is entered."""
    while True:
        raw = input(f"{label} ({min_value} to {max_value}): ").strip()

        try:
            value = float(raw)
        except ValueError:
            print("Invalid input. Please enter a number.")
            continue

        if value < min_value or value > max_value:
            print(f"Please enter a value between {min_value} and {max_value}.")
            continue

        return value


def append_prediction(row: dict, csv_path: Path) -> None:
    """Append prediction record to outputs/predictions.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    row_df = pd.DataFrame([row])
    has_data = csv_path.exists() and csv_path.stat().st_size > 0

    if has_data:
        row_df.to_csv(csv_path, mode="a", index=False, header=False)
    else:
        row_df.to_csv(csv_path, index=False)


def main() -> None:
    """Collect inputs, predict final score, and save the result."""
    if not MODEL_PATH.exists():
        print("Model file not found. Run 'python src/train.py' first.")
        return

    model = joblib.load(MODEL_PATH)

    hours_studied = prompt_float("Enter hours studied", 0.0, 10.0)
    attendance_percent = prompt_float("Enter attendance percent", 50.0, 100.0)
    previous_score = prompt_float("Enter previous score", 35.0, 100.0)

    input_df = pd.DataFrame(
        [
            {
                "hours_studied": hours_studied,
                "attendance_percent": attendance_percent,
                "previous_score": previous_score,
            }
        ]
    )

    predicted_score = float(model.predict(input_df)[0])

    print(f"Predicted final score: {predicted_score:.2f}")

    append_prediction(
        {
            "hours_studied": round(hours_studied, 2),
            "attendance_percent": round(attendance_percent, 2),
            "previous_score": round(previous_score, 2),
            "predicted_final_score": round(predicted_score, 2),
        },
        PREDICTIONS_PATH,
    )

    print(f"Prediction saved to {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
