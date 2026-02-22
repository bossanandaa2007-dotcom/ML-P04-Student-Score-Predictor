# student-score-predictor

A beginner-friendly machine learning project that predicts a student's final score based on study hours, attendance, and previous score.

## Project Structure

```text
student-score-predictor/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── student_scores.csv
├── models/
│   └── student_score_model.joblib
├── outputs/
│   ├── metrics.txt
│   └── predictions.csv
└── src/
    ├── generate_data.py
    ├── train.py
    └── predict.py
```

## How to Run

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py
```

## Example CLI Run

```text
Enter hours studied (0 to 10): 6.5
Enter attendance percent (50 to 100): 88
Enter previous score (35 to 100): 74
Predicted final score: 78.42
Prediction saved to outputs/predictions.csv
```
