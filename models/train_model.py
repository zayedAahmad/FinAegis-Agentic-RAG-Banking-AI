from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "sample_credit_applications.csv"
MODEL_PATH = BASE_DIR / "models" / "credit_model.pkl"

FEATURES = [
    "age",
    "monthly_salary",
    "monthly_obligations",
    "loan_amount",
    "employment_years",
    "credit_score",
    "previous_defaults",
    "existing_loans",
    "debt_to_income",
]


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    x = df[FEATURES]
    y = df["defaulted"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=160, max_depth=6, random_state=42, class_weight="balanced")
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    print(classification_report(y_test, predictions))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
