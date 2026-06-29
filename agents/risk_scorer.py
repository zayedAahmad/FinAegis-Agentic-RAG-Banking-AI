from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd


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


@dataclass
class RiskResult:
    risk_probability: float
    category: str
    factors: list[str]
    model_used: str


class CreditRiskScorerAgent:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.model = None
        if model_path.exists():
            self.model = joblib.load(model_path)

    def score(self, customer: dict) -> RiskResult:
        factors = self._risk_factors(customer)

        if self.model is not None:
            row = pd.DataFrame([[float(customer.get(feature, 0)) for feature in FEATURES]], columns=FEATURES)
            probability = float(self.model.predict_proba(row)[0][1])
            model_used = "RandomForestClassifier"
        else:
            probability = self._heuristic_probability(customer)
            model_used = "Heuristic fallback"

        category = "Low" if probability < 0.20 else "Medium" if probability < 0.45 else "High"
        return RiskResult(probability, category, factors, model_used)

    def _risk_factors(self, customer: dict) -> list[str]:
        factors = []
        if customer["debt_to_income"] > 0.40:
            factors.append("Debt-to-income ratio exceeds 40%.")
        if customer["credit_score"] < 620:
            factors.append("Credit score is below preferred lending threshold.")
        if customer["previous_defaults"] > 0:
            factors.append("Customer has previous default history.")
        if customer["employment_years"] < 1:
            factors.append("Employment history is shorter than one year.")
        if customer["loan_amount"] > customer["monthly_salary"] * 12:
            factors.append("Requested loan is high relative to annual income.")
        return factors or ["No major financial risk flags detected."]

    def _heuristic_probability(self, customer: dict) -> float:
        score = 0.08
        score += max(0, customer["debt_to_income"] - 0.25) * 0.85
        score += max(0, 680 - customer["credit_score"]) / 1000
        score += min(customer["previous_defaults"] * 0.18, 0.45)
        score += 0.08 if customer["employment_years"] < 1 else 0
        score += 0.05 if customer["age"] < 23 else 0
        return min(max(score, 0.02), 0.95)
