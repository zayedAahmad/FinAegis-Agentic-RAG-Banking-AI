from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class MappingResult:
    customers: list[dict]
    detected: bool
    notes: list[str]


UCI_COLUMNS = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_status",
    "installment_rate",
    "personal_status",
    "other_debtors",
    "residence_since",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "people_liable",
    "telephone",
    "foreign_worker",
    "risk",
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [str(col).strip().lower().replace(" ", "_") for col in normalized.columns]
    return normalized


def maybe_apply_uci_headers(df: pd.DataFrame) -> pd.DataFrame:
    if len(df.columns) == 21 and not {"age", "credit_amount"}.intersection(set(normalize_columns(df).columns)):
        renamed = df.copy()
        renamed.columns = UCI_COLUMNS
        return renamed
    return normalize_columns(df)


def map_german_credit_dataframe(df: pd.DataFrame) -> MappingResult:
    normalized = maybe_apply_uci_headers(df)
    columns = set(normalized.columns)
    detected = bool(
        {"age", "credit_amount"}.issubset(columns)
        or {"duration", "amount"}.issubset(columns)
        or {"duration_months", "credit_amount", "checking_status"}.issubset(columns)
    )

    if not detected:
        return MappingResult([], False, ["Uploaded CSV was not recognized as a German Credit-style dataset."])

    customers = []
    for _, row in normalized.iterrows():
        customers.append(_map_row(row))

    notes = [
        "German Credit does not include explicit monthly salary or obligations.",
        "FinAegis derives salary, obligations, and credit score from available credit attributes for demo scoring.",
    ]
    return MappingResult(customers, True, notes)


def _map_row(row: pd.Series) -> dict:
    age = int(_value(row, ["age"], 30))
    loan_amount = float(_value(row, ["credit_amount", "amount"], 10000))
    duration = float(_value(row, ["duration", "duration_months"], 24))
    installment_rate = float(_value(row, ["installment_rate"], 3))
    existing_loans = int(_value(row, ["existing_credits", "existing_loans"], 1))

    employment_years = _employment_years(str(_value(row, ["employment_status", "employment"], "")))
    monthly_obligations = max(loan_amount / max(duration, 1), 100)
    monthly_salary = max(monthly_obligations / max(installment_rate / 10, 0.15), 900)
    previous_defaults = _previous_defaults(str(_value(row, ["credit_history"], "")))
    credit_score = _credit_score(row, previous_defaults)
    debt_to_income = monthly_obligations / monthly_salary if monthly_salary else 1.0

    return {
        "age": age,
        "monthly_salary": round(monthly_salary, 2),
        "monthly_obligations": round(monthly_obligations, 2),
        "loan_amount": round(loan_amount, 2),
        "employment_years": employment_years,
        "credit_score": credit_score,
        "previous_defaults": previous_defaults,
        "existing_loans": existing_loans,
        "debt_to_income": round(debt_to_income, 4),
    }


def _value(row: pd.Series, names: list[str], default):
    for name in names:
        if name in row and pd.notna(row[name]):
            return row[name]
    return default


def _employment_years(code: str) -> float:
    code = code.strip().lower()
    if code in {"a71", "unemployed"}:
        return 0.0
    if code in {"a72", "<1", "less_than_1"}:
        return 0.5
    if code in {"a73", "1<=x<4", "1_to_4"}:
        return 2.0
    if code in {"a74", "4<=x<7", "4_to_7"}:
        return 5.0
    if code in {"a75", ">=7", "7+"}:
        return 8.0
    return 3.0


def _previous_defaults(credit_history: str) -> int:
    code = credit_history.strip().lower()
    return 1 if code in {"a30", "a31", "critical", "delay"} else 0


def _credit_score(row: pd.Series, previous_defaults: int) -> int:
    score = 700
    checking = str(_value(row, ["checking_status", "checking_account"], "")).lower()
    savings = str(_value(row, ["savings_status", "saving_accounts", "savings"], "")).lower()
    risk = str(_value(row, ["risk"], "")).lower()

    if checking in {"a11", "little", "none"}:
        score -= 45
    if checking in {"a14", "rich"}:
        score += 25
    if savings in {"a61", "little", "none"}:
        score -= 30
    if savings in {"a64", "a65", "rich"}:
        score += 25
    if previous_defaults:
        score -= 90
    if risk in {"bad", "2"}:
        score -= 80
    if risk in {"good", "1"}:
        score += 20
    return int(min(max(score, 300), 850))
