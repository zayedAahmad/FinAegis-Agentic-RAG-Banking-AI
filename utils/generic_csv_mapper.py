from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import pandas as pd

from utils.german_credit_mapper import map_german_credit_dataframe


@dataclass
class GenericMappingResult:
    customers: list[dict]
    detected: bool
    source_type: str
    confidence: float
    column_map: dict[str, str]
    notes: list[str]


REQUIRED_FIELDS = [
    "age",
    "monthly_salary",
    "monthly_obligations",
    "loan_amount",
    "employment_years",
    "credit_score",
    "previous_defaults",
    "existing_loans",
]


ALIASES = {
    "age": ["age", "applicant_age", "customer_age", "years_old"],
    "monthly_salary": [
        "monthly_salary",
        "salary",
        "income",
        "monthly_income",
        "net_income",
        "annual_income",
        "income_annum",
        "applicant_income",
    ],
    "monthly_obligations": [
        "monthly_obligations",
        "obligations",
        "monthly_debt",
        "debt",
        "debt_payment",
        "installment",
        "instalment",
        "emi",
        "monthly_installment",
        "loan_installment",
    ],
    "loan_amount": [
        "loan_amount",
        "credit_amount",
        "amount",
        "requested_amount",
        "requested_loan",
        "principal",
        "loan",
        "loan_amnt",
    ],
    "employment_years": [
        "employment_years",
        "years_employed",
        "employment_length",
        "emp_length",
        "work_experience",
        "experience",
    ],
    "credit_score": ["credit_score", "score", "fico", "cibil_score", "bureau_score", "rating"],
    "previous_defaults": [
        "previous_defaults",
        "default_history",
        "defaults",
        "delinquencies",
        "previous_default",
        "credit_history",
    ],
    "existing_loans": [
        "existing_loans",
        "open_loans",
        "current_loans",
        "num_loans",
        "existing_credits",
        "loan_count",
    ],
    "debt_to_income": ["debt_to_income", "dti", "debt_income_ratio", "debt_burden", "debt_burden_ratio"],
    "duration_months": ["duration", "duration_months", "term", "term_months", "loan_term"],
    "risk_label": ["risk", "default", "defaulted", "loan_status", "target", "class"],
}


def map_any_credit_dataframe(df: pd.DataFrame) -> GenericMappingResult:
    german = map_german_credit_dataframe(df)
    if german.detected:
        return GenericMappingResult(
            customers=german.customers,
            detected=True,
            source_type="German Credit",
            confidence=0.95,
            column_map={},
            notes=german.notes,
        )

    normalized = _normalize_dataframe(df)
    column_map = _build_column_map(normalized.columns)
    matched_required = [field for field in REQUIRED_FIELDS if field in column_map]
    has_minimum_signal = "loan_amount" in column_map or "monthly_salary" in column_map or "age" in column_map

    if len(matched_required) < 2 and not has_minimum_signal:
        return GenericMappingResult(
            customers=[],
            detected=False,
            source_type="Unknown CSV",
            confidence=0.0,
            column_map=column_map,
            notes=["CSV columns do not contain enough recognizable credit-application fields."],
        )

    customers = [_map_generic_row(row, column_map) for _, row in normalized.iterrows()]
    confidence = round(min(1.0, (len(matched_required) + (1 if "debt_to_income" in column_map else 0)) / 8), 2)
    notes = _notes_for_missing_fields(column_map)

    return GenericMappingResult(
        customers=customers,
        detected=True,
        source_type="Generic Credit CSV",
        confidence=confidence,
        column_map=column_map,
        notes=notes,
    )


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [_normalize_name(column) for column in normalized.columns]
    return normalized


def _normalize_name(value: Any) -> str:
    return str(value).strip().lower().replace("%", "pct").replace("-", "_").replace(" ", "_")


def _build_column_map(columns: pd.Index) -> dict[str, str]:
    available = list(columns)
    mapping = {}
    used = set()

    for field, aliases in ALIASES.items():
        best_column = None
        best_score = 0.0
        for column in available:
            if column in used:
                continue
            score = max(_similarity(column, alias) for alias in aliases)
            if column in aliases:
                score = 1.0
            elif any(alias in column or column in alias for alias in aliases):
                score = max(score, 0.86)
            if score > best_score:
                best_column = column
                best_score = score
        if best_column and best_score >= 0.78:
            mapping[field] = best_column
            used.add(best_column)

    return mapping


def _similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, left, right).ratio()


def _map_generic_row(row: pd.Series, column_map: dict[str, str]) -> dict:
    loan_amount = _number(_mapped_value(row, column_map, "loan_amount"), 10000)
    duration = max(_number(_mapped_value(row, column_map, "duration_months"), 36), 1)
    monthly_obligations = _number(_mapped_value(row, column_map, "monthly_obligations"), loan_amount / duration)
    monthly_salary = _salary(row, column_map, monthly_obligations)
    debt_to_income = _dti(row, column_map, monthly_obligations, monthly_salary)

    return {
        "age": int(min(max(_number(_mapped_value(row, column_map, "age"), 30), 18), 75)),
        "monthly_salary": round(max(monthly_salary, 1), 2),
        "monthly_obligations": round(max(monthly_obligations, 0), 2),
        "loan_amount": round(max(loan_amount, 0), 2),
        "employment_years": round(max(_employment_years(_mapped_value(row, column_map, "employment_years")), 0), 2),
        "credit_score": int(min(max(_credit_score(row, column_map), 300), 850)),
        "previous_defaults": int(max(_previous_defaults(row, column_map), 0)),
        "existing_loans": int(max(_number(_mapped_value(row, column_map, "existing_loans"), 1), 0)),
        "debt_to_income": round(min(max(debt_to_income, 0), 1.5), 4),
    }


def _mapped_value(row: pd.Series, column_map: dict[str, str], field: str):
    column = column_map.get(field)
    if not column or column not in row or pd.isna(row[column]):
        return None
    return row[column]


def _number(value, default: float) -> float:
    if value is None or pd.isna(value):
        return float(default)
    if isinstance(value, str):
        cleaned = value.lower().replace(",", "").replace("$", "").replace("%", "").strip()
        if cleaned in {"", "nan", "none", "unknown"}:
            return float(default)
        try:
            return float(cleaned)
        except ValueError:
            return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _salary(row: pd.Series, column_map: dict[str, str], monthly_obligations: float) -> float:
    salary = _number(_mapped_value(row, column_map, "monthly_salary"), 0)
    salary_column = column_map.get("monthly_salary", "")
    if salary_column and any(token in salary_column for token in ["annual", "annum", "yearly"]):
        salary = salary / 12
    if salary <= 0:
        salary = max(monthly_obligations / 0.35, 900)
    return salary


def _dti(row: pd.Series, column_map: dict[str, str], monthly_obligations: float, monthly_salary: float) -> float:
    dti = _number(_mapped_value(row, column_map, "debt_to_income"), -1)
    if dti > 1.5:
        dti = dti / 100
    if dti >= 0:
        return dti
    return monthly_obligations / monthly_salary if monthly_salary else 1.0


def _employment_years(value) -> float:
    if value is None or pd.isna(value):
        return 3.0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if "<" in lowered or "less" in lowered:
            return 0.5
        if "10" in lowered:
            return 10.0
        digits = "".join(char if char.isdigit() or char == "." else " " for char in lowered).split()
        if digits:
            return float(digits[0])
        if lowered in {"unemployed", "none"}:
            return 0.0
    return _number(value, 3.0)


def _credit_score(row: pd.Series, column_map: dict[str, str]) -> float:
    score = _number(_mapped_value(row, column_map, "credit_score"), 680)
    if score <= 1:
        score = 300 + score * 550
    elif score <= 100:
        score = 300 + (score / 100) * 550

    risk_value = str(_mapped_value(row, column_map, "risk_label") or "").strip().lower()
    if risk_value in {"bad", "default", "charged off", "0", "2", "yes", "true"}:
        score -= 80
    elif risk_value in {"good", "paid", "fully paid", "1", "no", "false"}:
        score += 20
    return score


def _previous_defaults(row: pd.Series, column_map: dict[str, str]) -> int:
    value = _mapped_value(row, column_map, "previous_defaults")
    if value is None or pd.isna(value):
        risk_value = str(_mapped_value(row, column_map, "risk_label") or "").strip().lower()
        return 1 if risk_value in {"bad", "default", "charged off", "2", "yes", "true"} else 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"bad", "default", "critical", "delay", "yes", "true"}:
            return 1
        if lowered in {"good", "none", "no", "false"}:
            return 0
    return int(_number(value, 0))


def _notes_for_missing_fields(column_map: dict[str, str]) -> list[str]:
    notes = []
    for field in REQUIRED_FIELDS:
        if field not in column_map:
            notes.append(f"Missing `{field}` column: FinAegis derived a conservative demo value.")
    if "debt_to_income" not in column_map:
        notes.append("Debt-to-income ratio was calculated from obligations and salary.")
    return notes or ["All core FinAegis fields were mapped directly from the CSV."]
