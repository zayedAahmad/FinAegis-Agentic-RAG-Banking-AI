from __future__ import annotations

from pathlib import Path

from agents.compliance_auditor import ComplianceAuditorAgent
from agents.decision_synthesizer import DecisionSynthesizerAgent
from agents.risk_scorer import CreditRiskScorerAgent


BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    customer = {
        "age": 24,
        "monthly_salary": 2200,
        "monthly_obligations": 650,
        "loan_amount": 18000,
        "employment_years": 3.0,
        "credit_score": 690,
        "previous_defaults": 0,
        "existing_loans": 1,
        "debt_to_income": 650 / 2200,
    }

    policy_text = (BASE_DIR / "data" / "sample_policy.md").read_text(encoding="utf-8")
    risk = CreditRiskScorerAgent(BASE_DIR / "models" / "credit_model.pkl").score(customer)
    compliance = ComplianceAuditorAgent(policy_text, "sample_policy.md").audit(customer)
    decision = DecisionSynthesizerAgent().synthesize(customer, risk, compliance, language="Arabic")

    print(decision.report)


if __name__ == "__main__":
    main()
