from __future__ import annotations

from dataclasses import dataclass

from rag.retriever import PolicyRetriever, RetrievedClause


@dataclass
class ComplianceResult:
    status: str
    findings: list[str]
    conditions: list[str]
    evidence: list[RetrievedClause]


class ComplianceAuditorAgent:
    def __init__(self, policy_text: str, policy_source: str):
        self.retriever = PolicyRetriever(policy_text, source=policy_source)

    def audit(self, customer: dict) -> ComplianceResult:
        queries = [
            "maximum debt burden debt to income installment ratio",
            "minimum age guarantor young applicant",
            "minimum credit score rejection",
            "previous default policy",
            "employment years salary transfer",
        ]
        evidence = self.retriever.retrieve_many(queries, top_k=2)

        findings = []
        conditions = []
        hard_violations = []

        if customer["debt_to_income"] > 0.40:
            findings.append("Debt burden exceeds the 40% policy threshold.")
            conditions.append("Reduce installment amount or extend tenor until debt burden is at or below 40%.")

        if customer["age"] < 25:
            findings.append("Applicant is below 25 years old.")
            conditions.append("Require an eligible guarantor.")

        if customer["credit_score"] < 580:
            findings.append("Credit score is below the minimum acceptable score.")
            hard_violations.append("Reject unless exceptional approval is documented.")
        elif customer["credit_score"] < 650:
            findings.append("Credit score is within enhanced-review range.")
            conditions.append("Require senior credit officer review.")

        if customer["previous_defaults"] > 0:
            findings.append("Previous default history detected.")
            hard_violations.append("Application requires rejection or exceptional committee approval.")

        if customer["employment_years"] < 1:
            findings.append("Employment period is shorter than one year.")
            conditions.append("Require salary transfer and guarantor.")

        if hard_violations:
            status = "Non-Compliant"
        elif conditions:
            status = "Conditionally Compliant"
        else:
            status = "Compliant"

        if not findings:
            findings = ["No explicit policy blockers detected from the configured rules."]

        return ComplianceResult(status, findings, conditions, evidence)
