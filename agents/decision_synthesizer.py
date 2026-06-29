from __future__ import annotations

from dataclasses import dataclass

from agents.compliance_auditor import ComplianceResult
from agents.risk_scorer import RiskResult


@dataclass
class DecisionResult:
    decision: str
    report: str
    agent_messages: list[dict]


class DecisionSynthesizerAgent:
    def synthesize(
        self,
        customer: dict,
        risk: RiskResult,
        compliance: ComplianceResult,
        language: str = "English",
    ) -> DecisionResult:
        if compliance.status == "Non-Compliant" or risk.risk_probability >= 0.60:
            decision = "Rejected"
        elif risk.risk_probability >= 0.45:
            decision = "Requires Human Review"
        elif compliance.status == "Conditionally Compliant" or risk.risk_probability >= 0.25:
            decision = "Conditionally Approved"
        else:
            decision = "Approved"

        agent_messages = [
            {
                "agent": "Credit Risk Scorer",
                "message": f"Risk probability is {risk.risk_probability:.1%} using {risk.model_used}. Category: {risk.category}.",
            },
            {
                "agent": "Compliance Auditor",
                "message": f"Compliance status is {compliance.status}. Findings: {'; '.join(compliance.findings)}",
            },
            {
                "agent": "Decision Synthesizer",
                "message": f"Final decision: {decision}. Decision balances financial risk, policy compliance, and operational controls.",
            },
        ]

        report = self._arabic_report(customer, risk, compliance, decision) if language == "Arabic" else self._english_report(customer, risk, compliance, decision)
        return DecisionResult(decision, report, agent_messages)

    def _english_report(self, customer: dict, risk: RiskResult, compliance: ComplianceResult, decision: str) -> str:
        evidence = "\n".join(f"- {item.title}: {item.text} ({item.source})" for item in compliance.evidence[:4])
        conditions = "\n".join(f"- {item}" for item in compliance.conditions) or "- No additional conditions."
        findings = "\n".join(f"- {item}" for item in compliance.findings)
        factors = "\n".join(f"- {item}" for item in risk.factors)

        return f"""# FinAegis Credit Decision Report

## Final Decision
**{decision}**

## Customer Snapshot
- Age: {customer["age"]}
- Monthly salary: {customer["monthly_salary"]:,.0f}
- Monthly obligations: {customer["monthly_obligations"]:,.0f}
- Requested loan amount: {customer["loan_amount"]:,.0f}
- Debt-to-income ratio: {customer["debt_to_income"]:.1%}
- Credit score: {customer["credit_score"]}

## Risk Scoring
- Risk probability: **{risk.risk_probability:.1%}**
- Risk category: **{risk.category}**
- Model used: {risk.model_used}

Main risk factors:
{factors}

## Compliance Findings
- Status: **{compliance.status}**

{findings}

## Required Conditions
{conditions}

## Policy Evidence
{evidence}

## Explainable Rationale
The application was evaluated using a multi-criteria framework: default risk, debt burden, credit history, applicant eligibility, and policy compliance. The final recommendation is grounded in retrieved policy evidence and should be reviewed by a human credit officer before execution.
"""

    def _arabic_report(self, customer: dict, risk: RiskResult, compliance: ComplianceResult, decision: str) -> str:
        decision_ar = {
            "Approved": "موافقة",
            "Conditionally Approved": "موافقة مشروطة",
            "Rejected": "رفض",
            "Requires Human Review": "يتطلب مراجعة بشرية",
        }.get(decision, decision)
        evidence = "\n".join(f"- {item.title}: {item.text} ({item.source})" for item in compliance.evidence[:4])
        conditions = "\n".join(f"- {item}" for item in compliance.conditions) or "- لا توجد شروط إضافية."
        findings = "\n".join(f"- {item}" for item in compliance.findings)
        factors = "\n".join(f"- {item}" for item in risk.factors)

        return f"""# تقرير FinAegis للقرار الائتماني

## القرار النهائي
**{decision_ar}**

## ملخص العميل
- العمر: {customer["age"]}
- الراتب الشهري: {customer["monthly_salary"]:,.0f}
- الالتزامات الشهرية: {customer["monthly_obligations"]:,.0f}
- مبلغ القرض المطلوب: {customer["loan_amount"]:,.0f}
- نسبة عبء الدين: {customer["debt_to_income"]:.1%}
- درجة الائتمان: {customer["credit_score"]}

## تحليل المخاطر
- احتمالية التعثر: **{risk.risk_probability:.1%}**
- تصنيف المخاطر: **{risk.category}**
- النموذج المستخدم: {risk.model_used}

أبرز عوامل المخاطر:
{factors}

## نتائج الامتثال
- الحالة: **{compliance.status}**

{findings}

## الشروط المطلوبة
{conditions}

## أدلة السياسة
{evidence}

## التفسير
تم تقييم الطلب باستخدام إطار متعدد المعايير يجمع بين مخاطر التعثر، عبء الدين، التاريخ الائتماني، أهلية العميل، والامتثال للسياسات. التوصية النهائية مستندة إلى أدلة مسترجعة من سياسة البنك ويجب مراجعتها من مسؤول ائتمان بشري قبل التنفيذ.
"""
