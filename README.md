# FinAegis

Agentic RAG System for Banking Compliance & Credit Intelligence.

FinAegis is a portfolio-grade prototype for explainable banking credit decisions. It combines:

- Classic credit risk scoring
- Policy-grounded compliance auditing with local retrieval
- Multi-agent decision synthesis
- Streamlit UI for credit officers
- Downloadable explainable decision reports
- Smart CSV mapping for German Credit and generic credit datasets

## Quick Start

```powershell
cd outputs\FinAegis
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python models\train_model.py
streamlit run app.py
```

If you want to test the core workflow without Streamlit:

```powershell
python demo_cli.py
```

## Architecture

```text
app.py
agents/
  risk_scorer.py
  compliance_auditor.py
  decision_synthesizer.py
rag/
  document_loader.py
  retriever.py
models/
  train_model.py
  credit_model.pkl
data/
  sample_credit_applications.csv
  sample_german_credit.csv
  sample_generic_credit.csv
  sample_policy.md
reports/
```

## Agent Workflow

1. Credit Risk Scorer Agent
   - Scores the customer's default probability.
   - Explains the main financial risk factors.

2. Compliance & Policy Auditor Agent
   - Retrieves relevant policy clauses.
   - Checks debt burden, age, credit score, employment period, and previous default rules.
   - Grounds findings in policy evidence.

3. Decision Synthesizer Agent
   - Combines risk score and compliance findings.
   - Produces one of: Approved, Conditionally Approved, Rejected, Requires Human Review.
   - Generates an Arabic or English report.

## Notes

This MVP uses local TF-IDF retrieval so it can run without API keys. The same interfaces can later be upgraded to OpenAI embeddings, ChromaDB, LangChain, LlamaIndex, or a bank-hosted LLM.

The CSV upload supports direct FinAegis fields, German Credit files, and many generic credit datasets with common columns such as age, income, salary, loan amount, credit score, debt, DTI, employment length, defaults, and loan status. Missing fields are derived conservatively for demo use and shown in the mapping notes.

## Ethical & Compliance Limitations

- This is a decision-support prototype, not an automated lending decision system.
- A human credit officer must approve final actions.
- Synthetic data and synthetic policies are included for demonstration only.
- Real deployment requires validation, bias testing, security review, model monitoring, audit logging, and regulatory approval.
