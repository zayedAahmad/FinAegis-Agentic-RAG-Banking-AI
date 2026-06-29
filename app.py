from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from agents.compliance_auditor import ComplianceAuditorAgent
from agents.decision_synthesizer import DecisionSynthesizerAgent
from agents.risk_scorer import CreditRiskScorerAgent
from rag.document_loader import load_policy_text
from utils.generic_csv_mapper import map_any_credit_dataframe


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"


st.set_page_config(
    page_title="FinAegis",
    page_icon="",
    layout="wide",
)


def customer_form() -> dict:
    with st.sidebar:
        st.title("FinAegis")
        st.caption("Agentic RAG for banking credit intelligence")

        language = st.radio("Report language", ["English", "Arabic"], horizontal=True)

        st.divider()
        st.subheader("Customer Profile")
        age = st.number_input("Age", min_value=18, max_value=75, value=28)
        monthly_salary = st.number_input("Monthly salary", min_value=0, value=2200, step=100)
        monthly_obligations = st.number_input("Monthly obligations", min_value=0, value=650, step=50)
        loan_amount = st.number_input("Requested loan amount", min_value=500, value=18000, step=500)
        employment_years = st.number_input("Employment years", min_value=0.0, max_value=40.0, value=3.0, step=0.5)
        credit_score = st.number_input("Credit score", min_value=300, max_value=850, value=690)
        previous_defaults = st.number_input("Previous defaults", min_value=0, max_value=10, value=0)
        existing_loans = st.number_input("Existing loans", min_value=0, max_value=10, value=1)

        dti = monthly_obligations / monthly_salary if monthly_salary else 1.0

        return {
            "language": language,
            "age": age,
            "monthly_salary": monthly_salary,
            "monthly_obligations": monthly_obligations,
            "loan_amount": loan_amount,
            "employment_years": employment_years,
            "credit_score": credit_score,
            "previous_defaults": previous_defaults,
            "existing_loans": existing_loans,
            "debt_to_income": dti,
        }


def save_report(report: str) -> Path:
    REPORTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = REPORTS_DIR / f"finaegis_report_{stamp}.md"
    path.write_text(report, encoding="utf-8")
    return path


def choose_customer_from_batch(batch_upload, manual_customer: dict) -> dict:
    if not batch_upload:
        return manual_customer

    st.subheader("Batch Preview")
    batch_df = read_uploaded_table(batch_upload)
    st.dataframe(batch_df.head(20), use_container_width=True)

    mapping = map_any_credit_dataframe(batch_df)
    if not mapping.detected:
        st.warning(mapping.notes[0])
        return manual_customer

    st.success(f"{mapping.source_type} detected. {len(mapping.customers)} rows are ready for analysis.")
    st.progress(mapping.confidence, text=f"Column mapping confidence: {mapping.confidence:.0%}")
    for note in mapping.notes:
        st.caption(note)

    selected_index = st.number_input(
        "CSV row to analyze",
        min_value=0,
        max_value=max(len(mapping.customers) - 1, 0),
        value=0,
        step=1,
    )
    selected_customer = mapping.customers[int(selected_index)]

    if mapping.column_map:
        with st.expander("Detected column mapping"):
            st.json(mapping.column_map)

    with st.expander("Mapped customer profile", expanded=True):
        st.json(selected_customer)

    selected_customer["language"] = manual_customer["language"]
    return selected_customer


def read_uploaded_table(uploaded_file) -> pd.DataFrame:
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, sep=None, engine="python")
        normalized_columns = {str(column).strip().lower().replace(" ", "_") for column in df.columns}
        if len(df.columns) == 21 and not {"age", "credit_amount", "credit amount"}.intersection(normalized_columns):
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, sep=r"\s+", header=None, engine="python")
        if len(df.columns) > 1:
            return df
    except Exception:
        pass

    uploaded_file.seek(0)
    return pd.read_csv(uploaded_file, sep=r"\s+", header=None, engine="python")


def main() -> None:
    manual_customer = customer_form()

    st.title("FinAegis Credit Intelligence Console")
    st.write("Explainable loan analysis powered by risk scoring, policy retrieval, and agentic decision synthesis.")

    policy_upload = st.file_uploader("Upload bank credit policy PDF or TXT/MD", type=["pdf", "txt", "md"])
    batch_upload = st.file_uploader("Optional credit CSV or batch data", type=["csv", "txt", "data"])

    sample_policy_path = DATA_DIR / "sample_policy.md"
    if policy_upload:
        policy_text = load_policy_text(policy_upload)
        policy_source = policy_upload.name
    else:
        policy_text = sample_policy_path.read_text(encoding="utf-8")
        policy_source = "sample_policy.md"

    analyze = st.button("Analyze Credit Application", type="primary", use_container_width=True)

    customer = choose_customer_from_batch(batch_upload, manual_customer)

    if not analyze:
        st.info("Enter customer data, optionally upload a policy document, then run the analysis.")
        return

    risk_agent = CreditRiskScorerAgent(BASE_DIR / "models" / "credit_model.pkl")
    compliance_agent = ComplianceAuditorAgent(policy_text, policy_source=policy_source)
    decision_agent = DecisionSynthesizerAgent()

    with st.status("Agents are analyzing the application...", expanded=True) as status:
        risk_result = risk_agent.score(customer)
        st.write(f"Risk Scorer Agent: default probability is {risk_result.risk_probability:.1%}.")

        compliance_result = compliance_agent.audit(customer)
        st.write(f"Compliance Auditor Agent: {compliance_result.status}.")

        decision_result = decision_agent.synthesize(customer, risk_result, compliance_result, language=customer["language"])
        st.write(f"Decision Synthesizer Agent: {decision_result.decision}.")
        status.update(label="Analysis complete", state="complete")

    c1, c2, c3 = st.columns(3)
    c1.metric("Risk Probability", f"{risk_result.risk_probability:.1%}", risk_result.category)
    c2.metric("Compliance", compliance_result.status)
    c3.metric("Decision", decision_result.decision)

    st.subheader("Agent Conversation")
    for message in decision_result.agent_messages:
        with st.chat_message(message["agent"]):
            st.write(message["message"])

    st.subheader("Policy Evidence")
    for item in compliance_result.evidence:
        st.markdown(f"**{item.title}**")
        st.caption(f"Source: {item.source}")
        st.write(item.text)

    st.subheader("Final Report")
    st.markdown(decision_result.report)
    report_path = save_report(decision_result.report)
    st.download_button(
        "Download report",
        data=decision_result.report,
        file_name=report_path.name,
        mime="text/markdown",
    )


if __name__ == "__main__":
    main()
