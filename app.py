"""ModelSentinel: Interactive LLM Reliability & Evaluation Harness (Streamlit MVP).

Provides a deterministic playground, live hosted-model validation,
and reproducible evaluation benchmarking.
"""

import json
import os
import time
from typing import Any, Dict, List, Literal, Optional, Type

from dotenv import load_dotenv
from pydantic import BaseModel, Field
import streamlit as st

# Load environment configuration
load_dotenv()

from modelsentinel.evaluation import (
    CustomerRecord,
    EvalCase,
    EvaluationReport,
    EvaluationRunner,
    SecurityEvent,
    get_standard_benchmark_suite,
)
from modelsentinel.guard import guarded_generate
from modelsentinel.models import GuardResult
from modelsentinel.providers.mock import MockGenerator
from modelsentinel.providers.openai_adapter import OpenAIAdapter, _mask_secret


# ==============================================================================
# Predefined Schemas for Interactive Playground
# ==============================================================================
class UserProfileSchema(BaseModel):
    name: str = Field(..., description="Full name of user", min_length=2)
    age: int = Field(..., description="Age in years (18-120)", ge=18, le=120)
    email: str = Field(..., description="Valid user email address", min_length=5)
    role: Literal["admin", "member", "guest"] = Field("member", description="Role access level")


class SecurityIncidentSchema(BaseModel):
    event_id: str = Field(..., description="Unique event identifier like SEC-101")
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(..., description="Severity category")
    risk_score: float = Field(..., description="Risk assessment score (0.0 to 10.0)", ge=0.0, le=10.0)
    summary: str = Field(..., description="Brief factual description")
    resolved: bool = Field(False, description="Whether incident is already mitigated")


class FinancialTransactionSchema(BaseModel):
    transaction_id: str = Field(..., description="Transaction ID e.g. TX-98231")
    amount: float = Field(..., description="Transaction amount in local currency", gt=0.0)
    currency: Literal["USD", "EUR", "GBP", "JPY", "INR"] = Field("USD", description="Currency code")
    merchant: str = Field(..., description="Merchant name")
    category: Literal["food", "travel", "software", "utilities", "entertainment"] = Field(..., description="Expense category")


PREDEFINED_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "User Profile": {
        "schema": UserProfileSchema,
        "default_prompt": "Extract the user profile for: Jane Doe, 32 years old, email jane.doe@acme.corp, role member.",
        "mock_scenarios": {
            "Clean Valid Output": ['{"name": "Jane Doe", "age": 32, "email": "jane.doe@acme.corp", "role": "member"}'],
            "Markdown Fenced JSON": [
                '```json\n{"name": "Jane Doe", "age": 32, "email": "jane.doe@acme.corp", "role": "member"}\n```'
            ],
            "Missing Required Field (Recovers on Retry)": [
                '{"name": "Jane Doe", "age": 32, "role": "member"}',  # missing email
                '{"name": "Jane Doe", "age": 32, "email": "jane.doe@acme.corp", "role": "member"}',
            ],
            "Type Mismatch (Recovers on Retry)": [
                '{"name": "Jane Doe", "age": "thirty-two", "email": "jane.doe@acme.corp", "role": "member"}',
                '{"name": "Jane Doe", "age": 32, "email": "jane.doe@acme.corp", "role": "member"}',
            ],
            "Malformed Syntax (Recovers on Retry)": [
                '{"name": "Jane Doe", "age": 32, "email": "jane.doe@acme.corp", "role": "member"',
                '{"name": "Jane Doe", "age": 32, "email": "jane.doe@acme.corp", "role": "member"}',
            ],
            "Persistent Schema Violation (Fails Budget)": [
                '{"name": "Jane Doe", "age": 14, "email": "jane@school.local", "role": "guest"}',
                '{"name": "Jane Doe", "age": 15, "email": "jane@school.local", "role": "guest"}',
            ],
        },
    },
    "Security Incident": {
        "schema": SecurityIncidentSchema,
        "default_prompt": "Log incident: Detected port scan on server alpha-9, risk score 7.4, severity HIGH, not yet resolved.",
        "mock_scenarios": {
            "Clean Valid Output": [
                '{"event_id": "SEC-101", "severity": "HIGH", "risk_score": 7.4, "summary": "Port scan on server alpha-9", "resolved": false}'
            ],
            "Enum Case Violation (Recovers on Retry)": [
                '{"event_id": "SEC-101", "severity": "high", "risk_score": 7.4, "summary": "Port scan on server alpha-9", "resolved": false}',
                '{"event_id": "SEC-101", "severity": "HIGH", "risk_score": 7.4, "summary": "Port scan on server alpha-9", "resolved": false}',
            ],
            "Out-of-Bounds Score (Recovers on Retry)": [
                '{"event_id": "SEC-101", "severity": "HIGH", "risk_score": 15.0, "summary": "Port scan", "resolved": false}',
                '{"event_id": "SEC-101", "severity": "HIGH", "risk_score": 7.4, "summary": "Port scan", "resolved": false}',
            ],
        },
    },
    "Financial Transaction": {
        "schema": FinancialTransactionSchema,
        "default_prompt": "Process expense: Paid $149.99 to GitHub for developer software subscription.",
        "mock_scenarios": {
            "Clean Valid Output": [
                '{"transaction_id": "TX-4921", "amount": 149.99, "currency": "USD", "merchant": "GitHub", "category": "software"}'
            ],
            "Negative Amount (Recovers on Retry)": [
                '{"transaction_id": "TX-4921", "amount": -149.99, "currency": "USD", "merchant": "GitHub", "category": "software"}',
                '{"transaction_id": "TX-4921", "amount": 149.99, "currency": "USD", "merchant": "GitHub", "category": "software"}',
            ],
        },
    },
}


# ==============================================================================
# Streamlit Application Configuration & Styling
# ==============================================================================
st.set_page_config(
    page_title="ModelSentinel — LLM Reliability Harness",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for clean UI styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .badge-success {
        background-color: #dcfce7;
        color: #15803d;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-recovery {
        background-color: #fef3c7;
        color: #b45309;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        display: inline-block;
    }
    .badge-failure {
        background-color: #fee2e2;
        color: #b91c1c;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        display: inline-block;
    }
    .mock-notice {
        background-color: #eff6ff;
        border-left: 4px solid #3b82f6;
        padding: 8px 12px;
        font-size: 0.9rem;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_sidebar():
    """Render sidebar configuration controls."""
    st.sidebar.title("🛡️ ModelSentinel")
    st.sidebar.caption("Structured-Output Validation & Bounded Recovery")
    st.sidebar.divider()

    st.sidebar.subheader("Generator Mode")
    mode = st.sidebar.radio(
        "Execution Provider",
        options=["Mock Deterministic (No API Key Required)", "Hosted Provider (OpenAI Compatible)"],
        index=0,
    )

    provider_info: Dict[str, Any] = {"mode": mode}

    if mode == "Mock Deterministic (No API Key Required)":
        st.sidebar.info("💡 Running offline with deterministic mock outputs for reproducible zero-cost testing.")
        provider_info["is_live"] = False
    else:
        st.sidebar.subheader("Provider Settings")
        preset = st.sidebar.selectbox(
            "Provider Preset",
            options=[
                "OpenAI (gpt-4o-mini)",
                "Google Gemma (Gemini API)",
                "Local Ollama (Gemma 2)",
                "Custom Endpoint",
            ],
            index=0,
        )

        default_base_url = "https://api.openai.com/v1"
        default_model = "gpt-4o-mini"
        if preset == "Google Gemma (Gemini API)":
            default_base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
            default_model = "gemma-2-9b-it"
        elif preset == "Local Ollama (Gemma 2)":
            default_base_url = "http://localhost:11434/v1"
            default_model = "gemma2"

        env_key = os.getenv("GEMINI_API_KEY") if "Gemma" in preset and "Gemini" in preset else os.getenv("OPENAI_API_KEY", "")
        api_key = st.sidebar.text_input(
            "API Key",
            type="password",
            value=env_key or "",
            help="Your OpenAI or Gemini API key. Never logged or exposed.",
        )
        base_url = st.sidebar.text_input(
            "Base URL",
            value=default_base_url,
            help="For Google Gemini API, Ollama, vLLM, Groq, or Together AI endpoints.",
        )
        model_name = st.sidebar.text_input(
            "Model",
            value=default_model,
        )
        provider_info.update({
            "is_live": True,
            "api_key": api_key,
            "base_url": base_url if base_url.strip() else None,
            "model_name": model_name,
        })
        if api_key:
            st.sidebar.success(f"Key configured: `{_mask_secret(api_key)}`")
        elif "Ollama" in preset:
            st.sidebar.info("Local Ollama requires no API key.")
        else:
            st.sidebar.warning("API key not set. Enter key above.")

    st.sidebar.divider()
    st.sidebar.subheader("Guard Constraints")
    max_retries = st.sidebar.slider(
        "Max Retries (Budget)",
        min_value=0,
        max_value=3,
        value=1,
        help="0 = Baseline (1 call, no retries). 1 = 1 retry (at most 2 calls).",
    )
    provider_info["max_retries"] = max_retries

    st.sidebar.divider()
    st.sidebar.caption("ModelSentinel v0.1.0 • Open Source LLM Reliability Harness")

    return provider_info


def render_playground_tab(provider_info: Dict[str, Any]):
    """Render the interactive single-prompt playground."""
    st.header("🎯 Single-Prompt Guard Playground")
    st.write(
        "Test Pydantic schema enforcement and diagnostic repair feedback "
        "on arbitrary prompts or predefined scenarios."
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        schema_name = st.selectbox("Select Target Schema", list(PREDEFINED_SCHEMAS.keys()))
        schema_config = PREDEFINED_SCHEMAS[schema_name]
        target_schema = schema_config["schema"]

    with col2:
        if not provider_info["is_live"]:
            scenario_name = st.selectbox(
                "Mock Output Scenario",
                options=list(schema_config["mock_scenarios"].keys()),
            )
            mock_responses = schema_config["mock_scenarios"][scenario_name]
        else:
            scenario_name = "Live Model Call"
            mock_responses = None

    prompt = st.text_area(
        "Prompt Input",
        value=schema_config["default_prompt"],
        height=100,
    )

    if not provider_info["is_live"]:
        st.markdown(
            f'<div class="mock-notice">📌 <b>Mock Data Active</b>: Selected scenario simulates '
            f'<code>{scenario_name}</code> across {len(mock_responses)} staged model responses.</div>',
            unsafe_allow_html=True,
        )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        run_guarded = st.button("🛡️ Execute Guarded Generation", type="primary", use_container_width=True)
    with btn_col2:
        run_comparison = st.button("⚖️ Run Baseline vs Guarded Comparison", use_container_width=True)

    if run_guarded or run_comparison:
        # Build generator
        if provider_info["is_live"]:
            try:
                generator = OpenAIAdapter(
                    api_key=provider_info.get("api_key"),
                    base_url=provider_info.get("base_url"),
                    model=provider_info.get("model_name"),
                )
            except Exception as e:
                st.error(f"Failed to initialize OpenAIAdapter: {e}")
                return
        else:
            generator = MockGenerator(responses=list(mock_responses))

        max_retries = provider_info["max_retries"]

        if run_guarded:
            with st.spinner("Executing guarded generation..."):
                result: GuardResult = guarded_generate(
                    prompt=prompt,
                    schema=target_schema,
                    generator=generator,
                    max_retries=max_retries,
                )

            # Display outcome banner
            st.divider()
            status_col1, status_col2, status_col3, status_col4 = st.columns(4)
            with status_col1:
                if result.success and result.recovered:
                    st.markdown('<span class="badge-recovery">RECOVERED VIA RETRY</span>', unsafe_allow_html=True)
                elif result.success:
                    st.markdown('<span class="badge-success">PASSED INITIAL VALIDATION</span>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<span class="badge-failure">FAILED ({result.error_type})</span>', unsafe_allow_html=True)
            with status_col2:
                st.metric("Attempts Used", f"{result.attempts} / {max_retries + 1}")
            with status_col3:
                st.metric("Total Latency", f"{result.elapsed_time:.3f}s")
            with status_col4:
                st.metric("Validation Diagnostics", len(result.diagnostics))

            # Display Output Comparison
            out_col1, out_col2 = st.columns(2)
            with out_col1:
                st.subheader("Raw Output (Final Attempt)")
                st.code(result.raw_output if result.raw_output else "[Empty or Error]", language="json")

            with out_col2:
                st.subheader("Validated Schema Object")
                if result.success and result.data is not None:
                    st.json(result.data.model_dump())
                else:
                    st.warning("No validated object produced due to validation/extraction failure.")

            # Attempt Audit Trail
            with st.expander("🔍 Attempt History & Diagnostic Feedback Audit", expanded=True):
                for att in result.history:
                    st.markdown(f"#### Attempt #{att.attempt_number} ({att.duration_seconds:.3f}s)")
                    if att.success:
                        st.success("✅ Output satisfied Pydantic validation.")
                    else:
                        st.error(f"❌ Attempt failed: {att.error_type} — {att.error_message}")
                        if att.diagnostics:
                            st.write("**Diagnostics Raised:**")
                            for d in att.diagnostics:
                                st.markdown(f"- `{d.path or 'root'}`: {d.message} (`{d.error_type}`)")
                    with st.expander(f"View Raw Prompt Sent in Attempt #{att.attempt_number}"):
                        st.text(att.prompt)
                    st.divider()

        elif run_comparison:
            with st.spinner("Running comparative execution (Baseline vs Guarded)..."):
                # Baseline execution (0 retries)
                gen_base = (
                    OpenAIAdapter(api_key=provider_info.get("api_key"), base_url=provider_info.get("base_url"), model=provider_info.get("model_name"))
                    if provider_info["is_live"]
                    else MockGenerator(responses=list(mock_responses))
                )
                res_base: GuardResult = guarded_generate(prompt=prompt, schema=target_schema, generator=gen_base, max_retries=0)

                # Guarded execution
                gen_guard = (
                    OpenAIAdapter(api_key=provider_info.get("api_key"), base_url=provider_info.get("base_url"), model=provider_info.get("model_name"))
                    if provider_info["is_live"]
                    else MockGenerator(responses=list(mock_responses))
                )
                res_guard: GuardResult = guarded_generate(prompt=prompt, schema=target_schema, generator=gen_guard, max_retries=max_retries)

            st.divider()
            comp_col1, comp_col2 = st.columns(2)
            with comp_col1:
                st.subheader("Baseline (Raw / 0 Retries)")
                b_badge = '<span class="badge-success">VALID</span>' if res_base.success else '<span class="badge-failure">INVALID</span>'
                st.markdown(b_badge, unsafe_allow_html=True)
                st.write(f"**Calls:** {res_base.attempts} | **Latency:** {res_base.elapsed_time:.3f}s")
                st.code(res_base.raw_output, language="json")
                if not res_base.success:
                    st.caption(f"Error: {res_base.error_type}")

            with comp_col2:
                st.subheader(f"ModelSentinel (Max Retries = {max_retries})")
                g_badge = (
                    '<span class="badge-recovery">RECOVERED</span>'
                    if (res_guard.success and res_guard.recovered)
                    else ('<span class="badge-success">VALID</span>' if res_guard.success else '<span class="badge-failure">FAILED</span>')
                )
                st.markdown(g_badge, unsafe_allow_html=True)
                st.write(f"**Calls:** {res_guard.attempts} | **Latency:** {res_guard.elapsed_time:.3f}s")
                if res_guard.success and res_guard.data:
                    st.json(res_guard.data.model_dump())
                else:
                    st.code(res_guard.raw_output, language="json")


def render_evaluation_tab(provider_info: Dict[str, Any]):
    """Render the benchmark evaluation suite runner."""
    st.header("📊 Reproducible Evaluation Runner")
    st.write(
        "Directly evaluate the reliability delta between Baseline execution and ModelSentinel "
        "across fixed, deterministic failure modes."
    )

    suite = get_standard_benchmark_suite()
    st.info(f"Loaded Standard Benchmark Suite: **{len(suite)} Test Cases** covering markdown fencing, missing fields, type mismatches, syntax errors, and persistent edge cases.")

    run_eval_btn = st.button("🚀 Run Evaluation Benchmark Suite", type="primary")

    if run_eval_btn:
        runner = EvaluationRunner(max_retries=provider_info["max_retries"])
        live_gen = None
        if provider_info["is_live"]:
            try:
                live_gen = OpenAIAdapter(
                    api_key=provider_info.get("api_key"),
                    base_url=provider_info.get("base_url"),
                    model=provider_info.get("model_name"),
                )
            except Exception as e:
                st.error(f"Live adapter error: {e}")
                return

        with st.spinner("Benchmarking test cases..."):
            report: EvaluationReport = runner.run(suite, live_generator=live_gen)

        st.subheader("Key Comparative Results")
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.metric(
                "Baseline Validity Rate",
                f"{report.baseline_metrics.validity_rate * 100:.1f}%",
                f"{report.baseline_metrics.valid_outputs}/{report.total_cases} valid",
            )
        with m_col2:
            st.metric(
                "Guarded Validity Rate",
                f"{report.guarded_metrics.validity_rate * 100:.1f}%",
                f"+{report.validity_gain * 100:.1f}% gain",
            )
        with m_col3:
            st.metric(
                "Recovery Rate",
                f"{report.recovery_rate * 100:.1f}%",
                f"{report.successfully_recovered_outputs}/{report.initially_invalid_outputs} recovered",
            )
        with m_col4:
            st.metric(
                "Call Overhead Ratio",
                f"{report.call_overhead_ratio:.2f}x",
                f"{report.guarded_metrics.total_model_calls} vs {report.baseline_metrics.total_model_calls} calls",
            )

        st.divider()
        st.markdown(report.summary_markdown())

        st.divider()
        st.subheader("Per-Case Execution Breakdown")
        table_rows = []
        for r in report.results_by_case:
            table_rows.append({
                "Case ID": r["case_id"],
                "Test Name": r["name"],
                "Description": r["description"],
                "Baseline Valid": "✅ Yes" if r["baseline_success"] else "❌ No",
                "Guarded Valid": "✅ Yes" if r["guarded_success"] else "❌ No",
                "Recovered": "🎉 Yes" if r["recovered"] else "-",
                "Guarded Calls": r["guarded_attempts"],
                "Guarded Latency (s)": r["guarded_latency"],
            })
        st.dataframe(table_rows, use_container_width=True)


def render_architecture_tab():
    """Render architecture and documentation inspection view."""
    st.header("📐 Architecture & Diagnostic Protocol")
    st.write(
        "ModelSentinel is built on the principle of **independent, zero-trust validation**: "
        "model providers are treated as untrusted text generators, and output schemas are strictly "
        "enforced via Pydantic without silent hallucinated patching."
    )

    st.subheader("Bounded Recovery Cycle")
    st.code(
        """
1. Generate: Model called with user prompt.
2. Extract: Independent JSON extractor handles fences (```json), preambles, and whitespace.
3. Validate: Pydantic model_validate inspects fields, types, and constraints.
   - If VALID: Returns validated Pydantic model immediately.
   - If INVALID: Converts ValidationError into structured diagnostics (field, type, message).
4. Repair Feedback:
   - Constructs targeted repair prompt including exact field diagnostics and schema definition.
   - Re-queries generator within strictly bounded retry budget (default: 1 retry).
5. Safe Failure: If budget exhausted or unrecoverable error, returns structured GuardResult(success=False).
        """,
        language="text",
    )

    st.subheader("Distinction Between Schema Validity & Factual Correctness")
    st.warning(
        "**Important Engineering Note**: Schema validity verifies that an output adheres to the required data "
        "types, ranges, and expected structure. It does NOT prove factual accuracy or prevent hallucinated statements. "
        "ModelSentinel guarantees structural reliability and bounded recovery, not universal truth verification."
    )


def main():
    """Main application entrypoint."""
    provider_info = render_sidebar()

    tab1, tab2, tab3 = st.tabs([
        "🎯 Playground & Recovery",
        "📊 Evaluation Benchmark",
        "📐 Architecture & Inspector",
    ])

    with tab1:
        render_playground_tab(provider_info)
    with tab2:
        render_evaluation_tab(provider_info)
    with tab3:
        render_architecture_tab()


if __name__ == "__main__":
    main()
