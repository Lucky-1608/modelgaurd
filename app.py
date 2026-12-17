"""ModelSentinel: Interactive LLM Reliability & Evaluation Harness (Streamlit MVP).

Provides a deterministic playground, live hosted-model validation,
and reproducible evaluation benchmarking.
"""

import json
import os
import sys
import time
from typing import Any, Dict, List, Literal, Optional, Type

# Silence benign Windows asyncio WinError 10054 on browser reload / WebSocket disconnect
if sys.platform == "win32":
    try:
        from asyncio.proactor_events import _ProactorBasePipeTransport

        _orig_call_connection_lost = _ProactorBasePipeTransport._call_connection_lost

        def _safe_call_connection_lost(self, *args, **kwargs):
            try:
                return _orig_call_connection_lost(self, *args, **kwargs)
            except (ConnectionResetError, OSError):
                pass

        _ProactorBasePipeTransport._call_connection_lost = _safe_call_connection_lost
    except Exception:
        pass

from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
import streamlit as st

# Load environment configuration from project root only
load_dotenv(Path(__file__).resolve().parent / ".env")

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
        "default_prompt": "Extract the user profile for: Jane Doe, 32 years old, email jane.doe@acme.corp, role member. Respond strictly in valid JSON.",
    },
    "Security Incident": {
        "schema": SecurityIncidentSchema,
        "default_prompt": "Log incident: Detected port scan on server alpha-9, risk score 7.4, severity HIGH, not yet resolved. Respond strictly in valid JSON.",
    },
    "Financial Transaction": {
        "schema": FinancialTransactionSchema,
        "default_prompt": "Process expense: Paid $149.99 to GitHub for developer software subscription. Respond strictly in valid JSON.",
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


# ==============================================================================
# Model Providers & Presets Catalog
# ==============================================================================
PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "Ollama Cloud": {
        "base_url": "https://ollama.com/v1",
        "models": [
            "gemma4:31b",
            "mistral-large-4",
            "deepseek-v4.1-flash",
            "gpt-oss:20b",
            "gpt-oss:120b",
            "nemotron-3-nano:30b",
            "glm-5.3-flash",
            "kimi-k2.7-code",
            "minimax-m3",
            "deepseek-v4-pro:0813",
            "mistral-large-3:675b",
            "nemotron-3-super",
            "nemotron-3-ultra",
            "beam",
            "clef:27b",
        ],
        "default_model": "gemma4:31b",
        "env_vars": ["OLLAMA_API_KEY", "OLLAMA_CLOUD_API_KEY"],
        "requires_key": True,
        "help": "Official Ollama Cloud endpoint (https://ollama.com/v1). Requires active Ollama Cloud API key.",
    },
    "Local Ollama": {
        "base_url": "http://localhost:11434/v1",
        "models": [
            "llama3.2",
            "llama3.3",
            "gemma2",
            "llama3.1",
            "mistral",
            "qwen2.5",
            "deepseek-r1",
            "phi3",
        ],
        "default_model": "llama3.2",
        "env_vars": [],
        "requires_key": False,
        "help": "Local Ollama on localhost:11434 (no API key required).",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "models": [
            "gpt-4o-mini",
            "gpt-4o",
            "gpt-4-turbo",
            "gpt-3.5-turbo",
            "o1-mini",
            "o3-mini",
        ],
        "default_model": "gpt-4o-mini",
        "env_vars": ["OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Standard OpenAI API endpoint.",
    },
    "Google Gemini / Gemma": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "models": [
            "gemini-2.0-flash",
            "gemini-1.5-flash",
            "gemini-1.5-pro",
            "gemma-2-9b-it",
            "gemma-2-27b-it",
        ],
        "default_model": "gemini-2.0-flash",
        "env_vars": ["GEMINI_API_KEY", "OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Google AI Studio API OpenAI-compatibility endpoint.",
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
            "gemma2-9b-it",
        ],
        "default_model": "llama-3.3-70b-versatile",
        "env_vars": ["GROQ_API_KEY", "OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Ultra-fast low-latency LPU inference.",
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "models": [
            "deepseek-chat",
            "deepseek-reasoner",
        ],
        "default_model": "deepseek-chat",
        "env_vars": ["DEEPSEEK_API_KEY", "OPENAI_API_KEY"],
        "requires_key": True,
        "help": "DeepSeek V3 chat & R1 reasoning endpoints.",
    },
    "Mistral AI": {
        "base_url": "https://api.mistral.ai/v1",
        "models": [
            "mistral-small-latest",
            "mistral-large-latest",
            "codestral-latest",
            "open-mistral-nemo",
        ],
        "default_model": "mistral-small-latest",
        "env_vars": ["MISTRAL_API_KEY", "OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Mistral AI official platform models.",
    },
    "Together AI": {
        "base_url": "https://api.together.xyz/v1",
        "models": [
            "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "mistralai/Mixtral-8x7B-Instruct-v0.1",
            "google/gemma-2-27b-it",
        ],
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "env_vars": ["TOGETHER_API_KEY", "OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Together AI cloud inference for open models.",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "openai/gpt-4o-mini",
            "anthropic/claude-3.5-sonnet",
            "google/gemini-flash-1.5",
            "meta-llama/llama-3.3-70b-instruct",
            "deepseek/deepseek-r1",
        ],
        "default_model": "openai/gpt-4o-mini",
        "env_vars": ["OPENROUTER_API_KEY", "OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Unified gateway across 200+ models from any provider.",
    },
    "Perplexity": {
        "base_url": "https://api.perplexity.ai",
        "models": [
            "sonar",
            "sonar-pro",
            "sonar-reasoning",
        ],
        "default_model": "sonar",
        "env_vars": ["PERPLEXITY_API_KEY", "OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Search-grounded online language models.",
    },
    "Cohere": {
        "base_url": "https://api.cohere.com/v2",
        "models": [
            "command-r-plus-08-2024",
            "command-r-08-2024",
            "command-light",
        ],
        "default_model": "command-r-08-2024",
        "env_vars": ["COHERE_API_KEY", "OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Cohere Command-R enterprise models.",
    },
    "Local LM Studio": {
        "base_url": "http://localhost:1234/v1",
        "models": [
            "local-model",
        ],
        "default_model": "local-model",
        "env_vars": [],
        "requires_key": False,
        "help": "Local LM Studio server on localhost:1234 (no API key required).",
    },
    "Local vLLM": {
        "base_url": "http://localhost:8000/v1",
        "models": [
            "local-model",
        ],
        "default_model": "local-model",
        "env_vars": [],
        "requires_key": False,
        "help": "High-throughput vLLM instance on localhost:8000 (no API key required).",
    },
    "Custom / Self-Hosted": {
        "base_url": "https://api.openai.com/v1",
        "models": [
            "Custom Model...",
        ],
        "default_model": "Custom Model...",
        "env_vars": ["OPENAI_API_KEY"],
        "requires_key": True,
        "help": "Any custom OpenAI-compatible API endpoint.",
    },
}


def render_sidebar():
    """Render sidebar configuration controls."""
    st.sidebar.title("🛡️ ModelSentinel")
    st.sidebar.caption("Structured-Output Validation & Bounded Recovery")
    st.sidebar.divider()

    st.sidebar.subheader("Live Provider & Model Selection")
    selected_provider = st.sidebar.selectbox(
        "AI Provider",
        options=list(PROVIDER_PRESETS.keys()),
        index=0,
        help="Select provider. Base URL and model options update automatically.",
    )
    provider_cfg = PROVIDER_PRESETS[selected_provider]

    # Model Selector as a Dropdown
    model_options = list(provider_cfg["models"])
    if "Custom Model..." not in model_options:
        model_options.append("Custom Model...")

    selected_model_option = st.sidebar.selectbox(
        "Model",
        options=model_options,
        index=0,
        key=f"model_select_{selected_provider}",
        help=f"Select model for {selected_provider} or choose 'Custom Model...'.",
    )

    if selected_model_option == "Custom Model...":
        custom_placeholder = "e.g. gemma4:31b or mistral-large-4" if selected_provider == "Ollama Cloud" else "e.g. gpt-4o-2024-08-06"
        custom_model_val = st.sidebar.text_input(
            "Enter Custom Model Name",
            value="",
            placeholder=custom_placeholder,
            key=f"custom_model_input_{selected_provider}",
        ).strip()
        model_name = custom_model_val if custom_model_val else provider_cfg["default_model"]
    else:
        model_name = selected_model_option

    st.sidebar.caption(f"Target Model: `{model_name}`")

    # Base URL automatically updated according to selection, but editable
    base_url = st.sidebar.text_input(
        "Base URL",
        value=provider_cfg["base_url"],
        key=f"base_url_{selected_provider}",
        help=f"Endpoint base URL for {selected_provider}. Auto-configured based on provider selection.",
    ).strip()
    if base_url.rstrip("/").endswith("/api"):
        base_url = base_url.rstrip("/")[:-4] + "/v1"

    # API Key Handling according to provider selection
    if not provider_cfg["requires_key"]:
        st.sidebar.info(f"💡 {provider_cfg['help']}")
        api_key = "dummy-local-key"
    else:
        env_key = ""
        primary_env = provider_cfg["env_vars"][0] if provider_cfg["env_vars"] else "OPENAI_API_KEY"
        for ev in provider_cfg["env_vars"]:
            val = os.getenv(ev)
            if val:
                env_key = val
                primary_env = ev
                break

        raw_api_key = st.sidebar.text_input(
            "API Key",
            type="password",
            value=env_key or "",
            key=f"api_key_{selected_provider}",
            help=f"API key for {selected_provider}. Set {primary_env} in .env to auto-populate.",
        )
        api_key = raw_api_key.strip().strip("\"'")

        if api_key:
            st.sidebar.success(f"Key configured: `{_mask_secret(api_key)}` ({primary_env if env_key else 'User Input'})")
        else:
            st.sidebar.warning(f"⚠️ API key not set. Enter above or set `{primary_env}` in .env.")

    provider_info: Dict[str, Any] = {
        "is_live": True,
        "provider": selected_provider,
        "api_key": api_key,
        "base_url": base_url if base_url else None,
        "model_name": model_name,
    }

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
        "on live LLMs with zero hallucinated patching."
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        schema_name = st.selectbox("Select Target Schema", list(PREDEFINED_SCHEMAS.keys()))
        schema_config = PREDEFINED_SCHEMAS[schema_name]
        target_schema = schema_config["schema"]

    with col2:
        st.text_input(
            "Active Live Target",
            value=f"{provider_info.get('provider')} • {provider_info.get('model_name')}",
            disabled=True,
            help="Configured in sidebar.",
        )

    prompt = st.text_area(
        "Prompt Input",
        value=schema_config["default_prompt"],
        height=100,
    )

    st.markdown(
        f'<div class="mock-notice">🌐 <b>Live Target Active</b>: '
        f'Provider: <b>{provider_info.get("provider")}</b> &bull; Model: <code>{provider_info.get("model_name")}</code> &bull; Base URL: <code>{provider_info.get("base_url")}</code></div>',
        unsafe_allow_html=True,
    )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        run_guarded = st.button("🛡️ Execute Guarded Generation", type="primary", use_container_width=True)
    with btn_col2:
        run_comparison = st.button("⚖️ Run Baseline vs Guarded Comparison", use_container_width=True)

    if run_guarded or run_comparison:
        selected_p = provider_info.get("provider", "OpenAI")
        req_key = PROVIDER_PRESETS.get(selected_p, {}).get("requires_key", True)
        current_key = provider_info.get("api_key", "").strip()

        if req_key and (not current_key or current_key == "dummy-local-key"):
            st.error(
                f"⚠️ **API Key Required for {selected_p}**\n\n"
                f"Please enter a valid API key in the left sidebar under **API Key**.\n\n"
                f"💡 **Don't have an API key?** Switch the **AI Provider** dropdown in the sidebar to **'Local Ollama'** to test 100% locally and free."
            )
            return

        try:
            generator = OpenAIAdapter(
                api_key=provider_info.get("api_key"),
                base_url=provider_info.get("base_url"),
                model=provider_info.get("model_name"),
            )
        except Exception as e:
            st.error(f"Failed to initialize OpenAIAdapter: {e}")
            return

        max_retries = provider_info["max_retries"]

        if run_guarded:
            with st.spinner(f"Executing guarded generation against {provider_info.get('model_name')}..."):
                result: GuardResult = guarded_generate(
                    prompt=prompt,
                    schema=target_schema,
                    generator=generator,
                    max_retries=max_retries,
                )

            # Display outcome banner
            st.divider()
            if not result.success and result.error_type == "AuthenticationError":
                st.error(
                    f"🔑 **Authentication Failed (401 Unauthorized)**: The API key for **{selected_p}** was rejected by the provider.\n\n"
                    f"- **To test for free without an API key**: Change **AI Provider** in the sidebar to **'Local Ollama'** (run `ollama run llama3.2` locally).\n"
                    f"- **To use {selected_p}**: Enter a valid API key in the left sidebar."
                )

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
            with st.spinner(f"Running comparative execution on {provider_info.get('model_name')} (Baseline vs Guarded)..."):
                # Baseline execution (0 retries)
                gen_base = OpenAIAdapter(
                    api_key=provider_info.get("api_key"),
                    base_url=provider_info.get("base_url"),
                    model=provider_info.get("model_name"),
                )
                res_base: GuardResult = guarded_generate(prompt=prompt, schema=target_schema, generator=gen_base, max_retries=0)

                # Guarded execution (with retries and diagnostic repair)
                gen_guard = OpenAIAdapter(
                    api_key=provider_info.get("api_key"),
                    base_url=provider_info.get("base_url"),
                    model=provider_info.get("model_name"),
                )
                res_guard: GuardResult = guarded_generate(prompt=prompt, schema=target_schema, generator=gen_guard, max_retries=max_retries)

            st.divider()
            comp_col1, comp_col2 = st.columns(2)
            model_tag = f" • {provider_info.get('model_name')}" if provider_info["is_live"] else ""
            with comp_col1:
                st.subheader(f"Baseline (Raw{model_tag} / 0 Retries)")
                b_badge = '<span class="badge-success">VALID</span>' if res_base.success else '<span class="badge-failure">INVALID</span>'
                st.markdown(b_badge, unsafe_allow_html=True)
                st.write(f"**Calls:** {res_base.attempts} | **Latency:** {res_base.elapsed_time:.3f}s")
                st.code(res_base.raw_output, language="json")
                if not res_base.success:
                    st.caption(f"Error: {res_base.error_type}")

            with comp_col2:
                st.subheader(f"ModelSentinel ({model_tag.lstrip(' • ') if model_tag else f'Max Retries = {max_retries}'})")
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

    if provider_info["is_live"]:
        st.warning(
            f"🌐 **Live Evaluation Target**: Running against **{provider_info.get('provider')}** "
            f"(`{provider_info.get('model_name')}`) at `{provider_info.get('base_url')}`. "
            f"This will make real model requests. Ensure your API key is valid and has sufficient rate limits."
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
