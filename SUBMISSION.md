# ModelSentinel — Open-Source LLM Reliability Harness

## Team / attendee

- Team name (if applicable): ModelSentinel Team
- Members and GitHub usernames: @vuppa
- Profile links (optional): https://github.com/vuppa

## Challenge

Select the challenge you are entering:

- [x] Best Open-Source AI Project
- [ ] Best Use of Gemma 4

## Project links

- Public GitHub repository: https://github.com/vuppa/modelsentinel
- Open-source license: https://github.com/vuppa/modelsentinel/blob/main/LICENSE (MIT License)

## Problem and solution

**Who is this for?**
Engineers and developers building production applications, AI agent tools, and data pipelines that depend on structured JSON outputs from Large Language Models (LLMs).

**What problem does it solve?**
Language models inherently produce non-deterministic text. They frequently generate Markdown code block fences (````json ... ````), conversational preambles/postambles ("Sure, here is your JSON:"), missing required schema fields, invalid data types (e.g. strings instead of integers), or syntactically malformed JSON.
Standard application code either crashes with deserialization errors or implements unconstrained retry loops that waste latency, tokens, and compute without guaranteeing validity.

**Input → Output Workflow:**
1. **Input:** Caller supplies a user prompt, a standard Pydantic schema, any LLM generator (OpenAI-compatible, local open-weight like Gemma, or mock), and a bounded retry budget (`max_retries=1`).
2. **Processing:**
   - Raw output is ingested by an independent JSON sanitizer that strips code blocks and balanced syntax.
   - Structured Pydantic validation executes independently on the client machine.
   - If invalid and retries remain, ModelSentinel extracts exact field-level diagnostics (`loc`, `msg`, `type`) and constructs a targeted repair prompt instructing the model to fix *only* the specific errors.
3. **Output:** A structured `GuardResult` containing success status, validated Pydantic model instance, raw output, attempt count, duration, and complete audit history.

## Approach and technologies

- **Runtime & Language:** Python 3.11+, Pydantic v2, python-dotenv, pytest.
- **Provider Decoupling:** Standalone `BaseGenerator` protocol that cleanly isolates the harness from model providers. Supports OpenAI-compatible hosted endpoints (Google Gemini/Gemma, Ollama, vLLM, Groq, OpenAI).
- **Deterministic Testing:** Built-in `MockGenerator` enabling full test execution and benchmark reproduction with 0 network calls and 0 API keys.
- **Reproducible Evaluation Runner:** Built-in `EvaluationRunner` to benchmark the empirical reliability delta between raw unconstrained execution (Baseline) and ModelSentinel.
- **Interactive UI:** Streamlit dashboard featuring an interactive playground, side-by-side comparative inspector, and real-time benchmark suite.

## Challenge evidence

### Best Open-Source AI Project

- **Open-source/open-weight AI component and its role:**
  ModelSentinel serves as an open-source reliability harness that wraps open-weight and hosted models (e.g., Google Gemma, Llama, Mistral, and OpenAI-compatible endpoints) with runtime structured verification and bounded recovery.
- **Code link showing the integration:**
  - Core Guard Engine: [`modelsentinel/guard.py`](https://github.com/vuppa/modelsentinel/blob/main/modelsentinel/guard.py)
  - Independent Sanitizer: [`modelsentinel/extractor.py`](https://github.com/vuppa/modelsentinel/blob/main/modelsentinel/extractor.py)
  - Provider Adapter: [`modelsentinel/providers/openai_adapter.py`](https://github.com/vuppa/modelsentinel/blob/main/modelsentinel/providers/openai_adapter.py)
  - Gemma Example: [`examples/gemma_guard.py`](https://github.com/vuppa/modelsentinel/blob/main/examples/gemma_guard.py)
- **Agent Skill Open Standard compliance (if applicable):**
  N/A (Submitted under the Model Harness category).
- **Original harness implementation or meaningful changes (if applicable):**
  ModelSentinel is a 100% original, from-scratch implementation of an LLM reliability harness. Key architectural innovations:
  1. **Zero-Trust Validation:** Output validation is completely decoupled from the provider.
  2. **Bounded Diagnostic Recovery:** Converts Pydantic `ValidationError` traces into concise prompt feedback without leaking credentials. Hard ceiling (`MAX_ALLOWED_RETRIES = 5`, default 1 retry = at most 2 model calls).
  3. **No Hallucinated Patching:** Never silently synthesizes dummy values or masks errors.
  4. **Empirical Benchmarks:** Includes a standard 8-case benchmark suite demonstrating a **+50.0% validity gain** (from 25.0% baseline to 75.0% guarded) and a **66.7% recovery rate** on initially invalid outputs with only a 1.75x call ratio.

## Current status

- **What works:**
  - Core `guarded_generate` with Pydantic validation and bounded recovery.
  - Independent markdown-fence stripping and JSON extraction.
  - Hosted OpenAI-compatible adapter with secret masking.
  - Full evaluation runner (`EvaluationRunner`) with automated Markdown report generation.
  - Complete deterministic test suite (31 tests passing in ~1.6s, zero API keys required).
  - Interactive Streamlit dashboard with mock scenarios and live execution.
- **Known limitations / incomplete features:**
  - Schema validity certifies type and constraint compliance, not subjective factual truth.
  - Streaming responses are evaluated at chunk completion rather than per-token.
- **What you would improve next:**
  - Token-level speculative decoding / grammar constraints (e.g. Outlines/Instructor integration).
  - Multi-agent guard protocols for conversational pipelines.

## Submission checklist

- [x] Project repository is public and links work.
- [x] Required challenge evidence is included.
- [x] Project uses an open-source license where required by the challenge.
- [x] Work and reused materials are represented honestly.
- [x] No API keys, tokens, passwords, or private data are included.
- [x] I followed the organizers' build window and submission instructions.
