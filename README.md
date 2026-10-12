# ModelSentinel: Open-Source LLM Reliability Harness

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Tests: Pytest](https://img.shields.io/badge/Tests-Passing-brightgreen.svg)](tests/)

**ModelSentinel** is a lightweight, production-grade Python reliability harness that wraps language-model calls with structured-output validation, bounded recovery, and reproducible evaluation.

Rather than relying on chatbot frameworks or prompt hope, ModelSentinel acts as an independent runtime verification boundary between your application and any LLM provider.

---

## Architecture Overview

```mermaid
graph TD
    A[Caller Prompt + Pydantic Schema] --> B[ModelSentinel: guarded_generate]
    B --> C[LLM Generator / Adapter]
    C --> D[Raw Output]
    D --> E[Independent JSON Extractor & Sanitizer]
    E -->|Extraction Error| F{Retries Left?}
    E -->|Valid JSON| G[Pydantic Schema Validation]
    G -->|Valid Object| H[Return GuardResult: SUCCESS]
    G -->|Validation Error| F
    F -->|Yes: Construct Feedback| I[Format Repair Prompt with Schema Diagnostics]
    I --> C
    F -->|No: Exhausted Budget| J[Return GuardResult: FAILED with Diagnostics]
    C -->|AuthenticationError| K[Immediate Failure: Non-retryable]
```

### Core Design Principles

1. **Independent Zero-Trust Validation**: Model outputs are treated as untrusted text. Schema validation happens strictly on your system using Pydantic, independent of model provider claims.
2. **Bounded Recovery**: When output fails validation, ModelSentinel provides targeted diagnostic feedback to the model to correct specific fields within a strictly bounded retry budget (default: 1 retry = at most 2 model calls).
3. **No Hallucinated Patching**: ModelSentinel never silently converts invalid data into valid-looking data or invents missing facts to satisfy a schema.
4. **Deterministic Testing**: Complete test coverage and evaluation benchmarks operate without requiring network access or paid API keys.
5. **Credential Safety**: API keys are read from environment variables, strictly masked in string representations and logs, and never exposed in UI views.

---

## Quickstart

### Installation

Clone the repository and install dependencies in your virtual environment:

```bash
git clone https://github.com/vuppa/modelsentinel.git
cd modelsentinel

python -m venv .venv
# On Windows:
.\.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -e .
```

### Basic Usage

```python
from typing import Literal
from pydantic import BaseModel, Field
from modelsentinel import guarded_generate, MockGenerator

# 1. Define your target Pydantic schema
class UserProfile(BaseModel):
    name: str = Field(..., min_length=2)
    age: int = Field(..., ge=18, le=120)
    email: str = Field(..., min_length=5)
    role: Literal["admin", "member", "guest"] = "member"

# 2. Configure a generator (or use live OpenAIAdapter)
generator = MockGenerator(responses=[
    '{"name": "Alice Smith", "age": 28, "email": "alice@example.com", "role": "admin"}'
])

# 3. Execute guarded generation
result = guarded_generate(
    prompt="Extract user details for Alice Smith, 28, admin at example.com",
    schema=UserProfile,
    generator=generator,
    max_retries=1,
)

if result.success:
    print(f"Validated user: {result.data.name}, Role: {result.data.role}")
else:
    print(f"Failed ({result.error_type}): {result.diagnostics}")
```

---

## Bounded Recovery in Action

When an LLM produces output with missing fields, bad types, or malformed JSON, ModelSentinel extracts precise diagnostics from Pydantic and re-queries the model with targeted feedback:

```python
# Attempt 1: Has string for age instead of integer
attempt_1 = '{"name": "Bob", "age": "thirty-two", "email": "bob@example.com"}'
# Attempt 2: Repaired by model in response to diagnostic feedback
attempt_2 = '{"name": "Bob", "age": 32, "email": "bob@example.com", "role": "member"}'

model = MockGenerator(responses=[attempt_1, attempt_2])

result = guarded_generate(
    prompt="Generate user profile",
    schema=UserProfile,
    generator=model,
    max_retries=1,
)

print(result.summary())
# Output: ModelSentinel Result: SUCCESS [RECOVERED] | Attempts: 2 | Latency: 0.002s | Diagnostics: 0
print(f"Recovered: {result.recovered}")  # True
```

### Diagnostic Feedback Prompt Structure

When an attempt fails, ModelSentinel constructs a safe, structured repair prompt:

```text
--- VALIDATION FEEDBACK ---
Your previous output failed structured validation with the following errors:
- Field 'age': Input should be a valid integer, unable to parse string as an integer (type: int_parsing)
- Field 'email': Field required (type: missing)

Required JSON Schema:
{ ... schema definition ... }

Previous output was:
{ ... raw text ... }

Instructions:
1. Fix the validation errors listed above.
2. Output ONLY the valid, corrected JSON adhering strictly to the schema.
3. Do not include introductory text, conversational remarks, or explanations.
```

---

## Hosted Model Adapter

ModelSentinel includes `OpenAIAdapter` compatible with OpenAI, Ollama, vLLM, Groq, or Together AI endpoints.

### Configuration

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Set your configuration:
```ini
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini
```

### Usage with Live Model

```python
from modelsentinel import guarded_generate, OpenAIAdapter

adapter = OpenAIAdapter(model="gpt-4o-mini")

result = guarded_generate(
    prompt="Extract user Jane Doe, 34 years old, jane@company.com",
    schema=UserProfile,
    generator=adapter,
    max_retries=1,
)
```

**Security Safeguard**: Calling `repr(adapter)` or printing the adapter prints `OpenAIAdapter(model='gpt-4o-mini', base_url=None, api_key='sk-...4a2b')`. Secrets are never exposed.

---

## Evaluation Benchmark Runner

ModelSentinel includes a reproducible evaluation runner that benchmarks the reliability delta between raw baseline execution and ModelSentinel on identical test cases.

```python
from modelsentinel import EvaluationRunner, get_standard_benchmark_suite

suite = get_standard_benchmark_suite()
runner = EvaluationRunner(max_retries=1)

report = runner.run(suite)
print(report.summary_markdown())
```

### Measured Benchmark Results (Standard Suite)

| Metric | Baseline (Raw / 0 Retries) | ModelSentinel (1 Retry Budget) | Delta / Notes |
|---|---|---|---|
| **Schema-Valid Outputs** | 2 / 8 | 6 / 8 | **+50.0% validity gain** |
| **Validity Rate** | 25.0% | 75.0% | **+50.0%** |
| **Initially Invalid Outputs** | 6 | - | Target population for recovery |
| **Successfully Recovered** | - | 4 | **66.7% recovery rate** |
| **Total Model Calls** | 8 | 14 | 1.75x call overhead ratio |
| **Average Latency** | 0.0001s | 0.0002s | Minimal overhead |

*Note: The standard benchmark suite includes intentional edge cases: clean JSON, fenced markdown blocks, missing fields, type coercions, pattern mismatches, malformed syntax, persistent model hallucinations, and plain conversational refusals.*

---

## Interactive Streamlit Demo

Launch the interactive demonstration app:

```bash
streamlit run app.py
```

Features:
- **Interactive Playground**: Test arbitrary prompts or predefined schemas (User Profiles, Security Incidents, Financial Transactions).
- **Side-by-Side Comparison**: Visually inspect Baseline vs Guarded execution, raw outputs, and formatted Pydantic models.
- **Audit Logs**: Deep dive into individual attempt history, timing, and validation diagnostics.
- **Benchmark Suite**: Run live or mock evaluations and inspect real-time metrics cards and case-by-case breakdowns.

---

## Repository Structure

```
modelsentinel/
    __init__.py             # Public API exports
    guard.py                # Core guarded_generate harness
    models.py               # GuardResult, ValidationDiagnostic, AttemptRecord
    extractor.py            # Independent JSON parsing & sanitization
    exceptions.py           # ModelSentinel error hierarchy
    evaluation.py           # EvaluationRunner, EvalCase, EvaluationReport
    providers/
        __init__.py
        base.py             # BaseGenerator protocol
        mock.py             # Deterministic MockGenerator
        openai_adapter.py   # OpenAI-compatible hosted provider adapter
tests/
    conftest.py             # Pytest fixtures & sample schemas
    test_guard.py           # Core harness & bounded recovery tests
    test_extractor.py       # JSON extraction & fence stripping tests
    test_adapter.py         # Provider adapter & secret safety tests
    test_evaluation.py      # Benchmark runner & metrics tests
examples/
    quickstart.py           # Zero-cost getting started example
    recovery_demo.py        # Bounded recovery demonstration
    run_benchmark.py        # CLI evaluation runner
    gemma_guard.py          # Guarding open-weight Gemma models
app.py                      # Interactive Streamlit dashboard
pyproject.toml              # Build & package configuration
requirements.txt            # Pinned dependencies
.env.example                # Environment configuration template
.gitignore                  # Secret & build artifact exclusions
LICENSE                     # MIT Open Source License
SUBMISSION.md               # Hacktoberfest submission document
```

---

## Testing

Run the deterministic test suite:

```bash
pytest -v
```

All 31 unit tests execute in ~1.6 seconds without requiring any API keys or network calls.

---

## Scope & Limitations

> [!IMPORTANT]
> **Schema Validity vs Factual Correctness**:
> ModelSentinel guarantees that an output conforms strictly to the specified Pydantic schema, types, field constraints, and syntax.
> **It does not prove that the underlying data is factually true or free from domain-level hallucinations.**
> For example, if a model outputs `{"name": "Napoleon", "age": 45}`, ModelSentinel certifies that `age` is a valid integer between 18 and 120, not whether Napoleon was actually 45 in the referenced historical event.

---

## License

This project is licensed under the [MIT License](LICENSE).
