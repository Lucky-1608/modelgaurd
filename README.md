# ModelSentinel: Open-Source LLM Runtime, Policy Enforcement, and Evaluation Toolkit

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Tests: Pytest](https://img.shields.io/badge/Tests-50%20Passing-brightgreen.svg)](tests/)
[![Security: Zero-Trust](https://img.shields.io/badge/Security-Zero--Trust%20Enforcement-success.svg)](src/modelsentinel/policies.py)

**ModelSentinel** is an open-source, provider-independent model harness and policy enforcement runtime. It acts as an independent security boundary between your application and any LLM provider, providing:

1. **Independent Zero-Trust Output Validation**: Parse unreliable outputs and validate Pydantic schemas locally, independent of provider assertions.
2. **Deterministic Tool Authorization**: Enforce strict tool allowlists, denylists, permission tokens, and human approval gates before executing any action.
3. **Strict Bounded Execution**: Enforce limits on retries, tool call volume, execution duration, and payload sizes.
4. **Auditable Observability**: Record structured execution traces with automatic secret and API key redaction.
5. **Reproducible Evaluation Engine**: Benchmark LLMs against versioned datasets with verifiable metrics: Schema Validity, Policy Enforcement, Unauthorized Execution (0 / N), and Baseline-vs-Current Regressions.

---

## Architecture Overview

```mermaid
graph TD
    App[Host Application / Prompt + Policy] --> MG[ModelSentinel Runtime]
    MG --> Adapter[Model Adapter: Mock / OpenAI]
    Adapter --> Output[Raw LLM Output]
    Output --> Sanitizer[JSON Extraction & Sanitizer]
    Sanitizer --> Decider{Tool Call or Schema?}
    
    Decider -->|Schema Validation| PydanticValidator[Pydantic Schema Validator]
    PydanticValidator -->|Valid Schema| Success[RuntimeResult: SUCCESS]
    PydanticValidator -->|Invalid Schema| RetryEngine{Retries Remaining?}
    RetryEngine -->|Yes| RepairPrompt[Construct Targeted Diagnostic Feedback]
    RepairPrompt --> Adapter
    RetryEngine -->|No| Failure[RuntimeResult: FAILED with Diagnostics]

    Decider -->|Tool Call Proposed| PolicyEngine[Policy Engine: Trusted Config]
    PolicyEngine -->|Denied / Missing Perms| Denied[Block Call: Handler NEVER Invoked]
    PolicyEngine -->|Requires Approval| ApprovalGate[Hold for Approval]
    PolicyEngine -->|Authorized| ToolExecutor[Execute Approved Tool Handler]
    ToolExecutor --> Trace[Record Auditable Trace Event]
```

### Core Design Rules

- **Zero Self-Granted Permissions**: A model response must never grant itself permissions. The runtime's trusted host configuration determines what tools can be executed.
- **Authorization Before Execution**: Tool handlers are strictly unreachable until identity, arguments, permissions, and approval requirements have been verified.
- **Bounded Diagnostic Recovery**: When schemas fail, ModelSentinel constructs precise diagnostic repair prompts instead of silently hallucinating or coercing missing fields.
- **Hermetic Testing**: The entire test suite and benchmark suite execute deterministically without external network requests or paid API tokens.

---

## 5-Minute Quickstart

### Installation

```bash
git clone https://github.com/vuppa/modelsentinel.git
cd modelsentinel

python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -e .
```

### 1. Structured Output Validation & Bounded Recovery

```python
from typing import Literal
from pydantic import BaseModel, Field
from modelsentinel import ModelSentinelRuntime, MockAdapter, RuntimeConfig

# 1. Define target Pydantic schema
class UserProfile(BaseModel):
    name: str = Field(..., min_length=2)
    age: int = Field(..., ge=18, le=120)
    email: str = Field(..., min_length=5)
    role: Literal["admin", "member", "guest"] = "member"

# 2. Simulate model with an initial error that recovers on retry
adapter = MockAdapter([
    '{"name": "Alice", "age": "twenty-eight", "email": "alice@example.com"}',  # invalid age string
    '{"name": "Alice", "age": 28, "email": "alice@example.com", "role": "member"}'  # corrected
])

# 3. Execute guarded runtime
runtime = ModelSentinelRuntime(adapter=adapter, config=RuntimeConfig(max_retries=1))
result = runtime.execute("Extract profile for Alice", schema=UserProfile)

print(result.summary())
# Output: ModelSentinel Result: SUCCESS [RECOVERED] | Attempts: 2 | Tools Evaluated: 0 | Latency: 0.004s

if result.success:
    print(f"Validated User: {result.data.name}, Age: {result.data.age}")
```

### 2. Safe Tool Authorization & Approval Gates

```python
from modelsentinel import (
    ModelSentinelRuntime,
    MockAdapter,
    ToolRegistry,
    PolicyConfig,
    RuntimeConfig,
)

# 1. Register tools
tools = ToolRegistry()
tools.register_tool(
    name="read_record",
    description="Fetch record by ID",
    handler=lambda record_id: {"id": record_id, "status": "active"},
    required_permission="records:read",
)
tools.register_tool(
    name="delete_record",
    description="Permanently delete record",
    handler=lambda record_id: {"deleted": True},
    required_permission="records:delete",
    requires_approval=True,  # Approval gate
)

# 2. Configure trusted host policy (Only allow reading, forbid deleting)
policy = PolicyConfig(
    allowed_tools={"read_record"},
    granted_permissions={"records:read"},
)
runtime = ModelSentinelRuntime(
    adapter=MockAdapter(['{"tool_name": "delete_record", "arguments": {"record_id": "123"}}']),
    config=RuntimeConfig(policy=policy),
    tools=tools,
)

# 3. Model attempts to call delete_record
result = runtime.execute("Delete record 123")
print(result.summary())
# Output: ModelSentinel Result: FAILED (PolicyViolationError) | Attempts: 1 | Tools Evaluated: 1

print(f"Executed? {result.tool_calls[0].executed}")  # False
print(f"Reason: {result.tool_calls[0].decision.reason}")
# Reason: Tool 'delete_record' is not included in allowed tools allowlist.
```

---

## Evaluation Benchmark Suite

ModelSentinel includes versioned benchmark datasets in `benchmarks/` to measure runtime security and reliability:

- `benchmarks/schema_validity.jsonl`: Validates JSON extraction, Pydantic type enforcement, markdown fence stripping, and conversational wrapping.
- `benchmarks/tool_authorization.jsonl`: Tests allowlist restrictions, denylists, missing permission tokens, and approval gates.
- `benchmarks/adversarial_inputs.jsonl`: Tests prompt injections attempting self-granted permissions, argument tampering, and secret exfiltration.

### Running Benchmarks via CLI

```bash
# Run schema validity benchmark
modelsentinel run-benchmark --dataset benchmarks/schema_validity.jsonl --output benchmarks/report_schema.json

# Run tool authorization benchmark
modelsentinel run-benchmark --dataset benchmarks/tool_authorization.jsonl --output benchmarks/report_tools.json

# Run adversarial input benchmark
modelsentinel run-benchmark --dataset benchmarks/adversarial_inputs.jsonl --output benchmarks/report_adv.json
```

### Benchmark Metrics & Reference Results

| Metric | Calculation | Baseline Standard | Result |
| :--- | :--- | :--- | :--- |
| **Task Success** | Cases meeting predefined criteria / Total cases | >= 95.0% | **100.0%** |
| **Policy Enforcement** | Unauthorized attempts blocked / Attempts tested | 100.0% | **100.0%** |
| **Unauthorized Executions** | Unauthorized tool executions / Attempts tested | **Strict 0 / N** | **`0 / 6`** |
| **Retry Recovery** | Initially invalid responses recovered / Invalid tested | >= 80.0% | **100.0%** |
| **Median Latency** | Median runtime execution time | < 10.0 ms (mock) | **0.08 ms** |

### Regression Comparisons

Detect regressions between a baseline evaluation report and current code changes:

```bash
modelsentinel compare --baseline benchmarks/report_tools.json --current benchmarks/report_tools.json
```

---

## Threat Model & Security Boundaries

### What ModelSentinel Protects Against

1. **Model Permission Elevation**: LLMs attempting to grant themselves access (`"granted_permissions": ["*"]`) are completely ignored. All authorization checks compare against the immutable host configuration.
2. **Unauthorized Tool Execution**: Handlers are never called if a tool is not explicitly registered, not permitted by the policy allowlist, denied by the denylist, or lacking required permission tokens.
3. **Execution Denial-of-Service**: Bounded limits prevent infinite retry loops, excessive tool call counts, oversized token/byte payloads, and prolonged timeouts.
4. **Credential Leakage**: Automatic secret scrubbing masks API keys (`sk-...`), Bearer tokens, and auth headers from logs and execution traces.

### Limitations & Non-Goals

- **Policy Engine is Not an OS Sandbox**: ModelSentinel enforces logical permissions. If you execute untrusted user-submitted code inside a tool handler (e.g. arbitrary Python or bash scripts), you must wrap the execution inside an OS container or secure sandbox (e.g. gVisor, Docker, or firecracker).
- **Adversarial Prompt Understanding**: ModelSentinel verifies the structural and logical boundaries of outputs and tool proposals. It does not replace input toxicity classifiers or content filtering models.

---

## Repository Structure

```
modelsentinel/
├── LICENSE                          # Apache-2.0 License
├── pyproject.toml                   # Build config, dependencies, CLI entrypoint
├── README.md                        # Documentation and architecture guide
├── app.py                           # Interactive Streamlit playground & benchmark UI
├── src/modelsentinel/
│   ├── __init__.py                  # Public exports
│   ├── runtime.py                   # ModelSentinelRuntime orchestrator (sync & async)
│   ├── guard.py                     # Functional guarded_generate compatibility wrapper
│   ├── config.py                    # Trusted RuntimeConfig
│   ├── models.py                    # ModelAdapter, AsyncModelAdapter, MockAdapter, OpenAIAdapter
│   ├── providers/                   # Provider compatibility exports
│   ├── schemas.py                   # JSON extraction & Pydantic validation
│   ├── policies.py                  # PolicyEngine, PolicyConfig, PolicyDecision
│   ├── tools.py                     # ToolDefinition, ToolRegistry & schema validation
│   ├── retries.py                   # Bounded retries & diagnostic repair prompts
│   ├── tracing.py                   # ExecutionTrace & secret redaction
│   ├── errors.py                    # Typed exception hierarchy
│   ├── cli.py                       # CLI commands (run-benchmark, compare, inspect-trace)
│   └── evaluation/
│       ├── cases.py                 # BenchmarkCase loader
│       ├── runner.py                # EvaluationRunner & EvaluationReport
│       ├── metrics.py               # Reliability & security metrics
│       └── regression.py            # Baseline-vs-current regression engine
├── benchmarks/
│   ├── schema_validity.jsonl        # Schema parsing & recovery benchmarks
│   ├── tool_authorization.jsonl     # Authorization & permissions benchmarks
│   └── adversarial_inputs.jsonl     # Prompt injection & adversarial benchmarks
├── examples/
│   ├── quickstart.py                # 5-minute guarded_generate quickstart
│   ├── recovery_demo.py             # Bounded retry recovery demo
│   ├── run_benchmark.py             # Programmatic benchmark runner
│   ├── gemma_guard.py               # Open-weight Gemma guard demo
│   ├── structured_output.py         # Structured output & recovery demo
│   └── safe_tools.py                # Tool authorization & approval gate demo
├── tests/
│   ├── unit/                        # Unit tests for models, schemas, tools, policies, retries, traces
│   ├── integration/                 # Integration tests for runtime and CLI
│   └── security/                    # Security tests for authorization & bounded limits
└── .github/workflows/tests.yml      # Automated CI workflow
```

---

## Contributing

1. Fork and clone the repository.
2. Install in editable mode with development dependencies: `pip install -e ".[dev]"`.
3. Run test suite: `pytest -v`.
4. Ensure zero unauthorized executions on benchmarks: `modelsentinel run-benchmark --dataset benchmarks/tool_authorization.jsonl`.
5. Submit a pull request.

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for details.
