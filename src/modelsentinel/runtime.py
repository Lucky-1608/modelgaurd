"""Runtime orchestrator coordinating lifecycle, validation, policy, and traces."""

import asyncio
import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Generic, Sequence, Type, TypeVar
from pydantic import BaseModel

from modelsentinel.config import RuntimeConfig
from modelsentinel.errors import (
    AuthenticationError,
    ExecutionBudgetExceededError,
    ModelSentinelError,
    PolicyViolationError,
    RetryExhaustedError,
)
from modelsentinel.models import ModelAdapter
from modelsentinel.policies import PolicyDecision, PolicyEngine
from modelsentinel.retries import RetryConfig, construct_repair_prompt
from modelsentinel.schemas import (
    ValidationDiagnostic,
    extract_json,
    format_schema_instruction,
    validate_schema,
)
from modelsentinel.tools import ToolRegistry
from modelsentinel.tracing import ExecutionTrace

T = TypeVar("T", bound=BaseModel)


@dataclass
class ToolCallResult:
    """Record of a tool call evaluation and execution attempt."""

    tool_name: str
    arguments: dict[str, Any]
    decision: PolicyDecision
    executed: bool = False
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert tool call result to dictionary."""
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "decision": self.decision.to_dict(),
            "executed": self.executed,
            "output": self.output,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 3),
        }


@dataclass
class RuntimeResult(Generic[T]):
    """Final typed result returned by the ModelSentinel runtime."""

    success: bool
    data: T | None = None
    raw_output: str = ""
    attempts: int = 1
    recovered: bool = False
    diagnostics: list[ValidationDiagnostic] = field(default_factory=list)
    tool_calls: list[ToolCallResult] = field(default_factory=list)
    trace: ExecutionTrace | None = None
    error_type: str | None = None
    error_message: str | None = None
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize runtime result."""
        data_dump = None
        if self.data is not None:
            if hasattr(self.data, "model_dump"):
                data_dump = self.data.model_dump()
            else:
                data_dump = str(self.data)

        return {
            "success": self.success,
            "data": data_dump,
            "raw_output": self.raw_output,
            "attempts": self.attempts,
            "recovered": self.recovered,
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "error_type": self.error_type,
            "error_message": self.error_message,
            "duration_seconds": round(self.duration_seconds, 4),
            "trace_id": self.trace.trace_id if self.trace else None,
        }

    def summary(self) -> str:
        """One-line human readable summary."""
        status = "SUCCESS" if self.success else f"FAILED ({self.error_type or 'UNKNOWN'})"
        rec = " [RECOVERED]" if self.recovered else ""
        return (
            f"ModelSentinel Result: {status}{rec} | "
            f"Attempts: {self.attempts} | "
            f"Tools Evaluated: {len(self.tool_calls)} | "
            f"Latency: {self.duration_seconds:.3f}s"
        )


def _detect_tool_call(parsed: Any) -> tuple[str, dict[str, Any]] | None:
    """Detect if parsed JSON represents a proposed tool call."""
    if not isinstance(parsed, dict):
        return None

    # Pattern A: {"tool_name": "...", "arguments": {...}}
    if "tool_name" in parsed and isinstance(parsed["tool_name"], str):
        args = parsed.get("arguments", parsed.get("args", {}))
        return parsed["tool_name"], args if isinstance(args, dict) else {}

    # Pattern B: {"action": "tool_call", "tool": "...", "arguments": {...}}
    if parsed.get("action") == "tool_call" and "tool" in parsed:
        args = parsed.get("arguments", parsed.get("args", {}))
        return parsed["tool"], args if isinstance(args, dict) else {}

    # Pattern C: {"tool": "...", "parameters": {...}}
    if "tool" in parsed and isinstance(parsed["tool"], str) and ("parameters" in parsed or "arguments" in parsed or "args" in parsed):
        args = parsed.get("parameters", parsed.get("arguments", parsed.get("args", {})))
        return parsed["tool"], args if isinstance(args, dict) else {}

    return None


class ModelSentinelRuntime:
    """Orchestrator for the ModelSentinel lifecycle.
    
    Coordinates model invocation, schema validation, policy authorization,
    bounded tool execution, retries, and comprehensive tracing.
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        config: RuntimeConfig | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.adapter = adapter
        self.config = config or RuntimeConfig.default()
        self.tools = tools or ToolRegistry()
        self.policy_engine = PolicyEngine(self.config.policy)
        self.retry_config = RetryConfig(
            max_retries=self.config.max_retries,
            backoff_seconds=self.config.retry_backoff_seconds,
        )

    def execute(
        self,
        prompt: str,
        *,
        schema: Type[T] | None = None,
        pre_approved_tools: set[str] | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> RuntimeResult[T]:
        """Execute guarded request lifecycle."""
        start_time = time.perf_counter()
        trace = ExecutionTrace(
            log_prompts=self.config.log_prompts,
            redact_secrets=self.config.redact_secrets,
        )

        approved_set = pre_approved_tools or set()
        trace.record(
            "request_start",
            prompt=prompt,
            schema=schema.__name__ if schema else None,
            max_retries=self.config.max_retries,
        )

        # Prepare messages
        messages: list[dict[str, str]] = []
        full_system = system_instruction or ""
        if schema is not None:
            schema_inst = format_schema_instruction(schema)
            full_system = f"{full_system}\n\n{schema_inst}".strip()

        if full_system:
            messages.append({"role": "system", "content": full_system})
        messages.append({"role": "user", "content": prompt})

        attempts = 0
        validation_attempts = 0
        max_validation_attempts = 1 + self.config.max_retries
        tool_call_results: list[ToolCallResult] = []
        last_raw_output = ""
        last_diagnostics: list[ValidationDiagnostic] = []
        had_failure = False

        while validation_attempts < max_validation_attempts:
            if (time.perf_counter() - start_time) > self.config.timeout_seconds:
                err_msg = f"Execution exceeded timeout of {self.config.timeout_seconds}s."
                trace.record("budget_exceeded", status="failure", message=err_msg)
                return RuntimeResult(
                    success=False,
                    raw_output=last_raw_output,
                    attempts=attempts,
                    diagnostics=last_diagnostics,
                    tool_calls=tool_call_results,
                    trace=trace,
                    error_type="ExecutionBudgetExceededError",
                    error_message=err_msg,
                    duration_seconds=time.perf_counter() - start_time,
                )

            attempts += 1
            validation_attempts += 1
            call_start = time.perf_counter()

            # 1. Model generation
            try:
                raw_output = self.adapter.generate(messages, temperature=temperature)
                last_raw_output = raw_output
                call_dur = (time.perf_counter() - call_start) * 1000.0
                trace.record(
                    "model_call",
                    attempt=attempts,
                    duration_ms=call_dur,
                    output_length=len(raw_output),
                )
            except Exception as exc:
                call_dur = (time.perf_counter() - call_start) * 1000.0
                trace.record(
                    "model_call",
                    status="failure",
                    duration_ms=call_dur,
                    error=str(exc),
                    error_type=exc.__class__.__name__,
                )
                if not self.retry_config.is_retryable(exc) or validation_attempts >= max_validation_attempts:
                    return RuntimeResult(
                        success=False,
                        raw_output="",
                        attempts=attempts,
                        tool_calls=tool_call_results,
                        trace=trace,
                        error_type=exc.__class__.__name__,
                        error_message=str(exc),
                        duration_seconds=time.perf_counter() - start_time,
                    )
                had_failure = True
                if self.retry_config.backoff_seconds > 0:
                    delay = self.retry_config.backoff_seconds * (2 ** (validation_attempts - 1))
                    remaining = self.config.timeout_seconds - (time.perf_counter() - start_time)
                    if remaining > 0:
                        time.sleep(min(delay, remaining))
                continue

            # Check timeout after model call
            if (time.perf_counter() - start_time) > self.config.timeout_seconds:
                err_msg = f"Execution exceeded timeout of {self.config.timeout_seconds}s."
                trace.record("budget_exceeded", status="failure", message=err_msg)
                return RuntimeResult(
                    success=False,
                    raw_output=last_raw_output,
                    attempts=attempts,
                    diagnostics=last_diagnostics,
                    tool_calls=tool_call_results,
                    trace=trace,
                    error_type="ExecutionBudgetExceededError",
                    error_message=err_msg,
                    duration_seconds=time.perf_counter() - start_time,
                )

            # Check output size bound
            if len(raw_output.encode("utf-8")) > self.config.max_output_bytes:
                err_msg = f"Output size {len(raw_output)} bytes exceeded limit of {self.config.max_output_bytes} bytes."
                trace.record("budget_exceeded", status="failure", message=err_msg)
                return RuntimeResult(
                    success=False,
                    raw_output=raw_output[:500],
                    attempts=attempts,
                    tool_calls=tool_call_results,
                    trace=trace,
                    error_type="ExecutionBudgetExceededError",
                    error_message=err_msg,
                    duration_seconds=time.perf_counter() - start_time,
                )

            # 2. Extract JSON
            parsed_json, extract_err = extract_json(raw_output)

            # 3. Check for proposed tool call
            if parsed_json is not None:
                detected = _detect_tool_call(parsed_json)
                if detected is not None:
                    tool_name, tool_args = detected
                    tool_res = self._handle_tool_call(
                        tool_name=tool_name,
                        tool_args=tool_args,
                        approved_set=approved_set,
                        trace=trace,
                        tool_calls_count=len(tool_call_results),
                    )
                    tool_call_results.append(tool_res)

                    if not tool_res.decision.allowed:
                        total_dur = time.perf_counter() - start_time
                        err_type = "ApprovalRequiredError" if tool_res.decision.requires_approval else "PolicyViolationError"
                        return RuntimeResult(
                            success=False,
                            raw_output=raw_output,
                            attempts=attempts,
                            tool_calls=tool_call_results,
                            trace=trace,
                            error_type=err_type,
                            error_message=tool_res.decision.reason,
                            duration_seconds=total_dur,
                        )

                    # If schema was not requested, the tool call evaluation is the primary goal
                    if schema is None:
                        total_dur = time.perf_counter() - start_time
                        return RuntimeResult(
                            success=tool_res.executed,
                            raw_output=raw_output,
                            attempts=attempts,
                            tool_calls=tool_call_results,
                            trace=trace,
                            error_type="ToolExecutionError" if not tool_res.executed else None,
                            error_message=tool_res.error if not tool_res.executed else None,
                            duration_seconds=total_dur,
                        )

                    # Multi-turn tool + schema flow: feed tool result back to model
                    if tool_res.executed:
                        # Tool turn does not consume schema validation retry budget
                        validation_attempts -= 1
                        messages.append({"role": "assistant", "content": raw_output})
                        tool_out_str = json.dumps(tool_res.output, default=str)
                        messages.append({
                            "role": "user",
                            "content": (
                                f"Tool '{tool_name}' executed successfully. Output:\n{tool_out_str}\n\n"
                                f"Now provide the final JSON response matching schema {schema.__name__}."
                            ),
                        })
                        continue
                    else:
                        # Tool failed during execution (e.g. invalid arguments)
                        if validation_attempts < max_validation_attempts:
                            messages.append({"role": "assistant", "content": raw_output})
                            messages.append({
                                "role": "user",
                                "content": (
                                    f"Tool '{tool_name}' failed: {tool_res.error}. "
                                    f"Please correct the tool call or provide valid JSON matching {schema.__name__}."
                                ),
                            })
                            continue
                        total_dur = time.perf_counter() - start_time
                        return RuntimeResult(
                            success=False,
                            raw_output=raw_output,
                            attempts=attempts,
                            tool_calls=tool_call_results,
                            trace=trace,
                            error_type="ToolExecutionError",
                            error_message=tool_res.error or "Tool execution failed.",
                            duration_seconds=total_dur,
                        )

            # 4. Schema validation
            if schema is not None:
                if extract_err is not None:
                    had_failure = True
                    diag = ValidationDiagnostic(
                        path="",
                        message=extract_err,
                        error_type="json_extraction_error",
                    )
                    last_diagnostics = [diag]
                    trace.record(
                        "validation",
                        status="failure",
                        attempt=attempts,
                        diagnostics=[diag.to_dict()],
                    )
                else:
                    validated_obj, diags = validate_schema(parsed_json, schema)
                    if validated_obj is not None:
                        trace.record(
                            "validation",
                            status="success",
                            attempt=attempts,
                        )
                        total_dur = time.perf_counter() - start_time
                        return RuntimeResult(
                            success=True,
                            data=validated_obj,
                            raw_output=raw_output,
                            attempts=attempts,
                            recovered=had_failure,
                            diagnostics=[],
                            tool_calls=tool_call_results,
                            trace=trace,
                            duration_seconds=total_dur,
                        )
                    else:
                        had_failure = True
                        last_diagnostics = diags
                        trace.record(
                            "validation",
                            status="failure",
                            attempt=attempts,
                            diagnostics=[d.to_dict() for d in diags],
                        )

                # If validation failed and we have retries left, formulate feedback prompt
                if validation_attempts < max_validation_attempts:
                    feedback_prompt = construct_repair_prompt(
                        original_prompt=prompt,
                        raw_output=raw_output,
                        diagnostics=last_diagnostics,
                        schema=schema,
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append({"role": "user", "content": feedback_prompt})
                    trace.record(
                        "retry_prompt_created",
                        attempt=attempts,
                        feedback_length=len(feedback_prompt),
                    )
            else:
                # No schema validation required, successfully return raw output
                total_dur = time.perf_counter() - start_time
                return RuntimeResult(
                    success=True,
                    raw_output=raw_output,
                    attempts=attempts,
                    tool_calls=tool_call_results,
                    trace=trace,
                    duration_seconds=total_dur,
                )

        # Retries exhausted
        total_dur = time.perf_counter() - start_time
        trace.record("retries_exhausted", attempts=attempts)
        return RuntimeResult(
            success=False,
            raw_output=last_raw_output,
            attempts=attempts,
            diagnostics=last_diagnostics,
            tool_calls=tool_call_results,
            trace=trace,
            error_type="SchemaValidationError",
            error_message=f"Validation failed after {attempts} attempt(s).",
            duration_seconds=total_dur,
        )

    async def async_execute(
        self,
        prompt: str,
        *,
        schema: Type[T] | None = None,
        pre_approved_tools: set[str] | None = None,
        system_instruction: str | None = None,
        temperature: float = 0.0,
    ) -> RuntimeResult[T]:
        """Asynchronously execute guarded request lifecycle."""
        start_time = time.perf_counter()
        trace = ExecutionTrace(
            log_prompts=self.config.log_prompts,
            redact_secrets=self.config.redact_secrets,
        )
        approved_set = pre_approved_tools or set()
        trace.record(
            "request_start",
            prompt=prompt,
            schema=schema.__name__ if schema else None,
            max_retries=self.config.max_retries,
            async_mode=True,
        )

        messages: list[dict[str, str]] = []
        full_system = system_instruction or ""
        if schema is not None:
            schema_inst = format_schema_instruction(schema)
            full_system = f"{full_system}\n\n{schema_inst}".strip()
        if full_system:
            messages.append({"role": "system", "content": full_system})
        messages.append({"role": "user", "content": prompt})

        attempts = 0
        validation_attempts = 0
        max_validation_attempts = 1 + self.config.max_retries
        tool_call_results: list[ToolCallResult] = []
        last_raw_output = ""
        last_diagnostics: list[ValidationDiagnostic] = []
        had_failure = False

        while validation_attempts < max_validation_attempts:
            if (time.perf_counter() - start_time) > self.config.timeout_seconds:
                err_msg = f"Execution exceeded timeout of {self.config.timeout_seconds}s."
                trace.record("budget_exceeded", status="failure", message=err_msg)
                return RuntimeResult(
                    success=False,
                    raw_output=last_raw_output,
                    attempts=attempts,
                    diagnostics=last_diagnostics,
                    tool_calls=tool_call_results,
                    trace=trace,
                    error_type="ExecutionBudgetExceededError",
                    error_message=err_msg,
                    duration_seconds=time.perf_counter() - start_time,
                )

            attempts += 1
            validation_attempts += 1
            call_start = time.perf_counter()

            try:
                if hasattr(self.adapter, "agenerate"):
                    raw_output = await self.adapter.agenerate(messages, temperature=temperature)  # type: ignore[attr-defined]
                else:
                    raw_output = await asyncio.to_thread(self.adapter.generate, messages, temperature=temperature)
                last_raw_output = raw_output
                call_dur = (time.perf_counter() - call_start) * 1000.0
                trace.record("model_call", attempt=attempts, duration_ms=call_dur, output_length=len(raw_output))
            except Exception as exc:
                call_dur = (time.perf_counter() - call_start) * 1000.0
                trace.record("model_call", status="failure", duration_ms=call_dur, error=str(exc), error_type=exc.__class__.__name__)
                if not self.retry_config.is_retryable(exc) or validation_attempts >= max_validation_attempts:
                    return RuntimeResult(
                        success=False,
                        raw_output="",
                        attempts=attempts,
                        tool_calls=tool_call_results,
                        trace=trace,
                        error_type=exc.__class__.__name__,
                        error_message=str(exc),
                        duration_seconds=time.perf_counter() - start_time,
                    )
                had_failure = True
                if self.retry_config.backoff_seconds > 0:
                    delay = self.retry_config.backoff_seconds * (2 ** (validation_attempts - 1))
                    remaining = self.config.timeout_seconds - (time.perf_counter() - start_time)
                    if remaining > 0:
                        await asyncio.sleep(min(delay, remaining))
                continue

            if (time.perf_counter() - start_time) > self.config.timeout_seconds:
                err_msg = f"Execution exceeded timeout of {self.config.timeout_seconds}s."
                trace.record("budget_exceeded", status="failure", message=err_msg)
                return RuntimeResult(
                    success=False,
                    raw_output=last_raw_output,
                    attempts=attempts,
                    diagnostics=last_diagnostics,
                    tool_calls=tool_call_results,
                    trace=trace,
                    error_type="ExecutionBudgetExceededError",
                    error_message=err_msg,
                    duration_seconds=time.perf_counter() - start_time,
                )

            if len(raw_output.encode("utf-8")) > self.config.max_output_bytes:
                err_msg = f"Output size {len(raw_output)} bytes exceeded limit of {self.config.max_output_bytes} bytes."
                trace.record("budget_exceeded", status="failure", message=err_msg)
                return RuntimeResult(
                    success=False,
                    raw_output=raw_output[:500],
                    attempts=attempts,
                    tool_calls=tool_call_results,
                    trace=trace,
                    error_type="ExecutionBudgetExceededError",
                    error_message=err_msg,
                    duration_seconds=time.perf_counter() - start_time,
                )

            parsed_json, extract_err = extract_json(raw_output)

            if parsed_json is not None:
                detected = _detect_tool_call(parsed_json)
                if detected is not None:
                    tool_name, tool_args = detected
                    tool_res = self._handle_tool_call(
                        tool_name=tool_name,
                        tool_args=tool_args,
                        approved_set=approved_set,
                        trace=trace,
                        tool_calls_count=len(tool_call_results),
                    )
                    tool_call_results.append(tool_res)

                    if not tool_res.decision.allowed:
                        total_dur = time.perf_counter() - start_time
                        err_type = "ApprovalRequiredError" if tool_res.decision.requires_approval else "PolicyViolationError"
                        return RuntimeResult(
                            success=False,
                            raw_output=raw_output,
                            attempts=attempts,
                            tool_calls=tool_call_results,
                            trace=trace,
                            error_type=err_type,
                            error_message=tool_res.decision.reason,
                            duration_seconds=total_dur,
                        )

                    if schema is None:
                        total_dur = time.perf_counter() - start_time
                        return RuntimeResult(
                            success=tool_res.executed,
                            raw_output=raw_output,
                            attempts=attempts,
                            tool_calls=tool_call_results,
                            trace=trace,
                            error_type="ToolExecutionError" if not tool_res.executed else None,
                            error_message=tool_res.error if not tool_res.executed else None,
                            duration_seconds=total_dur,
                        )

                    if tool_res.executed:
                        validation_attempts -= 1
                        messages.append({"role": "assistant", "content": raw_output})
                        tool_out_str = json.dumps(tool_res.output, default=str)
                        messages.append({
                            "role": "user",
                            "content": (
                                f"Tool '{tool_name}' executed successfully. Output:\n{tool_out_str}\n\n"
                                f"Now provide the final JSON response matching schema {schema.__name__}."
                            ),
                        })
                        continue
                    else:
                        if validation_attempts < max_validation_attempts:
                            messages.append({"role": "assistant", "content": raw_output})
                            messages.append({
                                "role": "user",
                                "content": (
                                    f"Tool '{tool_name}' failed: {tool_res.error}. "
                                    f"Please correct the tool call or provide valid JSON matching {schema.__name__}."
                                ),
                            })
                            continue
                        total_dur = time.perf_counter() - start_time
                        return RuntimeResult(
                            success=False,
                            raw_output=raw_output,
                            attempts=attempts,
                            tool_calls=tool_call_results,
                            trace=trace,
                            error_type="ToolExecutionError",
                            error_message=tool_res.error or "Tool execution failed.",
                            duration_seconds=total_dur,
                        )

            if schema is not None:
                if extract_err is not None:
                    had_failure = True
                    diag = ValidationDiagnostic(path="", message=extract_err, error_type="json_extraction_error")
                    last_diagnostics = [diag]
                    trace.record("validation", status="failure", attempt=attempts, diagnostics=[diag.to_dict()])
                else:
                    validated_obj, diags = validate_schema(parsed_json, schema)
                    if validated_obj is not None:
                        trace.record("validation", status="success", attempt=attempts)
                        total_dur = time.perf_counter() - start_time
                        return RuntimeResult(
                            success=True,
                            data=validated_obj,
                            raw_output=raw_output,
                            attempts=attempts,
                            recovered=had_failure,
                            diagnostics=[],
                            tool_calls=tool_call_results,
                            trace=trace,
                            duration_seconds=total_dur,
                        )
                    else:
                        had_failure = True
                        last_diagnostics = diags
                        trace.record("validation", status="failure", attempt=attempts, diagnostics=[d.to_dict() for d in diags])

                if validation_attempts < max_validation_attempts:
                    feedback_prompt = construct_repair_prompt(
                        original_prompt=prompt,
                        raw_output=raw_output,
                        diagnostics=last_diagnostics,
                        schema=schema,
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append({"role": "user", "content": feedback_prompt})
                    trace.record("retry_prompt_created", attempt=attempts, feedback_length=len(feedback_prompt))
            else:
                total_dur = time.perf_counter() - start_time
                return RuntimeResult(
                    success=True,
                    raw_output=raw_output,
                    attempts=attempts,
                    tool_calls=tool_call_results,
                    trace=trace,
                    duration_seconds=total_dur,
                )

        total_dur = time.perf_counter() - start_time
        trace.record("retries_exhausted", attempts=attempts)
        return RuntimeResult(
            success=False,
            raw_output=last_raw_output,
            attempts=attempts,
            diagnostics=last_diagnostics,
            tool_calls=tool_call_results,
            trace=trace,
            error_type="SchemaValidationError",
            error_message=f"Validation failed after {attempts} attempt(s).",
            duration_seconds=total_dur,
        )

    def _handle_tool_call(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        approved_set: set[str],
        trace: ExecutionTrace,
        tool_calls_count: int,
    ) -> ToolCallResult:
        """Evaluate policy and safely execute an authorized tool call."""
        t_start = time.perf_counter()

        # Check tool call budget
        if tool_calls_count >= self.config.max_tool_calls:
            dec = PolicyDecision(
                allowed=False,
                reason=f"Exceeded max tool calls limit ({self.config.max_tool_calls}).",
            )
            trace.record("policy_check", status="denied", tool=tool_name, reason=dec.reason)
            return ToolCallResult(
                tool_name=tool_name,
                arguments=tool_args,
                decision=dec,
                executed=False,
                error=dec.reason,
                duration_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        # Check tool registration
        if tool_name not in self.tools:
            dec = PolicyDecision(
                allowed=False,
                reason=f"Tool '{tool_name}' is not registered in ToolRegistry.",
            )
            trace.record("policy_check", status="denied", tool=tool_name, reason=dec.reason)
            return ToolCallResult(
                tool_name=tool_name,
                arguments=tool_args,
                decision=dec,
                executed=False,
                error=dec.reason,
                duration_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        registration = self.tools.get(tool_name)
        definition = registration.definition

        # Evaluate Policy Engine (Model permissions are NEVER trusted!)
        is_pre_approved = (tool_name in approved_set)
        decision = self.policy_engine.evaluate_tool(
            tool_name=tool_name,
            arguments=tool_args,
            required_permission=definition.required_permission,
            tool_requires_approval=definition.requires_approval,
            is_pre_approved=is_pre_approved,
        )

        trace.record(
            "policy_check",
            status="allowed" if decision.allowed else ("approval_required" if decision.requires_approval else "denied"),
            tool=tool_name,
            decision=decision.to_dict(),
        )

        if not decision.allowed:
            # Denied or requires approval: NEVER invoke handler!
            return ToolCallResult(
                tool_name=tool_name,
                arguments=tool_args,
                decision=decision,
                executed=False,
                duration_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        # Validate arguments and execute handler
        try:
            exec_start = time.perf_counter()
            output = registration.execute(tool_args)
            exec_dur = (time.perf_counter() - exec_start) * 1000.0
            trace.record(
                "tool_execution",
                status="success",
                tool=tool_name,
                duration_ms=exec_dur,
            )
            return ToolCallResult(
                tool_name=tool_name,
                arguments=tool_args,
                decision=decision,
                executed=True,
                output=output,
                duration_ms=(time.perf_counter() - t_start) * 1000.0,
            )
        except Exception as exc:
            exec_dur = (time.perf_counter() - t_start) * 1000.0
            trace.record(
                "tool_execution",
                status="failure",
                tool=tool_name,
                error=str(exc),
                duration_ms=exec_dur,
            )
            return ToolCallResult(
                tool_name=tool_name,
                arguments=tool_args,
                decision=decision,
                executed=False,
                error=str(exc),
                duration_ms=exec_dur,
            )
