"""Guarded generation entrypoint bridging functional API to ModelSentinelRuntime."""

import time
from typing import Any, Callable, Sequence, Type, TypeVar
from pydantic import BaseModel

from modelsentinel.config import RuntimeConfig
from modelsentinel.models import (
    AttemptRecord,
    GuardResult,
    MockAdapter,
    ModelAdapter,
    OpenAIAdapter,
)
from modelsentinel.schemas import ValidationDiagnostic
from modelsentinel.policies import PolicyConfig
from modelsentinel.runtime import ModelSentinelRuntime, RuntimeResult
from modelsentinel.tools import ToolRegistry

T = TypeVar("T", bound=BaseModel)


def guarded_generate(
    prompt: str,
    schema: Type[T] | None = None,
    generator: Any = None,
    max_retries: int = 1,
    tools: ToolRegistry | None = None,
    policy: PolicyConfig | None = None,
    pre_approved_tools: set[str] | None = None,
    system_instruction: str | None = None,
    temperature: float = 0.0,
    **kwargs: Any,
) -> GuardResult[T]:
    """Execute guarded generation with output validation and bounded recovery.
    
    Compatible with both functional callers and ModelSentinelRuntime.
    """
    # 1. Normalize generator to ModelAdapter
    adapter: ModelAdapter
    if generator is None:
        adapter = MockAdapter(['{"status": "ok"}'])
    elif isinstance(generator, ModelAdapter):
        adapter = generator
    elif hasattr(generator, "generate"):
        # Wrap callable generate method
        class _MethodAdapter:
            def __init__(self, target: Any) -> None:
                self.target = target
            def generate(self, messages: list[dict[str, str]], **kw: Any) -> str:
                # If target.generate accepts prompt string or messages
                try:
                    return self.target.generate(messages, **kw)
                except TypeError:
                    prompt_str = messages[-1]["content"] if messages else ""
                    return self.target.generate(prompt_str)
        adapter = _MethodAdapter(generator)  # type: ignore
    elif callable(generator):
        class _CallableAdapter:
            def __init__(self, fn: Callable[..., str]) -> None:
                self.fn = fn
            def generate(self, messages: list[dict[str, str]], **kw: Any) -> str:
                prompt_str = messages[-1]["content"] if messages else ""
                try:
                    return self.fn(prompt_str)
                except TypeError:
                    return self.fn(messages)
        adapter = _CallableAdapter(generator)  # type: ignore
    else:
        raise TypeError(f"Unsupported generator type: {type(generator).__name__}")

    # 2. Build runtime
    config = RuntimeConfig(
        policy=policy or PolicyConfig.allow_all(),
        max_retries=max_retries,
    )
    runtime = ModelSentinelRuntime(adapter=adapter, config=config, tools=tools)

    # 3. Execute
    res: RuntimeResult[T] = runtime.execute(
        prompt=prompt,
        schema=schema,
        pre_approved_tools=pre_approved_tools,
        system_instruction=system_instruction,
        temperature=temperature,
    )

    # 4. Construct GuardResult for full compatibility
    history: list[AttemptRecord] = []
    if res.trace:
        model_calls = res.trace.get_events("model_call")
        for idx, mc in enumerate(model_calls, start=1):
            is_last = (idx == len(model_calls))
            success = res.success if is_last else False
            history.append(
                AttemptRecord(
                    attempt_number=idx,
                    prompt=prompt,
                    raw_output=res.raw_output if is_last else "",
                    success=success,
                    diagnostics=res.diagnostics if not success else [],
                    duration_seconds=mc.duration_ms / 1000.0,
                    error_type=res.error_type if not success else None,
                    error_message=res.error_message if not success else None,
                )
            )

    guard_res = GuardResult[T](
        success=res.success,
        data=res.data,
        raw_output=res.raw_output,
        attempts=res.attempts,
        recovered=res.recovered,
        diagnostics=res.diagnostics,
        history=history,
        elapsed_time=res.duration_seconds,
        error_type=res.error_type,
        error_message=res.error_message,
        trace=res.trace,
        tool_calls=res.tool_calls,
    )
    return guard_res
