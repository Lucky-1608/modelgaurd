"""Deterministic mock generator for CI, unit testing, and reproducible evaluations.

Allows specifying sequences of responses, error injections, and call assertions
without requiring an internet connection or paid API keys.
"""

import time
from typing import Any, Callable, Dict, List, Optional, Union


class MockGenerator:
    """Deterministic generator for testing and reproducible evaluation."""

    def __init__(
        self,
        responses: Optional[List[Union[str, Exception]]] = None,
        handler: Optional[Callable[[str, int], Union[str, Exception]]] = None,
        latency_seconds: float = 0.0,
    ) -> None:
        """Initialize MockGenerator.

        Parameters
        ----------
        responses:
            Ordered sequence of responses (strings) or exceptions to return/raise.
        handler:
            Optional dynamic function (prompt: str, call_index: int) -> str | Exception.
        latency_seconds:
            Optional simulated latency per generation call.
        """
        self.responses: List[Union[str, Exception]] = list(responses or [])
        self.handler = handler
        self.latency_seconds = latency_seconds
        self.calls: List[Dict[str, Any]] = []

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Execute mock generation step."""
        call_index = len(self.calls)

        if self.latency_seconds > 0:
            time.sleep(self.latency_seconds)

        if self.handler is not None:
            result = self.handler(prompt, call_index)
        elif self.responses:
            if call_index < len(self.responses):
                result = self.responses[call_index]
            else:
                result = self.responses[-1]  # repeat last response
        else:
            result = "{}"

        self.calls.append({
            "call_index": call_index,
            "prompt": prompt,
            "kwargs": kwargs,
            "result": str(result) if not isinstance(result, Exception) else f"Exception: {result}",
        })

        if isinstance(result, Exception):
            raise result

        return result

    def reset(self) -> None:
        """Reset recorded calls."""
        self.calls.clear()

    @property
    def call_count(self) -> int:
        """Number of times generate was invoked."""
        return len(self.calls)
