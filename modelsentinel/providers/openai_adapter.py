"""OpenAI-compatible model provider adapter for ModelSentinel.

Interfaces with OpenAI, Ollama, vLLM, Groq, Together AI, or any standard
OpenAI chat completions API endpoint while strictly safeguarding credentials.
"""

import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

# Load local environment if available
load_dotenv()

try:
    import openai
    from openai import OpenAI
except ImportError:
    openai = None
    OpenAI = None

from modelsentinel.exceptions import (
    AuthenticationError,
    ProviderError,
)
from modelsentinel.providers.base import BaseGenerator


def _mask_secret(secret: Optional[str]) -> str:
    """Safely mask API key for logging or representation."""
    if not secret:
        return "[NOT SET]"
    if len(secret) <= 8:
        return "****"
    return f"{secret[:3]}...{secret[-4:]}"


class OpenAIAdapter:
    """Adapter for hosted OpenAI-compatible chat completion models."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        """Initialize the OpenAI-compatible adapter.

        Parameters
        ----------
        api_key:
            API key string. Defaults to OPENAI_API_KEY environment variable.
        base_url:
            API endpoint base URL. Defaults to OPENAI_BASE_URL environment variable or OpenAI default.
        model:
            Target model name. Defaults to MODELSENTINEL_DEFAULT_MODEL or 'gpt-4o-mini'.
        timeout:
            Request timeout in seconds.
        """
        if OpenAI is None:
            raise ImportError(
                "The 'openai' package is required to use OpenAIAdapter. "
                "Install it via 'pip install openai'."
            )

        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.model = (
            model
            or os.getenv("MODELSENTINEL_DEFAULT_MODEL")
            or os.getenv("MODELGUARD_DEFAULT_MODEL", "gpt-4o-mini")
        )
        self.timeout = float(
            os.getenv("MODELSENTINEL_TIMEOUT_SECONDS")
            or os.getenv("MODELGUARD_TIMEOUT_SECONDS", timeout)
        )

        # We allow instantiating without an API key if base_url is a local endpoint like Ollama/vLLM
        # But if neither key nor local base_url is present, we record it for validation on call
        client_kwargs: Dict[str, Any] = {"timeout": self.timeout}
        if self._api_key:
            client_kwargs["api_key"] = self._api_key
        elif self.base_url and ("localhost" in self.base_url or "127.0.0.1" in self.base_url):
            client_kwargs["api_key"] = "dummy-key-for-local"

        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        self._client = OpenAI(**client_kwargs) if ("api_key" in client_kwargs or self.base_url) else None

    @property
    def is_configured(self) -> bool:
        """Check whether valid credentials or endpoints are available."""
        return bool(self._api_key or (self.base_url and ("localhost" in self.base_url or "127.0.0.1" in self.base_url)))

    def generate(self, prompt: str, **kwargs: Any) -> str:
        """Execute chat completion request against the hosted model endpoint.

        Parameters
        ----------
        prompt:
            User prompt text.
        **kwargs:
            Optional parameter overrides (temperature, max_tokens, etc.).

        Returns
        -------
        str:
            Model text response.
        """
        if not self.is_configured:
            raise AuthenticationError(
                "OpenAI API key is missing. Set the OPENAI_API_KEY environment variable "
                "or pass api_key to OpenAIAdapter."
            )

        if self._client is None:
            client_kwargs: Dict[str, Any] = {
                "api_key": self._api_key or "dummy-key-for-local",
                "timeout": self.timeout,
            }
            if self.base_url:
                client_kwargs["base_url"] = self.base_url
            self._client = OpenAI(**client_kwargs)

        temperature = kwargs.get("temperature", 0.0)
        messages: List[Dict[str, str]] = [{"role": "user", "content": prompt}]

        try:
            response = self._client.chat.completions.create(
                model=kwargs.get("model", self.model),
                messages=messages,
                temperature=temperature,
            )
            choice = response.choices[0]
            return choice.message.content or ""
        except openai.AuthenticationError as err:
            raise AuthenticationError(
                f"Authentication failed with hosted model provider: {err.message}"
            ) from err
        except openai.RateLimitError as err:
            raise ProviderError(
                f"Rate limit exceeded: {err.message}",
                is_retryable=True,
                status_code=429,
            ) from err
        except (openai.APIConnectionError, openai.APITimeoutError) as err:
            raise ProviderError(
                f"Network/Connection error communicating with model endpoint: {str(err)}",
                is_retryable=True,
            ) from err
        except openai.BadRequestError as err:
            raise ProviderError(
                f"Bad request sent to model endpoint: {err.message}",
                is_retryable=False,
                status_code=400,
            ) from err
        except Exception as err:
            raise ProviderError(
                f"Unexpected provider error: {str(err)}",
                is_retryable=False,
            ) from err

    def __repr__(self) -> str:
        """Safe string representation without exposing secrets."""
        masked = _mask_secret(self._api_key)
        return (
            f"OpenAIAdapter(model={self.model!r}, "
            f"base_url={self.base_url!r}, "
            f"api_key={masked!r})"
        )
