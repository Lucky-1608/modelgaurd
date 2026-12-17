"""Tool definitions, registration, and argument validation for ModelSentinel."""

import inspect
from typing import Any, Callable, Sequence
from pydantic import BaseModel, Field

from modelsentinel.errors import (
    ToolArgumentError,
    ToolExecutionError,
    ToolNotFoundError,
)


class ToolDefinition(BaseModel):
    """Specification of an allowed tool.
    
    Contains the metadata, expected input JSON schema, required permission token,
    and whether human or administrative approval is strictly required before execution.
    """

    name: str = Field(..., min_length=1, pattern=r"^[a-zA-Z0-9_\-\.]+$")
    description: str = Field(..., min_length=1)
    input_schema: dict[str, Any] = Field(default_factory=dict)
    required_permission: str = Field(default="tools:execute")
    requires_approval: bool = False

    model_config = {"extra": "forbid"}


class ToolRegistration:
    """Internal registration pairing a ToolDefinition with its executable handler."""

    def __init__(self, definition: ToolDefinition, handler: Callable[..., Any]) -> None:
        self.definition = definition
        self.handler = handler

    def _validate_value(self, value: Any, spec: dict[str, Any], path: str) -> None:
        """Recursively validate a value against a JSON Schema subset."""
        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        expected_type_name = spec.get("type")
        if expected_type_name is not None:
            expected_type = type_map.get(expected_type_name)
            if expected_type_name in ("integer", "number") and isinstance(value, bool):
                raise ToolArgumentError(
                    f"Argument '{path}' for tool '{self.definition.name}' expected {expected_type_name}, got bool",
                    details={"tool": self.definition.name, "field": path, "value": value},
                )
            if expected_type is not None and not isinstance(value, expected_type):
                raise ToolArgumentError(
                    f"Argument '{path}' for tool '{self.definition.name}' expected {expected_type_name}, got {type(value).__name__}",
                    details={"tool": self.definition.name, "field": path, "value": value},
                )

        if "enum" in spec and value not in spec["enum"]:
            raise ToolArgumentError(
                f"Argument '{path}' for tool '{self.definition.name}' must be one of {spec['enum']}, got {value!r}",
                details={"tool": self.definition.name, "field": path, "value": value},
            )

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                raise ToolArgumentError(
                    f"Argument '{path}' for tool '{self.definition.name}' must be >= {spec['minimum']}, got {value}",
                    details={"tool": self.definition.name, "field": path, "value": value},
                )
            if "maximum" in spec and value > spec["maximum"]:
                raise ToolArgumentError(
                    f"Argument '{path}' for tool '{self.definition.name}' must be <= {spec['maximum']}, got {value}",
                    details={"tool": self.definition.name, "field": path, "value": value},
                )

        if isinstance(value, str):
            if "minLength" in spec and len(value) < spec["minLength"]:
                raise ToolArgumentError(
                    f"Argument '{path}' for tool '{self.definition.name}' must have length >= {spec['minLength']}",
                    details={"tool": self.definition.name, "field": path, "value": value},
                )
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                raise ToolArgumentError(
                    f"Argument '{path}' for tool '{self.definition.name}' must have length <= {spec['maxLength']}",
                    details={"tool": self.definition.name, "field": path, "value": value},
                )

        if isinstance(value, list) and "items" in spec and isinstance(spec["items"], dict):
            for idx, item in enumerate(value):
                self._validate_value(item, spec["items"], f"{path}[{idx}]")

        if isinstance(value, dict):
            nested_req = spec.get("required", [])
            missing = [f for f in nested_req if f not in value]
            if missing:
                prefix = f"Argument '{path}' for tool" if path else "Tool"
                raise ToolArgumentError(
                    f"{prefix} '{self.definition.name}' missing required argument(s): {', '.join(missing)}",
                    details={"tool": self.definition.name, "field": path, "missing": missing},
                )
            nested_props = spec.get("properties", {})
            if spec.get("additionalProperties") is False and nested_props:
                extra = [k for k in value if k not in nested_props]
                if extra:
                    raise ToolArgumentError(
                        f"Argument '{path}' for tool '{self.definition.name}' has unexpected field(s): {', '.join(extra)}",
                        details={"tool": self.definition.name, "field": path, "extra": extra},
                    )
            for k, prop_spec in nested_props.items():
                if k in value and isinstance(prop_spec, dict):
                    self._validate_value(value[k], prop_spec, f"{path}.{k}" if path else k)

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate proposed arguments against input_schema and handler signature."""
        if not isinstance(arguments, dict):
            raise ToolArgumentError(
                f"Arguments for tool '{self.definition.name}' must be a dictionary, got {type(arguments).__name__}",
                details={"tool": self.definition.name, "arguments": arguments},
            )

        schema = self.definition.input_schema
        if schema:
            self._validate_value(arguments, schema, "")

        # Check handler signature compatibility
        try:
            sig = inspect.signature(self.handler)
            sig.bind(**arguments)
        except TypeError as exc:
            raise ToolArgumentError(
                f"Arguments mismatch handler signature for '{self.definition.name}': {exc}",
                details={"tool": self.definition.name, "arguments": arguments},
            ) from exc

        return arguments

    def execute(self, arguments: dict[str, Any]) -> Any:
        """Execute the tool handler with validated arguments."""
        validated_args = self.validate_arguments(arguments)
        try:
            return self.handler(**validated_args)
        except Exception as exc:
            raise ToolExecutionError(
                f"Tool '{self.definition.name}' failed during execution: {exc}",
                details={"tool": self.definition.name, "arguments": arguments, "error": str(exc)},
            ) from exc


class ToolRegistry:
    """Registry maintaining trusted tools and their handlers."""

    def __init__(self) -> None:
        self._registry: dict[str, ToolRegistration] = {}

    def register(
        self,
        definition: ToolDefinition,
        handler: Callable[..., Any],
    ) -> None:
        """Register a tool and its implementation handler.
        
        Rejects duplicates and non-callable handlers.
        """
        if not callable(handler):
            raise TypeError(f"Handler for tool '{definition.name}' must be callable.")

        if definition.name in self._registry:
            raise ValueError(f"Tool '{definition.name}' is already registered.")

        self._registry[definition.name] = ToolRegistration(definition, handler)

    def register_tool(
        self,
        name: str,
        description: str,
        handler: Callable[..., Any],
        *,
        input_schema: dict[str, Any] | None = None,
        required_permission: str = "tools:execute",
        requires_approval: bool = False,
    ) -> ToolDefinition:
        """Convenience method to register a tool from parameters."""
        definition = ToolDefinition(
            name=name,
            description=description,
            input_schema=input_schema or {},
            required_permission=required_permission,
            requires_approval=requires_approval,
        )
        self.register(definition, handler)
        return definition

    def get(self, name: str) -> ToolRegistration:
        """Retrieve registered tool or raise ToolNotFoundError."""
        if name not in self._registry:
            raise ToolNotFoundError(
                f"Tool '{name}' is not registered.",
                details={"requested_tool": name, "available_tools": list(self._registry.keys())},
            )
        return self._registry[name]

    def get_definition(self, name: str) -> ToolDefinition:
        """Retrieve ToolDefinition for the given tool name."""
        return self.get(name).definition

    def list_tools(self) -> list[ToolDefinition]:
        """Return list of all registered tool definitions."""
        return [reg.definition for reg in self._registry.values()]

    def export_schemas(self) -> list[dict[str, Any]]:
        """Export tool definitions as structured schema dictionaries."""
        return [
            {
                "name": reg.definition.name,
                "description": reg.definition.description,
                "parameters": reg.definition.input_schema,
                "required_permission": reg.definition.required_permission,
                "requires_approval": reg.definition.requires_approval,
            }
            for reg in self._registry.values()
        ]

    def __contains__(self, name: str) -> bool:
        return name in self._registry

    def __len__(self) -> int:
        return len(self._registry)
