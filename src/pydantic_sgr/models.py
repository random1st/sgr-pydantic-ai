"""Public data models for the provider-neutral SGR runner."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai import RunUsage


class ProtocolMode(StrEnum):
    """Wire format used to request one structured SGR transition."""

    AUTO = "auto"
    NATIVE = "native"
    TEXT = "text"


class RunStatus(StrEnum):
    """Terminal state of a bounded SGR run."""

    FINISHED = "finished"
    MAX_ITERATIONS = "max_iterations"
    MAX_TOOL_CALLS = "max_tool_calls"
    ERROR = "error"


ToolInputT = TypeVar("ToolInputT", bound=BaseModel)
_TOOL_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")


@dataclass(frozen=True, slots=True)
class ToolSpec(Generic[ToolInputT]):
    """A host tool with Pydantic-validated input and a sync or async handler."""

    name: str
    description: str
    input_model: type[ToolInputT]
    handler: Callable[[ToolInputT], Any | Awaitable[Any]]
    trusted_output: bool = False

    def __post_init__(self) -> None:
        if not _TOOL_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                "Tool name must match ^[A-Za-z_][A-Za-z0-9_-]{0,63}$ "
                f"for portable model-provider compatibility, got {self.name!r}."
            )
        if self.name == "finish":
            raise ValueError("Tool name 'finish' is reserved for the built-in final action.")
        if not self.description.strip():
            raise ValueError(f"Tool {self.name!r} must have a non-empty description.")
        if not isinstance(self.input_model, type) or not issubclass(self.input_model, BaseModel):
            raise TypeError("input_model must be a pydantic BaseModel subclass.")
        if not callable(self.handler):
            raise TypeError("handler must be callable.")

    async def invoke(self, value: BaseModel | Mapping[str, Any]) -> Any:
        """Validate ``value`` and invoke the handler without changing its return value."""

        if isinstance(value, self.input_model):
            parsed = value
        elif isinstance(value, BaseModel):
            parsed = self.input_model.model_validate(value.model_dump())
        else:
            parsed = self.input_model.model_validate(value)

        if inspect.iscoroutinefunction(self.handler):
            return await self.handler(parsed)

        result = await asyncio.to_thread(self.handler, parsed)
        if inspect.isawaitable(result):
            return await result
        return result


class UsageSummary(BaseModel):
    """Serializable snapshot of PydanticAI usage counters."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    output_tokens: int = 0
    input_audio_tokens: int = 0
    cache_audio_read_tokens: int = 0
    output_audio_tokens: int = 0
    requests: int = 0
    tool_calls: int = 0
    details: dict[str, int] = Field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens, matching ``UsageLimits.total_tokens_limit``."""

        return self.input_tokens + self.output_tokens

    @classmethod
    def from_run_usage(cls, usage: RunUsage) -> UsageSummary:
        return cls(
            input_tokens=usage.input_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            output_tokens=usage.output_tokens,
            input_audio_tokens=getattr(usage, "input_audio_tokens", 0),
            cache_audio_read_tokens=getattr(usage, "cache_audio_read_tokens", 0),
            output_audio_tokens=getattr(usage, "output_audio_tokens", 0),
            requests=usage.requests,
            tool_calls=usage.tool_calls,
            details=dict(usage.details),
        )

    def minus(self, earlier: UsageSummary) -> UsageSummary:
        """Return the non-negative counter delta from ``earlier`` to this snapshot."""

        detail_keys = self.details.keys() | earlier.details.keys()
        return UsageSummary(
            input_tokens=max(0, self.input_tokens - earlier.input_tokens),
            cache_write_tokens=max(0, self.cache_write_tokens - earlier.cache_write_tokens),
            cache_read_tokens=max(0, self.cache_read_tokens - earlier.cache_read_tokens),
            output_tokens=max(0, self.output_tokens - earlier.output_tokens),
            input_audio_tokens=max(0, self.input_audio_tokens - earlier.input_audio_tokens),
            cache_audio_read_tokens=max(0, self.cache_audio_read_tokens - earlier.cache_audio_read_tokens),
            output_audio_tokens=max(0, self.output_audio_tokens - earlier.output_audio_tokens),
            requests=max(0, self.requests - earlier.requests),
            tool_calls=max(0, self.tool_calls - earlier.tool_calls),
            details={key: max(0, self.details.get(key, 0) - earlier.details.get(key, 0)) for key in detail_keys},
        )


class TraceStep(BaseModel):
    """One validated model decision and the bounded observation it produced."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    iteration: int = Field(ge=1)
    protocol_mode: ProtocolMode
    decision: str
    evidence: list[str]
    remaining_steps: int = Field(ge=0)
    action: str
    action_input: dict[str, Any] | None = None
    executed: bool
    observation: str | None = None
    observation_truncated: bool = False
    tool_error: str | None = None
    usage: UsageSummary


class RunResult(BaseModel):
    """Structured terminal result including trace, budgets, usage, and fallback truth."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: RunStatus
    answer: str | None = None
    requested_mode: ProtocolMode
    effective_mode: ProtocolMode
    fallback_reason: str | None = None
    iterations: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    trace: list[TraceStep] = Field(default_factory=list)
    usage: UsageSummary
    error: str | None = None
    infrastructure_error: bool = False
