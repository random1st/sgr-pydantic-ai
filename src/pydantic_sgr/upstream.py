"""Thin benchmark adapter for the unmodified upstream SGRAgent loop."""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from importlib.metadata import version
from time import perf_counter
from typing import ClassVar

from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from sgr_agent_core.agent_definition import AgentConfig
from sgr_agent_core.agents import SGRAgent
from sgr_agent_core.base_tool import BaseTool, SystemBaseTool
from sgr_agent_core.models import AgentContext, AgentStatesEnum

from .benchmark_world import BenchmarkWorld, CalculateTotalArgs, LookupArgs, ToolCall
from .redaction import redact_text

SYSTEM_PROMPT = """You are a deterministic schema-guided tool-using agent.
Use exactly one selected action per step.
You MUST retrieve both requested opaque keys with lookup.
You MUST pass returned values to calculate_total; never do the arithmetic yourself.
When calculation is complete, call finish with only FINAL_EUR=<amount with two decimals>.
Available actions:
{available_tools}
"""

_ACTIVE_WORLD: ContextVar[BenchmarkWorld | None] = ContextVar("active_benchmark_world", default=None)
_ACTIVE_TOOL_LIMIT: ContextVar[int] = ContextVar("active_benchmark_tool_limit", default=3)


def _world() -> BenchmarkWorld:
    world = _ACTIVE_WORLD.get()
    if world is None:
        raise RuntimeError("upstream benchmark tool called outside an active run")
    return world


def _assert_tool_budget() -> None:
    if len(_world().calls) >= _ACTIVE_TOOL_LIMIT.get():
        raise RuntimeError("benchmark tool-call budget exhausted")


class LookupTool(BaseTool):
    """Return the opaque value stored under an exact key. Never guess a value."""

    tool_name: ClassVar[str] = "lookup"
    key: str = Field(description="Exact opaque key to retrieve")

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        _assert_tool_budget()
        return _world().lookup(LookupArgs(key=self.key))


class CalculateTotalTool(BaseTool):
    """Calculate quantity * unit_price * (1 + tax_rate) using exact Decimal arithmetic."""

    tool_name: ClassVar[str] = "calculate_total"
    quantity: int = Field(gt=0, le=100)
    unit_price: str | float = Field(description="Exact decimal value returned by lookup")
    tax_rate: str | float = Field(description="Exact decimal value returned by lookup, e.g. 0.23")

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        _assert_tool_budget()
        return _world().calculate_total(
            CalculateTotalArgs(
                quantity=self.quantity,
                unit_price=str(self.unit_price),
                tax_rate=str(self.tax_rate),
            )
        )


class FinishTool(SystemBaseTool):
    """Finish only after the required lookups and calculation have succeeded."""

    tool_name: ClassVar[str] = "finish"
    answer: str = Field(description="Exactly FINAL_EUR=<amount with two decimals>")

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        context.state = AgentStatesEnum.COMPLETED
        context.execution_result = self.answer.strip()
        return context.execution_result


class UpstreamRun(BaseModel):
    upstream_version: str
    answer: str | None
    status: str
    latency_seconds: float
    requests: int
    usage: None = None
    calls: list[ToolCall]
    error: str | None = None


class _ErrorCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _suppress_raw_disk_log() -> None:
    """Disable the upstream raw-log side effect for one adapter instance."""


async def run_upstream_sgr(
    *,
    base_url: str,
    api_key: str,
    model_name: str,
    prompt: str,
    world: BenchmarkWorld,
    timeout_seconds: float = 60,
    max_iterations: int = 4,
    max_tool_calls: int = 3,
) -> UpstreamRun:
    config = AgentConfig(
        llm={
            "api_key": api_key,
            "base_url": base_url,
            "model": model_name,
            "temperature": 0,
            "max_tokens": 512,
            "seed": 7,
            "parallel_tool_calls": False,
        },
        execution={
            "max_iterations": max_iterations,
            "logs_dir": None,
        },
        prompts={
            "system_prompt_file": None,
            "initial_user_request_file": None,
            "clarification_response_file": None,
            "system_prompt_str": SYSTEM_PROMPT,
            "initial_user_request_str": "Proceed with the task above now.",
            "clarification_response_str": "No clarification is available.",
        },
    )
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=0,
    )
    agent = SGRAgent(
        task_messages=[{"role": "user", "content": prompt}],
        openai_client=client,
        agent_config=config,
        toolkit=[LookupTool, CalculateTotalTool, FinishTool],
    )
    agent._save_agent_log = _suppress_raw_disk_log
    error_capture = _ErrorCapture()
    agent.logger.addHandler(error_capture)
    token = _ACTIVE_WORLD.set(world)
    tool_limit_token = _ACTIVE_TOOL_LIMIT.set(max_tool_calls)
    started = perf_counter()
    try:
        answer = await asyncio.wait_for(agent.execute(), timeout=timeout_seconds)
    finally:
        agent.logger.removeHandler(error_capture)
        _ACTIVE_TOOL_LIMIT.reset(tool_limit_token)
        _ACTIVE_WORLD.reset(token)
        await client.close()
    state = agent._context.state
    return UpstreamRun(
        upstream_version=version("sgr-agent-core"),
        answer=answer,
        status=state.value if hasattr(state, "value") else str(state),
        latency_seconds=perf_counter() - started,
        requests=agent._context.iteration,
        calls=world.calls,
        error=redact_text("\n".join(error_capture.messages)) if error_capture.messages else None,
    )
