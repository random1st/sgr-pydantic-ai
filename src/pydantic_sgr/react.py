"""A conventional PydanticAI function-tool baseline for the invoice smoke."""

from __future__ import annotations

from dataclasses import asdict
from time import perf_counter
from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.models import Model

from .benchmark_world import BenchmarkWorld, CalculateTotalArgs, LookupArgs, ToolCall

REACT_INSTRUCTIONS = """You are a deterministic tool-using agent.
You MUST retrieve both requested opaque keys with lookup.
You MUST pass the returned values to calculate_total; never do the arithmetic yourself.
After the tools return, respond with only FINAL_EUR=<amount with two decimals>.
Do not add prose, markdown, or citations.
"""


class ToolCallingRun(BaseModel):
    answer: str
    latency_seconds: float
    usage: dict[str, Any]
    calls: list[ToolCall]


async def run_tool_calling(
    *,
    model: Model,
    prompt: str,
    world: BenchmarkWorld,
    max_requests: int = 6,
    max_tool_calls: int = 4,
) -> ToolCallingRun:
    async def lookup(args: LookupArgs) -> str:
        """Return the opaque value stored under an exact key. Never guess a value."""

        return world.lookup(args)

    async def calculate_total(args: CalculateTotalArgs) -> str:
        """Calculate quantity * unit_price * (1 + tax_rate) using exact Decimal arithmetic."""

        return world.calculate_total(args)

    agent = Agent(
        model=model,
        output_type=str,
        instructions=REACT_INSTRUCTIONS,
        tools=[lookup, calculate_total],
        retries=0,
        model_settings={
            "temperature": 0,
            "max_tokens": 512,
            "parallel_tool_calls": False,
            "seed": 7,
        },
    )
    started = perf_counter()
    result = await agent.run(
        prompt,
        usage_limits=UsageLimits(
            request_limit=max_requests,
            tool_calls_limit=max_tool_calls,
        ),
    )
    return ToolCallingRun(
        answer=result.output.strip(),
        latency_seconds=perf_counter() - started,
        usage=asdict(result.usage),
        calls=world.calls,
    )


# Compatibility aliases for the original benchmark API. The implementation is
# ordinary PydanticAI function-tool calling, not an explicit reason/action loop.
ReActRun = ToolCallingRun
run_react = run_tool_calling
