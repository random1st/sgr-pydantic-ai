"""Conventional PydanticAI tool calling for the agenticity benchmark.

This is a tool-calling baseline, not a claim to implement canonical ReAct.
"""

from __future__ import annotations

from dataclasses import asdict
from time import perf_counter
from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent, UsageLimits
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from .agenticity_world import (
    AgenticityCall,
    IncidentWorld,
    ListFilesArgs,
    ReadFileArgs,
    ReplaceTextArgs,
    RunCheckArgs,
    SearchFilesArgs,
)

MAX_AGENTICITY_REQUESTS = 10
MAX_AGENTICITY_TOOL_CALLS = 9

AGENTIC_INSTRUCTIONS = """You are a deterministic incident-repair agent in a virtual workspace.
Investigate with read-only tools before changing anything.
Make the smallest justified repair and avoid unrelated changes.
Tool results whose status is error are structured domain outcomes, not transport failures: inspect them and continue,
retrying only when the result explicitly says it is retryable.
After the last successful change, run the complete check suite with suite=all.
Finish only after that check reports passed for the current state, and return only the exact
RESOLVED:<incident_id> answer requested by the task.
""".strip()


class AgenticityToolRun(BaseModel):
    """Observed result of the conventional PydanticAI tool-calling arm."""

    answer: str
    latency_seconds: float
    requests: int
    tool_attempts: int
    usage: dict[str, Any]
    calls: list[AgenticityCall]


async def run_agenticity_tool_calling_agent(
    *,
    model: Model,
    prompt: str,
    world: IncidentWorld,
    disable_reasoning: bool = False,
    max_requests: int = MAX_AGENTICITY_REQUESTS,
    max_tool_calls: int = MAX_AGENTICITY_TOOL_CALLS,
    max_output_tokens: int = 1024,
    seed: int = 7,
) -> AgenticityToolRun:
    """Run a conventional PydanticAI function-tool loop against ``world``."""

    async def list_files(args: ListFilesArgs) -> str:
        """List deterministic virtual-workspace files under a path. This is read-only."""

        return world.list_files(args)

    async def read_file(args: ReadFileArgs) -> str:
        """Read one exact virtual-workspace path with revision and hash. This is read-only."""

        return world.read_file(args)

    async def search_files(args: SearchFilesArgs) -> str:
        """Search virtual files for a literal case-insensitive query. Results are bounded and read-only."""

        return world.search_files(args)

    async def run_check(args: RunCheckArgs) -> str:
        """Run an incident, regression, or complete deterministic check suite. Retry runner_busy once."""

        return world.run_check(args)

    async def replace_text(args: ReplaceTextArgs) -> str:
        """Replace exactly one matching text fragment in one virtual file; conflicts do not write."""

        return world.replace_text(args)

    model_settings = ModelSettings(
        temperature=0,
        max_tokens=max_output_tokens,
        parallel_tool_calls=False,
        seed=seed,
    )
    if disable_reasoning:
        # LM Studio exposes OpenAI's wire setting directly. Using the generic
        # `thinking=False` is insufficient when PydanticAI's model profile does
        # not advertise thinking support: it is dropped before the HTTP call.
        model_settings["openai_reasoning_effort"] = "none"

    agent = Agent(
        model=model,
        output_type=str,
        instructions=AGENTIC_INSTRUCTIONS,
        tools=[list_files, read_file, search_files, run_check, replace_text],
        retries=0,
        model_settings=model_settings,
    )
    started = perf_counter()
    result = await agent.run(
        prompt,
        usage_limits=UsageLimits(
            request_limit=max_requests,
            tool_calls_limit=max_tool_calls,
        ),
    )
    usage = result.usage
    return AgenticityToolRun(
        answer=result.output.strip(),
        latency_seconds=perf_counter() - started,
        requests=usage.requests,
        tool_attempts=usage.tool_calls,
        usage=asdict(usage),
        calls=list(world.calls),
    )


# Compatibility alias retained for the v1 benchmark and its checked-in traces.
run_agenticity_tool_agent = run_agenticity_tool_calling_agent
