"""Upstream SGRAgent adapter for the deterministic agenticity benchmark."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from importlib.metadata import version
from time import perf_counter
from typing import ClassVar, Literal

import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field
from sgr_agent_core.agent_definition import AgentConfig
from sgr_agent_core.agents import SGRAgent
from sgr_agent_core.base_tool import BaseTool, SystemBaseTool
from sgr_agent_core.models import AgentContext, AgentStatesEnum
from sgr_agent_core.tools import ReasoningTool

from .agenticity_react import (
    AGENTIC_INSTRUCTIONS,
    MAX_AGENTICITY_REQUESTS,
    MAX_AGENTICITY_TOOL_CALLS,
)
from .agenticity_world import (
    AgenticityCall,
    IncidentWorld,
    ListFilesArgs,
    ReadFileArgs,
    ReplaceTextArgs,
    RunCheckArgs,
    SearchFilesArgs,
)
from .redaction import redact_text

SYSTEM_PROMPT = f"""{AGENTIC_INSTRUCTIONS}
Available tools:
{{available_tools}}
"""


@dataclass(slots=True)
class _ToolAttemptBudget:
    limit: int
    count: int = 0
    rejected_tools: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _RequestBudget:
    limit: int
    count: int = 0


_ACTIVE_WORLD: ContextVar[IncidentWorld | None] = ContextVar("active_agenticity_world", default=None)
_ACTIVE_TOOL_ATTEMPTS: ContextVar[_ToolAttemptBudget | None] = ContextVar(
    "active_agenticity_tool_attempts",
    default=None,
)


def _world() -> IncidentWorld:
    world = _ACTIVE_WORLD.get()
    if world is None:
        raise RuntimeError("agenticity tool called outside an active run")
    return world


def _claim_tool_attempt(tool_name: str) -> None:
    budget = _ACTIVE_TOOL_ATTEMPTS.get()
    if budget is None:
        raise RuntimeError("agenticity tool called outside an active run")
    if budget.count >= budget.limit:
        budget.rejected_tools.append(tool_name)
        raise RuntimeError(f"tool call budget exhausted: limit={budget.limit}; rejected={tool_name}")
    budget.count += 1


def _schema_snapshot(schema: dict[str, object]) -> tuple[str, list[str]]:
    encoded = json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    function_schema = schema.get("properties", {}).get("function", {})
    branches = function_schema.get("anyOf", []) if isinstance(function_schema, dict) else []
    definitions = schema.get("$defs", {})
    order: list[str] = []
    if isinstance(branches, list) and isinstance(definitions, dict):
        for branch in branches:
            if not isinstance(branch, dict) or not isinstance(branch.get("$ref"), str):
                continue
            definition_name = branch["$ref"].rsplit("/", 1)[-1]
            definition = definitions.get(definition_name, {})
            discriminator = (
                definition.get("properties", {}).get("tool_name_discriminator", {})
                if isinstance(definition, dict)
                else {}
            )
            tool_name = discriminator.get("const") if isinstance(discriminator, dict) else None
            if isinstance(tool_name, str):
                order.append(tool_name)
    return hashlib.sha256(encoded).hexdigest(), order


class _WireSchemaRecorder:
    """Capture only the strict JSON Schema that the OpenAI SDK actually sends."""

    def __init__(self) -> None:
        self.schema_sha256s: list[str] = []
        self.tool_orders: list[list[str]] = []

    async def capture_request(self, request: httpx.Request) -> None:
        try:
            payload = json.loads(request.content)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        if not isinstance(payload, dict):
            return
        response_format = payload.get("response_format")
        if not isinstance(response_format, dict):
            return
        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict):
            return
        schema = json_schema.get("schema")
        if not isinstance(schema, dict):
            return
        schema_sha256, tool_order = _schema_snapshot(schema)
        self.schema_sha256s.append(schema_sha256)
        self.tool_orders.append(tool_order)


class StrictReasoningTool(ReasoningTool):
    """Upstream reasoning envelope with the same zero-extra contract as the other arms."""

    model_config = ConfigDict(extra="forbid")


class ListFilesTool(BaseTool):
    """List deterministic virtual-workspace files under a path. This is read-only."""

    tool_name: ClassVar[str] = "list_files"
    model_config = ConfigDict(extra="forbid")
    path: str = "."

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        _claim_tool_attempt(self.tool_name)
        return _world().list_files(ListFilesArgs(path=self.path))


class ReadFileTool(BaseTool):
    """Read one exact virtual-workspace path with revision and hash. This is read-only."""

    tool_name: ClassVar[str] = "read_file"
    model_config = ConfigDict(extra="forbid")
    path: str

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        _claim_tool_attempt(self.tool_name)
        return _world().read_file(ReadFileArgs(path=self.path))


class SearchFilesTool(BaseTool):
    """Search virtual files for a literal case-insensitive query. Results are bounded and read-only."""

    tool_name: ClassVar[str] = "search_files"
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=200)
    path: str = "."

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        _claim_tool_attempt(self.tool_name)
        return _world().search_files(SearchFilesArgs(query=self.query, path=self.path))


class RunCheckTool(BaseTool):
    """Run an incident, regression, or complete deterministic check suite. Retry runner_busy once."""

    tool_name: ClassVar[str] = "run_check"
    model_config = ConfigDict(extra="forbid")
    suite: Literal["incident", "regression", "all"]

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        _claim_tool_attempt(self.tool_name)
        return _world().run_check(RunCheckArgs(suite=self.suite))


class ReplaceTextTool(BaseTool):
    """Replace exactly one matching text fragment in one virtual file; conflicts do not write."""

    tool_name: ClassVar[str] = "replace_text"
    model_config = ConfigDict(extra="forbid")
    path: str
    expected: str = Field(min_length=1, max_length=4_000)
    replacement: str = Field(max_length=4_000)

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        _claim_tool_attempt(self.tool_name)
        return _world().replace_text(
            ReplaceTextArgs(
                path=self.path,
                expected=self.expected,
                replacement=self.replacement,
            )
        )


class FinishTool(SystemBaseTool):
    """Finish with the supplied answer; the shared benchmark oracle scores it."""

    tool_name: ClassVar[str] = "finish"
    model_config = ConfigDict(extra="forbid")
    answer: str = Field(description="Exact RESOLVED:<incident_id> answer requested by the task")

    async def __call__(self, context: AgentContext, config: AgentConfig, **_: object) -> str:
        answer = self.answer.strip()
        context.state = AgentStatesEnum.COMPLETED
        context.execution_result = answer
        return answer


class UpstreamAgenticityRun(BaseModel):
    """Observed result of the upstream SGRAgent agenticity arm."""

    upstream_version: str
    answer: str | None
    status: str
    latency_seconds: float
    requests: int
    tool_attempts: int
    rejected_tool_selections: list[str]
    infrastructure_error: bool
    wire_schema_sha256s: list[str]
    wire_tool_orders: list[list[str]]
    usage: None = None
    calls: list[AgenticityCall]
    error: str | None = None


class _ErrorCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _suppress_raw_disk_log() -> None:
    """Disable the upstream raw-log side effect for one adapter instance."""


async def run_upstream_agenticity(
    *,
    base_url: str,
    api_key: str,
    model_name: str,
    prompt: str,
    world: IncidentWorld,
    timeout_seconds: float = 60,
    disable_reasoning: bool = False,
    max_requests: int = MAX_AGENTICITY_REQUESTS,
    max_tool_calls: int = MAX_AGENTICITY_TOOL_CALLS,
    max_output_tokens: int = 1024,
    seed: int = 7,
    infrastructure_exception_predicate: Callable[[BaseException], bool] | None = None,
) -> UpstreamAgenticityRun:
    """Run the upstream SGRAgent loop with deterministic virtual-workspace tools."""

    llm_config: dict[str, object] = {
        "api_key": api_key,
        "base_url": base_url,
        "model": model_name,
        "temperature": 0,
        "max_tokens": max_output_tokens,
        "parallel_tool_calls": False,
        "seed": seed,
    }
    if disable_reasoning:
        llm_config["reasoning_effort"] = "none"

    config = AgentConfig(
        llm=llm_config,
        execution={"max_iterations": max_requests, "logs_dir": None},
        prompts={
            "system_prompt_file": None,
            "initial_user_request_file": None,
            "clarification_response_file": None,
            "system_prompt_str": SYSTEM_PROMPT,
            "initial_user_request_str": "Proceed with the incident repair now.",
            "clarification_response_str": "No clarification is available.",
        },
    )
    wire_recorder = _WireSchemaRecorder()
    http_client = httpx.AsyncClient(
        event_hooks={"request": [wire_recorder.capture_request]},
        timeout=timeout_seconds,
    )
    client: AsyncOpenAI | None = None
    try:
        client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )
        agent = SGRAgent(
            task_messages=[{"role": "user", "content": prompt}],
            openai_client=client,
            agent_config=config,
            toolkit=[
                ListFilesTool,
                ReadFileTool,
                SearchFilesTool,
                RunCheckTool,
                ReplaceTextTool,
                FinishTool,
            ],
            reasoning_tool_cls=StrictReasoningTool,
        )
        required_private_attributes = ("_reasoning_phase", "_save_agent_log", "_context")
        missing_private_attributes = [
            attribute for attribute in required_private_attributes if not hasattr(agent, attribute)
        ]
        if missing_private_attributes:
            rendered = ", ".join(missing_private_attributes)
            raise RuntimeError(
                f"sgr-agent-core private adapter contract changed; missing SGRAgent attributes: {rendered}"
            )
        request_budget = _RequestBudget(limit=max_requests)
        upstream_reasoning_phase = agent._reasoning_phase
        infrastructure_error = False

        async def bounded_reasoning_phase():
            nonlocal infrastructure_error
            if request_budget.count >= request_budget.limit:
                raise RuntimeError(f"model request budget exhausted: limit={request_budget.limit}")
            request_budget.count += 1
            try:
                return await upstream_reasoning_phase()
            except Exception as exc:
                if infrastructure_exception_predicate and infrastructure_exception_predicate(exc):
                    infrastructure_error = True
                raise

        agent._reasoning_phase = bounded_reasoning_phase
        agent._save_agent_log = _suppress_raw_disk_log
        error_capture = _ErrorCapture()
        agent.logger.addHandler(error_capture)
        attempt_budget = _ToolAttemptBudget(limit=max_tool_calls)
        world_token = _ACTIVE_WORLD.set(world)
        attempts_token = _ACTIVE_TOOL_ATTEMPTS.set(attempt_budget)
        started = perf_counter()
        try:
            answer = await asyncio.wait_for(agent.execute(), timeout=timeout_seconds)
        finally:
            agent.logger.removeHandler(error_capture)
            _ACTIVE_TOOL_ATTEMPTS.reset(attempts_token)
            _ACTIVE_WORLD.reset(world_token)

        state = agent._context.state
        return UpstreamAgenticityRun(
            upstream_version=version("sgr-agent-core"),
            answer=answer,
            status=state.value if hasattr(state, "value") else str(state),
            latency_seconds=perf_counter() - started,
            requests=request_budget.count,
            tool_attempts=attempt_budget.count,
            rejected_tool_selections=list(attempt_budget.rejected_tools),
            infrastructure_error=infrastructure_error,
            wire_schema_sha256s=wire_recorder.schema_sha256s,
            wire_tool_orders=wire_recorder.tool_orders,
            calls=list(world.calls),
            error=redact_text("\n".join(error_capture.messages)) if error_capture.messages else None,
        )
    finally:
        try:
            if client is not None:
                await client.close()
        finally:
            if not http_client.is_closed:
                await http_client.aclose()
