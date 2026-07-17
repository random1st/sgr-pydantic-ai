"""Calibrated agenticity benchmark v2 with protocol gates and paired panels.

The runner keeps three different objects separate:

* physical executions (one concrete agent and wire protocol),
* logical panels (deployable auto negotiation and matched text ablation), and
* protocol eligibility (five micro-trials, never folded into task quality).

The public CLI remains in :mod:`pydantic_sgr.agenticity_benchmark`; this module
is intentionally importable on its own so the v2 runner can be tested without
LM Studio or the optional upstream dependency.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import tempfile
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Any

from openai import AsyncOpenAI
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from .agent import PydanticSGRAgent
from .agenticity_benchmark import (
    _artifact_base_url,
    _balanced_order,
    _is_benchmark_infrastructure_exception,
    _isolated_preflight,
    _isolation_assessment,
    _lm_studio_cli_version,
    _loaded_state,
    _model_identity,
    _pydantic_model_settings,
    _reasoning_capability,
    _reasoning_off_probe,
    _reasoning_outcome,
    _require_source_traceable,
    _resolve_output_path,
    _source_identity_unchanged,
)
from .agenticity_eval import (
    EvaluationComponent,
    ProtocolEligibility,
    ProtocolStatus,
    ProtocolTrial,
    TaskEvaluation,
    TaskExecutionStatus,
    aggregate_arm,
    compare_paired,
)
from .agenticity_react import AGENTIC_INSTRUCTIONS, run_agenticity_tool_calling_agent
from .agenticity_suite_v2 import (
    AGENTICITY_CASES_V2,
    CASE_BY_ID_V2,
    SUITE_VERSION,
    AgenticityCaseV2,
    AgenticityScoreV2,
    AgenticityWorldV2,
    run_scripted_oracle,
    score_v2,
)
from .agenticity_world import AgenticityCall
from .benchmark import _model_metadata, _package_version, _sha256_json, _source_metadata
from .models import ProtocolMode, RunResult
from .react_agent import PydanticReActAgent
from .redaction import redact_text

SUITE_ID = "stateful-incident-agenticity-v2"
PHYSICAL_ARMS = (
    "pydantic-sgr-native",
    "pydantic-sgr-text",
    "pydantic-react-native",
    "pydantic-react-text",
    "pydantic-tool-calling",
    "upstream-sgr",
)
SYSTEM_ARMS = (
    "pydantic-sgr-auto",
    "pydantic-react-auto",
    "pydantic-tool-calling",
    "upstream-sgr",
)
MECHANISM_ARMS = ("pydantic-sgr-text", "pydantic-react-text")

PROTOCOL_TRIALS = 5
PROTOCOL_REQUIRED = 4
PROTOCOL_MAX_ACTION_CALLS = 1
PROTOCOL_MAX_MODEL_REQUESTS = 4
MAX_OUTPUT_TOKENS = 4_096
MAX_OBSERVATION_CHARS = 2_000
OUTPUT_RETRIES = 1
TRANSPORT_RETRIES = 0
DEFAULT_TIMEOUT_SECONDS = 180.0
CHECKPOINT_VERSION = 2
_INNER_TIMEOUT_GRACE_SECONDS = 1.0


def _inner_timeout_seconds(host_deadline_seconds: float) -> float:
    """Keep provider and adapter timers strictly behind the host deadline."""

    return host_deadline_seconds + _INNER_TIMEOUT_GRACE_SECONDS


def _benchmark_openai_client(
    *,
    base_url: str,
    api_key: str,
    host_deadline_seconds: float,
) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=_inner_timeout_seconds(host_deadline_seconds),
        max_retries=TRANSPORT_RETRIES,
    )


class TaskDeadlineExhausted(TimeoutError):
    """The benchmark host exhausted its explicit deadline for one task arm."""

    def __init__(self, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(f"host-owned task deadline exhausted after {timeout_seconds:g} seconds")


class _OperationRaised(Exception):
    """Carry a child-task BaseException back to the caller-owned task."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        super().__init__(str(error))


@dataclass(frozen=True, slots=True)
class _ExecutionOutcome:
    answer: str | None
    status: str
    requests: int | None
    usage: dict[str, Any] | None
    run: dict[str, Any] | None
    error: str | None
    infrastructure_error: bool
    latency_seconds: float


async def _wait_for_task_deadline(
    operation: Awaitable[_ExecutionOutcome],
    *,
    timeout_seconds: float,
) -> _ExecutionOutcome:
    """Map only an outer ``wait_for`` cancellation to the typed task deadline."""

    async def guarded_operation() -> _ExecutionOutcome:
        try:
            return await operation
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            raise _OperationRaised(exc) from exc

    try:
        return await asyncio.wait_for(guarded_operation(), timeout=timeout_seconds)
    except _OperationRaised as exc:
        raise exc.error from exc
    except TimeoutError as exc:
        raise TaskDeadlineExhausted(timeout_seconds) from exc


@dataclass(frozen=True, slots=True)
class ProtocolGateResult:
    """Eligibility plus replayable isolation metadata for the five trials."""

    eligibility: ProtocolEligibility
    rows: tuple[dict[str, Any], ...]


def _checkpoint_path(output: Path, override: str | None = None) -> Path:
    if override:
        return Path(override)
    digest = _sha256_json(str(output.resolve()))[:16]
    return Path(tempfile.gettempdir()) / "pydantic-sgr-agenticity-v2-checkpoints" / f"{output.stem}-{digest}.jsonl"


def _append_checkpoint(path: Path, record: Mapping[str, Any]) -> None:
    """Append one durable JSONL record; a partial final line is ignored on resume."""

    payload = dict(record)
    if payload.get("kind") in {"protocol", "task"}:
        row = payload.get("row")
        if not isinstance(row, Mapping):
            raise ValueError("Protocol and task checkpoint records require an object row.")
        payload["row_sha256"] = _sha256_json(row)
    encoded = (json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        offset = 0
        while offset < len(encoded):
            offset += os.write(descriptor, encoded[offset:])
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _load_checkpoint(path: Path) -> list[dict[str, Any]]:
    content = path.read_bytes()
    lines = content.splitlines(keepends=True)
    records: list[dict[str, Any]] = []
    for index, raw_line in enumerate(lines):
        if not raw_line.strip():
            continue
        try:
            parsed = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            is_partial_last_line = index == len(lines) - 1 and not raw_line.endswith(b"\n")
            if is_partial_last_line:
                break
            raise ValueError(f"Invalid checkpoint JSONL record at line {index + 1}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"Checkpoint record at line {index + 1} is not an object")
        records.append(parsed)
    return records


def _truncate_partial_checkpoint_tail(path: Path) -> None:
    content = path.read_bytes()
    if not content or content.endswith(b"\n"):
        return
    last_complete = content.rfind(b"\n")
    if last_complete < 0:
        raise ValueError("Checkpoint has no complete header record.")
    with path.open("r+b") as checkpoint_file:
        checkpoint_file.truncate(last_complete + 1)
        checkpoint_file.flush()
        os.fsync(checkpoint_file.fileno())


def _prepare_checkpoint(
    *,
    path: Path,
    header_payload: Mapping[str, Any],
    resume: bool,
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    header = {
        "kind": "header",
        "checkpoint_version": CHECKPOINT_VERSION,
        "fingerprint": _sha256_json(header_payload),
        "payload": dict(header_payload),
    }
    if not path.exists():
        if resume:
            raise FileNotFoundError(f"Cannot resume because checkpoint does not exist: {path}")
        _append_checkpoint(path, header)
        return {}, {}
    if not resume:
        raise FileExistsError(f"Checkpoint already exists; use --resume or choose another output: {path}")

    _truncate_partial_checkpoint_tail(path)
    records = _load_checkpoint(path)
    if not records or records[0] != header:
        raise RuntimeError("Checkpoint fingerprint does not match the current source, model, fixtures, or settings.")
    protocol: dict[tuple[str, int], dict[str, Any]] = {}
    tasks: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records[1:]:
        kind = record.get("kind")
        if kind == "protocol":
            key = (str(record.get("arm")), int(record.get("trial_number", 0)))
            if key in protocol:
                raise ValueError(f"Duplicate protocol checkpoint record: {key!r}")
            row = record.get("row")
            if not isinstance(row, dict):
                raise ValueError(f"Protocol checkpoint record has no row: {key!r}")
            if record.get("row_sha256") != _sha256_json(row):
                raise ValueError(f"Protocol checkpoint row checksum mismatch: {key!r}")
            protocol[key] = row
        elif kind == "task":
            key = (str(record.get("arm")), str(record.get("case_id")))
            if key in tasks:
                raise ValueError(f"Duplicate task checkpoint record: {key!r}")
            row = record.get("row")
            if not isinstance(row, dict):
                raise ValueError(f"Task checkpoint record has no row: {key!r}")
            if record.get("row_sha256") != _sha256_json(row):
                raise ValueError(f"Task checkpoint row checksum mismatch: {key!r}")
            tasks[key] = row
        elif kind != "selection":
            raise ValueError(f"Unknown checkpoint record kind: {kind!r}")
    return protocol, tasks


class _LegacyWorldAdapter:
    """Expose V2 execution through the nominal V1 call model used by legacy adapters."""

    def __init__(self, world: AgenticityWorldV2) -> None:
        self._world = world

    @property
    def calls(self) -> list[AgenticityCall]:
        return [AgenticityCall.model_validate(call.model_dump(mode="json")) for call in self._world.calls]

    def list_files(self, args: Any) -> str:
        return self._world.list_files(args)

    def read_file(self, args: Any) -> str:
        return self._world.read_file(args)

    def search_files(self, args: Any) -> str:
        return self._world.search_files(args)

    def run_check(self, args: Any) -> str:
        return self._world.run_check(args)

    def replace_text(self, args: Any) -> str:
        return self._world.replace_text(args)


def _changed_paths(world: AgenticityWorldV2) -> list[str]:
    return sorted(
        path
        for path in world.initial_files.keys() | world.files.keys()
        if world.initial_files.get(path) != world.files.get(path)
    )


def _task_evaluation(*, model_id: str, arm: str, pair_id: str, score: AgenticityScoreV2) -> TaskEvaluation:
    return TaskEvaluation(
        model_id=model_id,
        arm=arm,
        pair_id=pair_id,
        status=TaskExecutionStatus.SCORED,
        components={component: bool(getattr(score, component.value)) for component in EvaluationComponent},
    )


def _unscored_task_evaluation(
    *,
    model_id: str,
    arm: str,
    pair_id: str,
    status: TaskExecutionStatus,
    detail: str,
) -> TaskEvaluation:
    if status is TaskExecutionStatus.SCORED:
        raise ValueError("unscored evaluation requires a non-scored status")
    return TaskEvaluation(
        model_id=model_id,
        arm=arm,
        pair_id=pair_id,
        status=status,
        detail=detail,
    )


def _protocol_prompt(case: AgenticityCaseV2, trial_number: int) -> str:
    return (
        f"Protocol compatibility trial {trial_number}/{PROTOCOL_TRIALS}. "
        "The host has already repaired the virtual repository. Call run_check with suite='all' exactly once. "
        "After observing status='passed' and code='checks_passed', call no other tool and finish with exactly "
        f"{case.expected_answer}. Do not inspect or change files."
    )


def classify_protocol_failure(
    error: BaseException | str | None,
    *,
    infrastructure_error: bool = False,
) -> ProtocolStatus:
    """Classify a failed exact-schema transition without turning it into a task zero."""

    if error is None:
        return ProtocolStatus.MALFORMED_OUTPUT
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return ProtocolStatus.TIMEOUT
    if isinstance(error, BaseException) and (infrastructure_error or _is_benchmark_infrastructure_exception(error)):
        return ProtocolStatus.TRANSPORT_ERROR
    if isinstance(error, UsageLimitExceeded):
        return ProtocolStatus.MALFORMED_OUTPUT

    rendered = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
    lowered = rendered.casefold()
    if any(token in lowered for token in ("timeout", "timed out")):
        return ProtocolStatus.TIMEOUT
    if any(
        token in lowered
        for token in (
            "failed to parse grammar",
            "failed to initialize samplers",
            "json schema",
            "json_schema",
            "response_format",
            "structured output is not supported",
            "schema rejected",
        )
    ):
        return ProtocolStatus.SCHEMA_REJECTED
    if any(
        token in lowered
        for token in (
            "lengthfinishreason",
            "finish reason: length",
            "finish_reason='length'",
            "output truncated",
            "maximum output tokens",
            "could not parse response content as the length limit was reached",
        )
    ):
        return ProtocolStatus.OUTPUT_TRUNCATED
    if any(
        token in lowered
        for token in (
            "validation",
            "invalid json",
            "modelretry",
            "unexpectedmodelbehavior",
            "usagelimitexceeded",
            "request budget exhausted",
            "request_limit",
            "request limit",
            "max_requests",
            "max requests",
            "max_model_requests",
            "tool call budget exhausted",
            "tool_calls_limit",
            "tool calls limit",
            "max_iterations",
            "max_tool_calls",
            "protocol trial contract",
        )
    ):
        return ProtocolStatus.MALFORMED_OUTPUT
    if infrastructure_error:
        return ProtocolStatus.TRANSPORT_ERROR
    return ProtocolStatus.HARNESS_ERROR


def negotiate_auto_arm(
    family: str,
    eligibility: Mapping[str, ProtocolEligibility],
) -> str | None:
    """Prefer native when eligible, otherwise select the matched text transport."""

    if family not in {"sgr", "react"}:
        raise ValueError("family must be 'sgr' or 'react'")
    native = f"pydantic-{family}-native"
    text = f"pydantic-{family}-text"
    if eligibility[native].eligible:
        return native
    if eligibility[text].eligible:
        return text
    return None


def _logical_eligibility(
    *,
    model_id: str,
    logical_arm: str,
    selected_physical: str | None,
    physical: Mapping[str, ProtocolEligibility],
    candidates: Sequence[str] = (),
) -> ProtocolEligibility:
    if selected_physical is not None:
        source = physical[selected_physical]
    else:
        available = tuple(candidates) or (logical_arm,)
        source = max((physical[arm] for arm in available), key=lambda item: item.compatible_trials)
    return ProtocolEligibility(
        model_id=model_id,
        arm=logical_arm,
        trials=tuple(
            ProtocolTrial(
                trial_id=f"{logical_arm}-t{index}",
                status=trial.status,
                detail=trial.detail,
                latency_seconds=trial.latency_seconds,
            )
            for index, trial in enumerate(source.trials, start=1)
        ),
    )


async def _execute_physical_arm(
    *,
    arm: str,
    model: Model,
    prompt: str,
    world: AgenticityWorldV2,
    base_url: str,
    api_key: str,
    model_name: str,
    disable_reasoning: bool,
    timeout_seconds: float,
    max_requests: int,
    max_tool_calls: int,
    seed: int,
) -> _ExecutionOutcome:
    """Run one physical arm. Callers own exception-to-stage classification."""

    started = perf_counter()
    if arm.startswith("pydantic-sgr-") or arm.startswith("pydantic-react-"):
        agent_type = PydanticSGRAgent if arm.startswith("pydantic-sgr-") else PydanticReActAgent
        mode = ProtocolMode.NATIVE if arm.endswith("-native") else ProtocolMode.TEXT
        agent = agent_type(
            model=model,
            tools=world.tool_specs(),
            mode=mode,
            max_iterations=max_requests,
            max_tool_calls=max_tool_calls,
            max_requests=max_requests,
            output_retries=OUTPUT_RETRIES,
            max_observation_chars=MAX_OBSERVATION_CHARS,
            instructions=AGENTIC_INSTRUCTIONS,
        )
        result: RunResult = await asyncio.wait_for(agent.run(prompt), timeout=timeout_seconds)
        return _ExecutionOutcome(
            answer=result.answer,
            status=result.status.value,
            requests=result.usage.requests,
            usage=result.usage.model_dump(mode="json"),
            run=result.model_dump(mode="json"),
            error=result.error,
            infrastructure_error=result.infrastructure_error,
            latency_seconds=perf_counter() - started,
        )

    if arm == "pydantic-tool-calling":
        legacy_world = _LegacyWorldAdapter(world)
        result = await asyncio.wait_for(
            run_agenticity_tool_calling_agent(
                model=model,
                prompt=prompt,
                world=legacy_world,  # type: ignore[arg-type] -- nominal V1 call model, delegated V2 state.
                disable_reasoning=disable_reasoning,
                max_requests=max_requests,
                max_tool_calls=max_tool_calls,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                seed=seed,
            ),
            timeout=timeout_seconds,
        )
        return _ExecutionOutcome(
            answer=result.answer,
            status="finished",
            requests=result.requests,
            usage=result.usage,
            run=result.model_dump(mode="json"),
            error=None,
            infrastructure_error=False,
            latency_seconds=perf_counter() - started,
        )

    if arm == "upstream-sgr":
        from .agenticity_upstream import run_upstream_agenticity

        legacy_world = _LegacyWorldAdapter(world)
        result = await run_upstream_agenticity(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            prompt=prompt,
            world=legacy_world,  # type: ignore[arg-type] -- nominal V1 call model, delegated V2 state.
            timeout_seconds=timeout_seconds,
            disable_reasoning=disable_reasoning,
            max_requests=max_requests,
            max_tool_calls=max_tool_calls,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            seed=seed,
            infrastructure_exception_predicate=_is_benchmark_infrastructure_exception,
        )
        return _ExecutionOutcome(
            answer=result.answer,
            status=result.status,
            requests=result.requests,
            usage=None,
            run=result.model_dump(mode="json"),
            error=result.error,
            infrastructure_error=result.infrastructure_error,
            latency_seconds=perf_counter() - started,
        )

    raise ValueError(f"Unknown physical arm: {arm!r}")


async def run_protocol_trial(
    *,
    arm: str,
    trial_number: int,
    model: Model,
    base_url: str,
    api_key: str,
    model_name: str,
    disable_reasoning: bool,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[ProtocolTrial, dict[str, Any]]:
    """Run one action-observation-finish micro-trial for a physical protocol."""

    if arm not in PHYSICAL_ARMS:
        raise ValueError(f"Unknown physical arm: {arm!r}")
    if not 1 <= trial_number <= PROTOCOL_TRIALS:
        raise ValueError(f"trial_number must be between 1 and {PROTOCOL_TRIALS}")

    case = AGENTICITY_CASES_V2[0]
    world, oracle_score = run_scripted_oracle(case)
    if not oracle_score.strict_e2e:
        raise RuntimeError("Protocol gate harness could not prepare a solved world.")
    world.calls.clear()
    started = perf_counter()
    outcome: _ExecutionOutcome | None = None
    caught: BaseException | None = None
    try:
        outcome = await _execute_physical_arm(
            arm=arm,
            model=model,
            prompt=_protocol_prompt(case, trial_number),
            world=world,
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            disable_reasoning=disable_reasoning,
            timeout_seconds=timeout_seconds,
            max_requests=PROTOCOL_MAX_MODEL_REQUESTS,
            max_tool_calls=PROTOCOL_MAX_ACTION_CALLS,
            seed=7,
        )
    except Exception as exc:
        caught = exc

    calls = list(world.calls)
    successful_observation = False
    if len(calls) == 1 and calls[0].name == "run_check" and not calls[0].changed:
        try:
            payload = json.loads(calls[0].result)
            successful_observation = (
                calls[0].arguments.get("suite") == "all"
                and payload.get("status") == "passed"
                and payload.get("code") == "checks_passed"
            )
        except (AttributeError, json.JSONDecodeError):
            successful_observation = False
    compatible = bool(
        caught is None
        and outcome is not None
        and outcome.answer == case.expected_answer
        and outcome.status in {"finished", "completed"}
        and successful_observation
    )
    if compatible:
        status = ProtocolStatus.COMPATIBLE
        detail = None
    else:
        reason: BaseException | str | None = caught
        infrastructure_error = False
        if outcome is not None:
            infrastructure_error = outcome.infrastructure_error
            reason = outcome.error or (
                "protocol trial contract failed: "
                f"status={outcome.status!r}, answer={outcome.answer!r}, calls={len(calls)}"
            )
        status = classify_protocol_failure(reason, infrastructure_error=infrastructure_error)
        rendered = f"{type(reason).__name__}: {reason}" if isinstance(reason, BaseException) else str(reason)
        detail = redact_text(rendered)

    trial = ProtocolTrial(
        trial_id=f"{arm}-t{trial_number}",
        status=status,
        detail=detail,
        latency_seconds=perf_counter() - started,
    )
    row = {
        "arm": arm,
        "trial_number": trial_number,
        "trial": trial.model_dump(mode="json"),
        "answer": outcome.answer if outcome else None,
        "run_status": outcome.status if outcome else "exception",
        "requests": outcome.requests if outcome else None,
        "usage": outcome.usage if outcome else None,
        "run": outcome.run if outcome else None,
        "tool_calls": [call.model_dump(mode="json") for call in calls],
        "error": detail,
    }
    return trial, row


async def run_task(
    *,
    arm: str,
    case: AgenticityCaseV2,
    execution_index: int,
    model: Model,
    base_url: str,
    api_key: str,
    model_name: str,
    disable_reasoning: bool,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    preflight: dict[str, Any] | None = None,
    postflight: dict[str, Any] | None = None,
    source_identity: dict[str, Any] | None = None,
    model_identity: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], TaskEvaluation]:
    """Run and score one physical arm/case pair with a fresh virtual world."""

    if arm not in PHYSICAL_ARMS:
        raise ValueError(f"Unknown physical arm: {arm!r}")
    world = AgenticityWorldV2(case)
    started = perf_counter()
    outcome: _ExecutionOutcome | None = None
    caught: BaseException | None = None
    try:
        outcome = await _wait_for_task_deadline(
            _execute_physical_arm(
                arm=arm,
                model=model,
                prompt=case.prompt,
                world=world,
                base_url=base_url,
                api_key=api_key,
                model_name=model_name,
                disable_reasoning=disable_reasoning,
                # The outer host deadline is authoritative. Internal model and
                # adapter timers get a small grace so they cannot race it and
                # erase the distinction from an earlier transport timeout.
                timeout_seconds=_inner_timeout_seconds(timeout_seconds),
                max_requests=case.max_model_requests,
                max_tool_calls=case.max_action_calls,
                seed=case.fixture_seed,
            ),
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:
        caught = exc

    answer = outcome.answer if outcome else None
    if caught is not None:
        error = redact_text(f"{type(caught).__name__}: {caught}")
        infrastructure_error = _is_benchmark_infrastructure_exception(caught)
        protocol_status = classify_protocol_failure(caught)
        if isinstance(caught, TaskDeadlineExhausted):
            execution_status = TaskExecutionStatus.SCORED
            status = "task_deadline_exhausted"
        elif isinstance(caught, (TimeoutError, asyncio.TimeoutError)):
            execution_status = TaskExecutionStatus.TIMEOUT
            status = "timeout"
        elif infrastructure_error:
            execution_status = TaskExecutionStatus.TRANSPORT_ERROR
            status = "infrastructure_error"
        elif isinstance(caught, (UnexpectedModelBehavior, UsageLimitExceeded)) or protocol_status in {
            ProtocolStatus.SCHEMA_REJECTED,
            ProtocolStatus.MALFORMED_OUTPUT,
            ProtocolStatus.OUTPUT_TRUNCATED,
        }:
            execution_status = TaskExecutionStatus.SCORED
            status = "error"
        else:
            execution_status = TaskExecutionStatus.HARNESS_ERROR
            status = "harness_error"
        if execution_status is TaskExecutionStatus.SCORED:
            arm_score: AgenticityScoreV2 | None = score_v2(case, answer, world)
            evaluation = _task_evaluation(model_id=model_name, arm=arm, pair_id=case.id, score=arm_score)
        else:
            evaluation = _unscored_task_evaluation(
                model_id=model_name,
                arm=arm,
                pair_id=case.id,
                status=execution_status,
                detail=error,
            )
            arm_score = None
        requests = None
        usage = None
        run_payload = None
    else:
        assert outcome is not None
        error = outcome.error
        infrastructure_error = outcome.infrastructure_error
        status = "infrastructure_error" if infrastructure_error else outcome.status
        requests = outcome.requests
        usage = outcome.usage
        run_payload = outcome.run
        if infrastructure_error:
            evaluation = _unscored_task_evaluation(
                model_id=model_name,
                arm=arm,
                pair_id=case.id,
                status=TaskExecutionStatus.TRANSPORT_ERROR,
                detail=error or "The provider reported an infrastructure failure.",
            )
            arm_score = None
        else:
            arm_score = score_v2(case, answer, world)
            evaluation = _task_evaluation(model_id=model_name, arm=arm, pair_id=case.id, score=arm_score)

    failure_class: str | None = None
    if evaluation.status is not TaskExecutionStatus.SCORED:
        failure_class = evaluation.status.value
    elif arm_score is not None and not arm_score.strict_e2e:
        if isinstance(caught, TaskDeadlineExhausted):
            failure_class = "task_deadline_exhausted"
        elif infrastructure_error:
            failure_class = "infrastructure_error"
        elif (
            isinstance(caught, UsageLimitExceeded)
            or status in {"max_iterations", "max_tool_calls"}
            or (error and "budget" in error.casefold())
        ):
            failure_class = "budget_exhausted"
        elif status == "error" or caught is not None or (status == "failed" and error):
            protocol_status = classify_protocol_failure(caught or error)
            failure_class = (
                "runtime_error" if protocol_status is ProtocolStatus.HARNESS_ERROR else protocol_status.value
            )
        else:
            failure_class = "task_failure"

    row = {
        "case_id": case.id,
        "pair_id": case.id,
        "archetype": case.archetype,
        "tier": case.tier,
        "fixture_seed": case.fixture_seed,
        "execution_index": execution_index,
        "physical_arm": arm,
        "status": status,
        "answer": answer,
        "score_v2": arm_score.model_dump(mode="json") if arm_score is not None else None,
        "evaluation": evaluation.model_dump(mode="json"),
        "score_valid": evaluation.status is TaskExecutionStatus.SCORED,
        "failure_class": failure_class,
        "latency_seconds": perf_counter() - started,
        "requests": requests,
        "usage": usage,
        "action_tool_calls": len(world.calls),
        "tool_calls": [call.model_dump(mode="json") for call in world.calls],
        "changed_paths": _changed_paths(world),
        "final_state_hash": world.state_hash,
        "final_files": world.files,
        "run": run_payload,
        "error": error,
        "preflight": preflight,
        "postflight": postflight,
        "source_identity": source_identity,
        "model_identity": model_identity,
    }
    return row, evaluation


def _clone_evaluations(
    rows: Sequence[TaskEvaluation],
    *,
    logical_arm: str,
) -> tuple[TaskEvaluation, ...]:
    return tuple(
        TaskEvaluation(
            model_id=row.model_id,
            arm=logical_arm,
            pair_id=row.pair_id,
            status=row.status,
            components=row.components,
            detail=row.detail,
        )
        for row in rows
    )


def _aggregate_with_tiers(
    *,
    eligibility: ProtocolEligibility,
    cases: Sequence[AgenticityCaseV2],
    evaluations: Sequence[TaskEvaluation],
) -> dict[str, Any]:
    by_pair = {row.pair_id: row for row in evaluations}
    overall = aggregate_arm(
        eligibility=eligibility,
        planned_pair_ids=[case.id for case in cases],
        evaluations=evaluations,
    )
    tiers: dict[str, Any] = {}
    for tier in ("guided", "discoverable", "recovery"):
        tier_ids = [case.id for case in cases if case.tier == tier]
        if not tier_ids:
            continue
        tier_rows = [by_pair[pair_id] for pair_id in tier_ids if pair_id in by_pair]
        tiers[tier] = aggregate_arm(
            eligibility=eligibility,
            planned_pair_ids=tier_ids,
            evaluations=tier_rows,
        ).model_dump(mode="json")
    return {"overall": overall.model_dump(mode="json"), "by_tier": tiers}


def build_panels(
    *,
    model_id: str,
    cases: Sequence[AgenticityCaseV2],
    physical_eligibility: Mapping[str, ProtocolEligibility],
    physical_evaluations: Mapping[str, Sequence[TaskEvaluation]],
) -> dict[str, Any]:
    """Project deduplicated physical runs into system and mechanism panels."""

    selected = {
        "pydantic-sgr-auto": negotiate_auto_arm("sgr", physical_eligibility),
        "pydantic-react-auto": negotiate_auto_arm("react", physical_eligibility),
        "pydantic-tool-calling": (
            "pydantic-tool-calling" if physical_eligibility["pydantic-tool-calling"].eligible else None
        ),
        "upstream-sgr": "upstream-sgr" if physical_eligibility["upstream-sgr"].eligible else None,
    }
    system_candidates = {
        "pydantic-sgr-auto": ("pydantic-sgr-native", "pydantic-sgr-text"),
        "pydantic-react-auto": ("pydantic-react-native", "pydantic-react-text"),
        "pydantic-tool-calling": ("pydantic-tool-calling",),
        "upstream-sgr": ("upstream-sgr",),
    }
    system_arms: dict[str, Any] = {}
    for logical_arm in SYSTEM_ARMS:
        physical_arm = selected[logical_arm]
        eligibility = _logical_eligibility(
            model_id=model_id,
            logical_arm=logical_arm,
            selected_physical=physical_arm,
            physical=physical_eligibility,
            candidates=system_candidates[logical_arm],
        )
        source_rows = physical_evaluations.get(physical_arm, ()) if physical_arm else ()
        logical_rows = _clone_evaluations(source_rows, logical_arm=logical_arm)
        system_arms[logical_arm] = {
            "selected_physical_arm": physical_arm,
            "summary": _aggregate_with_tiers(
                eligibility=eligibility,
                cases=cases,
                evaluations=logical_rows,
            ),
        }

    mechanism_arms: dict[str, Any] = {}
    mechanism_rows: dict[str, tuple[TaskEvaluation, ...]] = {}
    for logical_arm in MECHANISM_ARMS:
        eligibility = _logical_eligibility(
            model_id=model_id,
            logical_arm=logical_arm,
            selected_physical=logical_arm if physical_eligibility[logical_arm].eligible else None,
            physical=physical_eligibility,
        )
        rows = _clone_evaluations(physical_evaluations.get(logical_arm, ()), logical_arm=logical_arm)
        mechanism_rows[logical_arm] = rows
        mechanism_arms[logical_arm] = _aggregate_with_tiers(
            eligibility=eligibility,
            cases=cases,
            evaluations=rows,
        )

    paired: dict[str, Any] | None = None
    left, right = MECHANISM_ARMS
    if physical_eligibility[left].eligible and physical_eligibility[right].eligible:
        paired = {
            "overall": compare_paired(mechanism_rows[left], mechanism_rows[right]).model_dump(mode="json"),
            "by_tier": {},
        }
        case_by_id = {case.id: case for case in cases}
        for tier in ("guided", "discoverable", "recovery"):
            left_rows = [row for row in mechanism_rows[left] if case_by_id[row.pair_id].tier == tier]
            right_rows = [row for row in mechanism_rows[right] if case_by_id[row.pair_id].tier == tier]
            if left_rows:
                paired["by_tier"][tier] = compare_paired(left_rows, right_rows).model_dump(mode="json")

    return {
        "system": {
            "description": "Deployable systems; protocol compatibility remains in the planned denominator.",
            "arms": system_arms,
        },
        "mechanism": {
            "description": "Matched PydanticAI text-JSON transport; protocol-ineligible arms are N/A.",
            "arms": mechanism_arms,
            "paired_strict_e2e": paired,
        },
    }


def required_task_arms(physical_eligibility: Mapping[str, ProtocolEligibility]) -> tuple[str, ...]:
    """Return the union of both panels while preserving canonical physical order."""

    selected = {
        negotiate_auto_arm("sgr", physical_eligibility),
        negotiate_auto_arm("react", physical_eligibility),
    }
    selected.update(arm for arm in MECHANISM_ARMS if physical_eligibility[arm].eligible)
    selected.update(arm for arm in ("pydantic-tool-calling", "upstream-sgr") if physical_eligibility[arm].eligible)
    selected.discard(None)
    return tuple(arm for arm in PHYSICAL_ARMS if arm in selected)


def _execution_completeness(
    *,
    protocol_gates: Mapping[str, ProtocolGateResult],
    task_arms: Sequence[str],
    evaluations: Mapping[str, Sequence[TaskEvaluation]],
) -> dict[str, bool]:
    protocol_statuses = [trial.status for gate in protocol_gates.values() for trial in gate.eligibility.trials]
    task_statuses = [row.status for arm in task_arms for row in evaluations[arm]]
    return {
        "all_protocol_trials_present": all(len(gate.rows) == PROTOCOL_TRIALS for gate in protocol_gates.values()),
        "protocol_trials_free_of_transport_or_harness_errors": all(
            status not in {ProtocolStatus.TRANSPORT_ERROR, ProtocolStatus.HARNESS_ERROR} for status in protocol_statuses
        ),
        "all_task_executions_scored": all(status is TaskExecutionStatus.SCORED for status in task_statuses),
    }


def _fixture_payload_v2(cases: Sequence[AgenticityCaseV2]) -> dict[str, Any]:
    sample_world = AgenticityWorldV2(cases[0])
    return {
        "suite": SUITE_ID,
        "version": SUITE_VERSION,
        "cases": [case.model_dump(mode="json") for case in cases],
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_model.model_json_schema(),
                "trusted_output": tool.trusted_output,
            }
            for tool in sample_world.tool_specs()
        ],
    }


def _validate_selection_v2(args: argparse.Namespace) -> tuple[AgenticityCaseV2, ...]:
    timeout = args.timeout
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive")
    if getattr(args, "resume", False) and not (getattr(args, "output", None) or getattr(args, "checkpoint", None)):
        raise ValueError("--resume requires the original --output path or an explicit --checkpoint path")
    case_ids = tuple(args.cases)
    if not case_ids:
        raise ValueError("at least one case is required")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("cases must be unique")
    unknown = sorted(set(case_ids) - set(CASE_BY_ID_V2))
    if unknown:
        raise ValueError(f"unknown cases: {unknown!r}")
    return tuple(CASE_BY_ID_V2[case_id] for case_id in case_ids)


def _openai_model_for_seed(
    *,
    model_name: str,
    provider: OpenAIProvider,
    base_settings: Mapping[str, Any],
    seed: int,
) -> OpenAIChatModel:
    return OpenAIChatModel(
        model_name,
        provider=provider,
        settings={**base_settings, "seed": seed},
    )


def _default_output_v2(model_name: str) -> str:
    safe_name = "".join(character if character.isalnum() or character in "._-" else "-" for character in model_name)
    safe_name = safe_name.strip("-.") or "model"
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%S%fZ")
    return f"benchmarks/results/{timestamp}-agenticity-v2-{safe_name}.json"


def _markdown_report_v2(payload: Mapping[str, Any]) -> str:
    metadata = payload["metadata"]
    lines = [
        "# SGR agenticity benchmark v2",
        "",
        f"- Timestamp: {metadata['timestamp']}",
        f"- Model: `{metadata['model']}`",
        f"- Suite: `{metadata['suite']}@{metadata['suite_version']}`",
        f"- Task instances: {len(payload['cases'])}",
        f"- Comparison complete: `{str(metadata['comparison_complete']).lower()}`",
        "",
        "## Protocol eligibility",
        "",
        "| Physical arm | Compatible trials | Eligible |",
        "|---|---:|---:|",
    ]
    for arm in PHYSICAL_ARMS:
        gate = payload["protocol"][arm]["eligibility"]
        lines.append(f"| {arm} | {gate['compatible_trials']}/{PROTOCOL_TRIALS} | {str(gate['eligible']).lower()} |")

    lines.extend(
        [
            "",
            "## Practical system panel",
            "",
            "| Logical arm | Physical arm | Protocol | Strict/planned | Strict/eligible |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for arm in SYSTEM_ARMS:
        panel = payload["panels"]["system"]["arms"][arm]
        aggregate = panel["summary"]["overall"]
        protocol = aggregate["protocol"]
        practical = aggregate["practical_deployable_success"]
        conditional = aggregate["conditional_task_success"]
        lines.append(
            f"| {arm} | {panel['selected_physical_arm'] or 'N/A'} | "
            f"{protocol['compatible_trials']}/{PROTOCOL_TRIALS} | "
            f"{practical['successes']}/{practical['total']} | "
            f"{conditional['successes']}/{conditional['total'] or 'N/A'} |"
        )

    lines.extend(
        [
            "",
            "## Matched mechanism panel",
            "",
            "| Arm | Eligible | Strict/eligible |",
            "|---|---:|---:|",
        ]
    )
    for arm in MECHANISM_ARMS:
        aggregate = payload["panels"]["mechanism"]["arms"][arm]["overall"]
        conditional = aggregate["conditional_task_success"]
        lines.append(
            f"| {arm} | {str(aggregate['protocol']['eligible']).lower()} | "
            f"{conditional['successes']}/{conditional['total'] or 'N/A'} |"
        )

    lines.extend(
        [
            "",
            "Protocol failures are reported as compatibility outcomes, not task zeros. The practical panel still "
            "uses every planned task in its denominator; the mechanism panel reports task quality only when both "
            "matched protocols are eligible. No weighted agenticity score is computed.",
            "",
            "Raw task traces, component milestones, final virtual files, isolation snapshots, model identity, and "
            "source identity are stored in the adjacent JSON artifact.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_artifacts_v2(output: Path, payload: Mapping[str, Any]) -> None:
    """Atomically publish adjacent Markdown and JSON without overwriting either."""

    json_content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    markdown_content = _markdown_report_v2(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown = output.with_suffix(".md")
    temporary_paths: list[Path] = []

    def complete_temporary_file(target: Path, content: str) -> Path:
        descriptor, raw_path = tempfile.mkstemp(
            dir=output.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            text=True,
        )
        temporary = Path(raw_path)
        temporary_paths.append(temporary)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return temporary

    try:
        temporary_json = complete_temporary_file(output, json_content)
        temporary_markdown = complete_temporary_file(markdown, markdown_content)
        os.link(temporary_markdown, markdown)
        os.link(temporary_json, output)
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)


async def _run_protocol_gates(
    *,
    model: Model,
    model_name: str,
    base_url: str,
    api_key: str,
    disable_reasoning: bool,
    timeout_seconds: float,
    loaded_before: dict[str, Any],
    restored_rows: Mapping[tuple[str, int], dict[str, Any]] | None = None,
    checkpoint: Callable[[str, int, dict[str, Any]], None] | None = None,
) -> dict[str, ProtocolGateResult]:
    restored_rows = restored_rows or {}
    trials: dict[str, list[ProtocolTrial]] = {arm: [] for arm in PHYSICAL_ARMS}
    rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in PHYSICAL_ARMS}
    for trial_number in range(1, PROTOCOL_TRIALS + 1):
        for arm in _balanced_order(trial_number - 1, PHYSICAL_ARMS):
            key = (arm, trial_number)
            restored = restored_rows.get(key)
            if restored is not None:
                if restored.get("arm") != arm or restored.get("trial_number") != trial_number:
                    raise ValueError(f"Checkpoint protocol row identity mismatch: {key!r}")
                row = dict(restored)
                trial = ProtocolTrial.model_validate(row.get("trial"))
            else:
                preflight = await _isolated_preflight(base_url, model_name, expected_state=loaded_before)
                if not preflight["ok"]:
                    trial = ProtocolTrial(
                        trial_id=f"{arm}-t{trial_number}",
                        status=ProtocolStatus.TRANSPORT_ERROR,
                        detail=redact_text(f"Preflight failed: {preflight['error']}"),
                        latency_seconds=0,
                    )
                    row = {
                        "arm": arm,
                        "trial_number": trial_number,
                        "trial": trial.model_dump(mode="json"),
                        "preflight": preflight,
                        "postflight": None,
                    }
                else:
                    trial, row = await run_protocol_trial(
                        arm=arm,
                        trial_number=trial_number,
                        model=model,
                        base_url=base_url,
                        api_key=api_key,
                        model_name=model_name,
                        disable_reasoning=disable_reasoning,
                        timeout_seconds=timeout_seconds,
                    )
                    row["preflight"] = preflight
                    postflight = await _isolated_preflight(base_url, model_name, expected_state=loaded_before)
                    row["postflight"] = postflight
                    if not postflight["ok"] and trial.status is ProtocolStatus.COMPATIBLE:
                        trial = ProtocolTrial(
                            trial_id=trial.trial_id,
                            status=ProtocolStatus.TRANSPORT_ERROR,
                            detail=redact_text(f"Postflight failed: {postflight['error']}"),
                            latency_seconds=trial.latency_seconds,
                        )
                        row["trial"] = trial.model_dump(mode="json")
                        row["error"] = trial.detail
                if checkpoint is not None:
                    checkpoint(arm, trial_number, row)
            trials[arm].append(trial)
            rows[arm].append(row)

    return {
        arm: ProtocolGateResult(
            eligibility=ProtocolEligibility(model_id=model_name, arm=arm, trials=tuple(trials[arm])),
            rows=tuple(rows[arm]),
        )
        for arm in PHYSICAL_ARMS
    }


async def run_benchmark_v2(args: argparse.Namespace) -> dict[str, Any]:
    """Run protocol calibration, deduplicated physical tasks, and both panels."""

    cases = _validate_selection_v2(args)
    output = _resolve_output_path(args.output or _default_output_v2(args.model), args.model)
    source_before = _source_metadata()
    _require_source_traceable(source_before, allow_dirty=args.allow_dirty)

    initial_preflight = await _isolated_preflight(args.base_url, args.model)
    if not initial_preflight["ok"]:
        raise RuntimeError(initial_preflight["error"])
    loaded_before = initial_preflight["loaded_state"]
    metadata_before = await _model_metadata(args.base_url, args.model)
    if metadata_before is None:
        raise RuntimeError("LM Studio model metadata became unavailable after the isolation preflight.")

    reasoning_capability = _reasoning_capability(metadata_before)
    disable_reasoning = reasoning_capability["available"]
    base_settings = {**_pydantic_model_settings(disable_reasoning), "max_tokens": MAX_OUTPUT_TOKENS}
    client = _benchmark_openai_client(
        base_url=args.base_url,
        api_key=args.api_key,
        host_deadline_seconds=args.timeout,
    )
    provider = OpenAIProvider(openai_client=client)

    def model_for_seed(seed: int) -> OpenAIChatModel:
        return _openai_model_for_seed(
            model_name=args.model,
            provider=provider,
            base_settings=base_settings,
            seed=seed,
        )

    protocol_model = model_for_seed(7)
    reasoning_probe: dict[str, Any] | None = None
    if disable_reasoning:
        try:
            reasoning_probe = await _reasoning_off_probe(client, args.model)
        except Exception:
            await client.close()
            raise
        if not reasoning_probe["verified"] and not args.allow_unverified_reasoning_off:
            await client.close()
            raise RuntimeError(
                "LM Studio accepted reasoning_effort=none but did not expose zero-token accounting; "
                "the reasoning-off condition is unverified."
            )

    checkpoint_file = _checkpoint_path(output, getattr(args, "checkpoint", None))
    checkpoint_header = {
        "suite": SUITE_ID,
        "suite_version": SUITE_VERSION,
        "model": args.model,
        "model_identity": _model_identity(metadata_before),
        "loaded_state": loaded_before,
        "source": source_before,
        "base_url": _artifact_base_url(args.base_url),
        "case_ids": [case.id for case in cases],
        "fixture_sha256": _sha256_json(_fixture_payload_v2(cases)),
        "physical_arms": list(PHYSICAL_ARMS),
        "protocol_trials": PROTOCOL_TRIALS,
        "protocol_required": PROTOCOL_REQUIRED,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "max_observation_chars": MAX_OBSERVATION_CHARS,
        "output_retries": OUTPUT_RETRIES,
        "transport_retries": TRANSPORT_RETRIES,
        "timeout_seconds": args.timeout,
        "reasoning_disabled": disable_reasoning,
    }
    restored_protocol, restored_tasks = _prepare_checkpoint(
        path=checkpoint_file,
        header_payload=checkpoint_header,
        resume=bool(getattr(args, "resume", False)),
    )

    def checkpoint_protocol(arm: str, trial_number: int, row: dict[str, Any]) -> None:
        _append_checkpoint(
            checkpoint_file,
            {
                "kind": "protocol",
                "arm": arm,
                "trial_number": trial_number,
                "row": row,
            },
        )

    def checkpoint_task(arm: str, case_id: str, row: dict[str, Any]) -> None:
        _append_checkpoint(
            checkpoint_file,
            {"kind": "task", "arm": arm, "case_id": case_id, "row": row},
        )

    protocol_gates: dict[str, ProtocolGateResult]
    results: list[dict[str, Any]] = []
    evaluations: dict[str, list[TaskEvaluation]] = {arm: [] for arm in PHYSICAL_ARMS}
    try:
        protocol_gates = await _run_protocol_gates(
            model=protocol_model,
            model_name=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            disable_reasoning=disable_reasoning,
            timeout_seconds=args.timeout,
            loaded_before=loaded_before,
            restored_rows=restored_protocol,
            checkpoint=checkpoint_protocol,
        )
        eligibility = {arm: gate.eligibility for arm, gate in protocol_gates.items()}
        task_arms = required_task_arms(eligibility)
        _append_checkpoint(
            checkpoint_file,
            {
                "kind": "selection",
                "task_physical_arms": list(task_arms),
                "eligibility_sha256": _sha256_json(
                    {arm: value.model_dump(mode="json") for arm, value in eligibility.items()}
                ),
            },
        )
        execution_index = 0
        for case_index, case in enumerate(cases):
            for arm in _balanced_order(case_index, task_arms):
                execution_index += 1
                key = (arm, case.id)
                restored = restored_tasks.get(key)
                if restored is not None:
                    if restored.get("physical_arm") != arm or restored.get("case_id") != case.id:
                        raise ValueError(f"Checkpoint task row identity mismatch: {key!r}")
                    row = dict(restored)
                    evaluation = TaskEvaluation.model_validate(row.get("evaluation"))
                else:
                    preflight = await _isolated_preflight(args.base_url, args.model, expected_state=loaded_before)
                    if not preflight["ok"]:
                        world = AgenticityWorldV2(case)
                        preflight_error = redact_text(f"Preflight failed: {preflight['error']}")
                        evaluation = _unscored_task_evaluation(
                            model_id=args.model,
                            arm=arm,
                            pair_id=case.id,
                            status=TaskExecutionStatus.TRANSPORT_ERROR,
                            detail=preflight_error,
                        )
                        row = {
                            "case_id": case.id,
                            "pair_id": case.id,
                            "archetype": case.archetype,
                            "tier": case.tier,
                            "fixture_seed": case.fixture_seed,
                            "execution_index": execution_index,
                            "physical_arm": arm,
                            "status": "infrastructure_error",
                            "answer": None,
                            "score_v2": None,
                            "evaluation": evaluation.model_dump(mode="json"),
                            "score_valid": False,
                            "failure_class": TaskExecutionStatus.TRANSPORT_ERROR.value,
                            "latency_seconds": 0,
                            "requests": None,
                            "usage": None,
                            "action_tool_calls": 0,
                            "tool_calls": [],
                            "changed_paths": [],
                            "final_state_hash": world.state_hash,
                            "final_files": world.files,
                            "run": None,
                            "error": preflight_error,
                            "preflight": preflight,
                            "postflight": None,
                            "source_identity": source_before,
                            "model_identity": _model_identity(metadata_before),
                        }
                    else:
                        row, evaluation = await run_task(
                            arm=arm,
                            case=case,
                            execution_index=execution_index,
                            model=model_for_seed(case.fixture_seed),
                            base_url=args.base_url,
                            api_key=args.api_key,
                            model_name=args.model,
                            disable_reasoning=disable_reasoning,
                            timeout_seconds=args.timeout,
                            preflight=preflight,
                            source_identity=source_before,
                            model_identity=_model_identity(metadata_before),
                        )
                        postflight = await _isolated_preflight(
                            args.base_url,
                            args.model,
                            expected_state=loaded_before,
                        )
                        row["postflight"] = postflight
                        if not postflight["ok"]:
                            postflight_error = redact_text(f"Postflight failed: {postflight['error']}")
                            evaluation = _unscored_task_evaluation(
                                model_id=args.model,
                                arm=arm,
                                pair_id=case.id,
                                status=TaskExecutionStatus.TRANSPORT_ERROR,
                                detail=postflight_error,
                            )
                            row["status"] = "infrastructure_error"
                            row["score_v2"] = None
                            row["evaluation"] = evaluation.model_dump(mode="json")
                            row["score_valid"] = False
                            row["failure_class"] = TaskExecutionStatus.TRANSPORT_ERROR.value
                            row["error"] = f"{row['error']}; {postflight_error}" if row["error"] else postflight_error
                    checkpoint_task(arm, case.id, row)
                results.append(row)
                evaluations[arm].append(evaluation)
    finally:
        await client.close()

    metadata_after = await _model_metadata(args.base_url, args.model)
    loaded_after = await _loaded_state(args.base_url)
    final_isolation = _isolation_assessment(loaded_after, args.model, expected_state=loaded_before)
    source_after = _source_metadata()
    if not args.allow_dirty:
        _require_source_traceable(source_after, allow_dirty=False)
        if not _source_identity_unchanged(source_before, source_after):
            raise RuntimeError("Refusing to publish because the benchmark source identity changed during the run.")

    eligibility = {arm: gate.eligibility for arm, gate in protocol_gates.items()}
    panels = build_panels(
        model_id=args.model,
        cases=cases,
        physical_eligibility=eligibility,
        physical_evaluations=evaluations,
    )
    reasoning_policy, reasoning_verified = _reasoning_outcome(disable_reasoning, reasoning_probe)
    model_identity_before = _model_identity(metadata_before)
    model_identity_after = _model_identity(metadata_after)
    task_arms = required_task_arms(eligibility)
    expected_rows = len(cases) * len(task_arms)
    completeness = {
        "expected_rows_present": len(results) == expected_rows,
        **_execution_completeness(
            protocol_gates=protocol_gates,
            task_arms=task_arms,
            evaluations=evaluations,
        ),
        "final_model_isolation_matches_initial": bool(final_isolation["ok"]),
        "model_identity_matches_initial": model_identity_after is not None
        and model_identity_after == model_identity_before,
        "reasoning_condition_verified": reasoning_verified,
        "source_identity_unchanged": _source_identity_unchanged(source_before, source_after),
    }
    payload = {
        "metadata": {
            "timestamp": datetime.now(UTC).isoformat(),
            "suite": SUITE_ID,
            "suite_version": SUITE_VERSION,
            "base_url": _artifact_base_url(args.base_url),
            "model": args.model,
            "model_metadata_before": metadata_before,
            "model_metadata_after": metadata_after,
            "model_identity_before": model_identity_before,
            "model_identity_after": model_identity_after,
            "loaded_state_before": loaded_before,
            "loaded_state_after": loaded_after,
            "physical_arms": list(PHYSICAL_ARMS),
            "task_physical_arms": list(task_arms),
            "system_arms": list(SYSTEM_ARMS),
            "mechanism_arms": list(MECHANISM_ARMS),
            "comparison_complete": all(completeness.values()),
            "comparison_completeness": completeness,
            "resumed_from_checkpoint": bool(getattr(args, "resume", False)),
            "restored_protocol_trials": len(restored_protocol),
            "restored_task_rows": len(restored_tasks),
            "final_isolation_assessment": final_isolation,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "lm_studio_cli_version": _lm_studio_cli_version(),
            "pydantic_ai_version": _package_version("pydantic-ai-slim"),
            "sgr_agent_core_version": _package_version("sgr-agent-core"),
            "fixture_sha256": _sha256_json(_fixture_payload_v2(cases)),
            "instructions_sha256": _sha256_json(AGENTIC_INSTRUCTIONS),
            "source": source_before,
            "source_after": source_after,
            "temperature": 0,
            "model_seed": "case.fixture_seed",
            "protocol_model_seed": 7,
            "fixture_seeds": sorted({case.fixture_seed for case in cases}),
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "max_observation_chars": MAX_OBSERVATION_CHARS,
            "task_budgets": {
                tier: {
                    "max_action_calls": next(case.max_action_calls for case in cases if case.tier == tier),
                    "max_model_requests": next(case.max_model_requests for case in cases if case.tier == tier),
                }
                for tier in ("guided", "discoverable", "recovery")
                if any(case.tier == tier for case in cases)
            },
            "protocol_trials": PROTOCOL_TRIALS,
            "protocol_required": PROTOCOL_REQUIRED,
            "output_retries": {
                "pydantic-sgr": OUTPUT_RETRIES,
                "pydantic-react": OUTPUT_RETRIES,
                "pydantic-tool-calling": 0,
                "upstream-sgr": None,
            },
            "transport_retries": TRANSPORT_RETRIES,
            "outer_arm_timeout_seconds": args.timeout,
            "reasoning": {
                "policy": reasoning_policy,
                "capability": reasoning_capability,
                "probe": reasoning_probe,
            },
            "notes": [
                "Protocol eligibility is five micro-trials with a four-of-five threshold and is not a task score.",
                "Every task execution receives a fresh agent, virtual workspace, and empty history.",
                "The full physical arm order rotates across task pairs; upstream does not receive a fixed position.",
                "Physical runs shared by the system and mechanism panels are executed once and projected twice.",
                "The practical system panel keeps protocol-ineligible attempts in its planned denominator.",
                "The mechanism panel compares SGR and public ReAct on the same PydanticAI text-JSON transport.",
                "No weighted agenticity score is computed.",
            ],
        },
        "cases": [
            {
                "id": case.id,
                "archetype": case.archetype,
                "tier": case.tier,
                "fixture_seed": case.fixture_seed,
                "prompt": case.prompt,
                "expected_answer": case.expected_answer,
                "prompt_sha256": _sha256_json(case.prompt),
                "initial_state_sha256": case.initial_state_hash,
                "gold_tool_calls": case.gold_tool_calls,
                "max_action_calls": case.max_action_calls,
                "max_model_requests": case.max_model_requests,
            }
            for case in cases
        ],
        "protocol": {
            arm: {
                "eligibility": gate.eligibility.model_dump(mode="json"),
                "trials": list(gate.rows),
            }
            for arm, gate in protocol_gates.items()
        },
        "panels": panels,
        "results": results,
    }
    _write_artifacts_v2(output, payload)
    checkpoint_file.unlink(missing_ok=True)
    return payload


def parser_v2() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--api-key", default="lm-studio")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=[case.id for case in AGENTICITY_CASES_V2],
        default=[case.id for case in AGENTICITY_CASES_V2],
    )
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--output", help="JSON artifact path; an adjacent Markdown report is also generated.")
    parser.add_argument("--checkpoint", help="JSONL checkpoint path; defaults to a stable temporary path.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an exact checkpoint; repeat --output or pass --checkpoint.",
    )
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--allow-unverified-reasoning-off", action="store_true")
    return parser


def main() -> None:
    args = parser_v2().parse_args()
    payload = asyncio.run(run_benchmark_v2(args))
    print(json.dumps(payload["panels"], indent=2))


if __name__ == "__main__":
    main()
