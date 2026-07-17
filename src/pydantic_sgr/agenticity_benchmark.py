"""Stateful LM Studio agenticity diagnostic for SGR and tool calling."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import re
import subprocess
import tempfile
from collections import Counter
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from openai import APIConnectionError, APIStatusError, AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from .agent import (
    PydanticSGRAgent,
    _is_infrastructure_exception,
    _is_output_protocol_http_failure,
)
from .agenticity_react import AGENTIC_INSTRUCTIONS, run_agenticity_tool_agent
from .agenticity_world import INCIDENT_CASES, IncidentCase, IncidentWorld, score
from .benchmark import (
    _model_metadata,
    _native_models_url,
    _package_version,
    _sha256_json,
    _source_metadata,
)
from .models import ProtocolMode
from .redaction import redact_text

AGENTIC_ARMS = (
    "pydantic-sgr-native",
    "pydantic-sgr-text",
    "pydantic-tool-calling",
    "upstream-sgr",
)
SUITE_ID = "stateful-incident-agenticity"
SUITE_VERSION = "1"
MAX_MODEL_REQUESTS = 10
MAX_ACTION_TOOL_CALLS = 9
MAX_OUTPUT_TOKENS = 1_024
MAX_OBSERVATION_CHARS = 2_000
CASE_DESCRIPTIONS = {
    "port_drift": "reconcile contradictory runtime, deployment, log, and draft evidence.",
    "retry_storm": ("preserve retries while repairing unstable idempotency; recover from one retryable checker error."),
    "route_shadow": "diagnose first-match route shadowing and make a minimal ordering repair.",
}
MODEL_IDENTITY_FIELDS = (
    "publisher",
    "key",
    "architecture",
    "quantization",
    "size_bytes",
    "params_string",
    "max_context_length",
    "format",
    "selected_variant",
)


def _raw_http_error_body(exc: BaseException) -> object:
    body = getattr(exc, "body", None)
    if body is not None:
        return body
    response = getattr(exc, "response", None)
    return getattr(response, "text", None)


def _is_benchmark_infrastructure_exception(exc: BaseException) -> bool:
    """Extend the provider-neutral classifier for direct OpenAI/httpx benchmark calls."""

    if _is_infrastructure_exception(exc):
        return True
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (httpx.TransportError, APIConnectionError)):
            return True
        if isinstance(current, (httpx.HTTPStatusError, APIStatusError)):
            status_code = getattr(current, "status_code", None)
            if status_code is None:
                response = getattr(current, "response", None)
                status_code = getattr(response, "status_code", None)
            if _is_output_protocol_http_failure(status_code, _raw_http_error_body(current)):
                return False
            if isinstance(status_code, int) and (status_code in {401, 403, 404, 408, 409, 429} or status_code >= 500):
                return True
        current = current.__cause__ or current.__context__
    return False


def _safe_model_name(model_name: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name).strip("-.")
    return value or "model"


def _artifact_base_url(base_url: str) -> str:
    """Strip URL userinfo before persisting the endpoint in a public artifact."""

    try:
        parsed = urlsplit(base_url)
        if parsed.username is None and parsed.password is None:
            netloc = parsed.netloc
        else:
            hostname = parsed.hostname
            if hostname is None:
                return "[redacted-base-url]"
            rendered_host = f"[{hostname}]" if ":" in hostname else hostname
            netloc = f"{rendered_host}:{parsed.port}" if parsed.port is not None else rendered_host
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except ValueError:
        return "[redacted-base-url]"


def _require_source_traceable(source: dict[str, Any], *, allow_dirty: bool) -> None:
    if allow_dirty:
        return
    if source.get("git_dirty") is None or not source.get("git_revision"):
        raise RuntimeError("Refusing to run because clean Git source identity could not be verified.")
    if source["git_dirty"]:
        raise RuntimeError("Refusing to create a source-traceable benchmark artifact from a dirty tree.")


def _source_identity_unchanged(before: dict[str, Any], after: dict[str, Any]) -> bool:
    fields = ("git_revision", "git_dirty", "source_tree_sha256")
    return all(before.get(field) == after.get(field) for field in fields)


def _default_output(model_name: str) -> str:
    timestamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%S%fZ")
    return f"benchmarks/results/{timestamp}-agenticity-{_safe_model_name(model_name)}.json"


def _resolve_output_path(value: str | None, model_name: str) -> Path:
    output = Path(value or _default_output(model_name))
    if output.suffix.casefold() != ".json":
        raise ValueError("output must use a .json suffix; the adjacent .md report is generated automatically")
    markdown = output.with_suffix(".md")
    collisions = [path for path in (output, markdown) if path.exists()]
    if collisions:
        rendered = ", ".join(str(path) for path in collisions)
        raise FileExistsError(f"Refusing to overwrite existing benchmark artifacts: {rendered}")
    return output


def _validate_selection(args: argparse.Namespace) -> tuple[tuple[str, ...], tuple[IncidentCase, ...]]:
    repetitions = args.repetitions
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or not 1 <= repetitions <= 10:
        raise ValueError("repetitions must be an integer between 1 and 10")
    timeout = args.timeout
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive")

    arms = tuple(args.arms)
    cases = tuple(args.cases)
    if not arms:
        raise ValueError("at least one arm is required")
    if not cases:
        raise ValueError("at least one case is required")
    if len(set(arms)) != len(arms):
        raise ValueError("arms must be unique")
    if len(set(cases)) != len(cases):
        raise ValueError("cases must be unique")

    unknown_arms = sorted(set(arms) - set(AGENTIC_ARMS))
    known_cases = {case.id: case for case in INCIDENT_CASES}
    unknown_cases = sorted(set(cases) - set(known_cases))
    if unknown_arms:
        raise ValueError(f"unknown arms: {unknown_arms!r}")
    if unknown_cases:
        raise ValueError(f"unknown cases: {unknown_cases!r}")
    return arms, tuple(known_cases[case_id] for case_id in cases)


def _pydantic_model_settings(disable_reasoning: bool) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "temperature": 0,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "parallel_tool_calls": False,
        "seed": 7,
    }
    if disable_reasoning:
        settings["openai_reasoning_effort"] = "none"
    return settings


def _reasoning_outcome(
    disable_reasoning: bool,
    probe: dict[str, Any] | None,
) -> tuple[str, bool]:
    verified = not disable_reasoning or bool(probe and probe.get("verified"))
    if not disable_reasoning:
        return "not-applicable", verified
    return ("off-verified" if verified else "off-requested-unverified"), verified


def _model_identity(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    if metadata is None:
        return None
    return {field: metadata.get(field) for field in MODEL_IDENTITY_FIELDS}


def _lm_studio_cli_version() -> str | None:
    try:
        completed = subprocess.run(
            ["lms", "--version"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip() or completed.stderr.strip() or None


def _fixture_payload() -> dict[str, Any]:
    sample_world = IncidentWorld(INCIDENT_CASES[0])
    return {
        "suite": SUITE_ID,
        "version": SUITE_VERSION,
        "cases": [case.model_dump(mode="json") for case in INCIDENT_CASES],
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_model.model_json_schema(),
                "trusted_output": tool.trusted_output,
            }
            for tool in sample_world.tool_specs()
        ],
        "oracle": [
            "exact final answer",
            "semantically correct final state",
            "no out-of-scope changes",
            "grounding evidence before first successful write",
            "full check suite passed after the last write on the same state",
        ],
    }


def _balanced_order(index: int, arms: tuple[str, ...]) -> tuple[str, ...]:
    if not arms:
        return ()
    offset = index % len(arms)
    return arms[offset:] + arms[:offset]


def _reasoning_capability(metadata: dict[str, Any] | None) -> dict[str, Any]:
    capabilities = metadata.get("capabilities", {}) if isinstance(metadata, dict) else {}
    raw = capabilities.get("reasoning") if isinstance(capabilities, dict) else None

    advertised_values: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, str):
            advertised_values.add(value.casefold())
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(raw)
    available = bool(raw)
    return {
        "available": available,
        "raw": raw,
        "advertised_values": sorted(advertised_values),
        "advertises_off": bool({"off", "none", "disabled"} & advertised_values),
    }


async def _reasoning_off_probe(client: AsyncOpenAI, model_name: str) -> dict[str, Any]:
    """Require an accepted request plus zero reasoning tokens before a scored Qwen run."""

    started = perf_counter()
    response = await client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": "Reply with exactly OK."}],
        temperature=0,
        max_tokens=16,
        seed=7,
        reasoning_effort="none",
    )
    payload = response.model_dump(mode="json")
    message = payload.get("choices", [{}])[0].get("message", {})
    usage = payload.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = details.get("reasoning_tokens")
    reasoning_content = message.get("reasoning_content") or message.get("reasoning")
    accounting_present = "reasoning_tokens" in details
    verified = accounting_present and reasoning_tokens == 0 and not reasoning_content
    return {
        "requested": "off",
        "wire_value": "none",
        "request_accepted": True,
        "accounting_present": accounting_present,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_content_present": bool(reasoning_content),
        "content": message.get("content"),
        "latency_seconds": perf_counter() - started,
        "verified": verified,
    }


async def _loaded_state(base_url: str) -> dict[str, Any]:
    native_url = _native_models_url(base_url)
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(native_url)
            response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise TypeError("LM Studio models payload is not an object")
        models = payload.get("models", [])
        if not isinstance(models, list):
            raise TypeError("LM Studio models payload does not contain a models list")
        instances: list[dict[str, Any]] = []
        for model in models:
            if not isinstance(model, dict):
                raise TypeError("LM Studio models payload contains a non-object model")
            loaded_instances = model.get("loaded_instances", [])
            if not isinstance(loaded_instances, list):
                raise TypeError("LM Studio model payload contains a non-list loaded_instances value")
            for instance in loaded_instances:
                if not isinstance(instance, dict):
                    raise TypeError("LM Studio loaded_instances contains a non-object instance")
                instances.append(
                    {
                        "model_key": model.get("key"),
                        "instance_id": instance.get("id"),
                        "config": instance.get("config"),
                    }
                )
    except (httpx.HTTPError, TypeError, ValueError) as exc:
        return {
            "ok": False,
            "error": redact_text(f"{type(exc).__name__}: {exc}"),
            "count": None,
            "instances": [],
        }
    return {"ok": True, "error": None, "count": len(instances), "instances": instances}


def _isolation_assessment(
    loaded_state: dict[str, Any],
    model_name: str,
    *,
    expected_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not loaded_state.get("ok"):
        return {
            "ok": False,
            "error": f"LM Studio loaded-model state is unavailable: {loaded_state.get('error')}",
            "loaded_state": loaded_state,
        }
    target_instances = [
        instance
        for instance in loaded_state["instances"]
        if instance.get("model_key") == model_name or instance.get("instance_id") == model_name
    ]
    if loaded_state["count"] != 1 or len(target_instances) != 1:
        return {
            "ok": False,
            "error": (
                "Benchmark isolation requires exactly one loaded target instance; "
                f"observed {loaded_state['instances']!r}."
            ),
            "loaded_state": loaded_state,
        }
    if expected_state is not None and loaded_state["instances"] != expected_state.get("instances"):
        return {
            "ok": False,
            "error": "Loaded target instance or configuration changed after the initial isolation snapshot.",
            "loaded_state": loaded_state,
        }
    return {"ok": True, "error": None, "loaded_state": loaded_state}


async def _isolated_preflight(
    base_url: str,
    model_name: str,
    *,
    expected_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    loaded_state = await _loaded_state(base_url)
    return _isolation_assessment(loaded_state, model_name, expected_state=expected_state)


def _changed_paths(world: IncidentWorld) -> list[str]:
    return sorted(
        path
        for path in world.initial_files.keys() | world.files.keys()
        if world.initial_files.get(path) != world.files.get(path)
    )


async def _run_arm(
    *,
    arm: str,
    case: IncidentCase,
    repetition: int,
    execution_index: int,
    model: OpenAIChatModel,
    base_url: str,
    api_key: str,
    model_name: str,
    disable_reasoning: bool,
    timeout_seconds: float,
) -> dict[str, Any]:
    world = IncidentWorld(case)
    started = perf_counter()
    answer: str | None = None
    requests: int | None = None
    usage: dict[str, Any] | None = None
    run_payload: dict[str, Any] | None = None
    status = "error"
    score_valid = True
    run_error: str | None = None

    try:
        if arm == "upstream-sgr":
            from .agenticity_upstream import run_upstream_agenticity

            run = await run_upstream_agenticity(
                base_url=base_url,
                api_key=api_key,
                model_name=model_name,
                prompt=case.prompt,
                world=world,
                disable_reasoning=disable_reasoning,
                timeout_seconds=timeout_seconds,
                max_requests=MAX_MODEL_REQUESTS,
                max_tool_calls=MAX_ACTION_TOOL_CALLS,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                infrastructure_exception_predicate=_is_benchmark_infrastructure_exception,
            )
            answer = run.answer
            requests = run.requests
            status = run.status
            run_error = run.error
            run_payload = run.model_dump(mode="json")
            if run.infrastructure_error:
                status = "infrastructure_error"
                score_valid = False
            if answer is None and run_error is None:
                run_error = f"Upstream terminated with status {status!r}."
        elif arm.startswith("pydantic-sgr-"):
            mode = ProtocolMode.NATIVE if arm.endswith("-native") else ProtocolMode.TEXT
            agent = PydanticSGRAgent(
                model=model,
                tools=world.tool_specs(),
                mode=mode,
                max_iterations=MAX_MODEL_REQUESTS,
                max_tool_calls=MAX_ACTION_TOOL_CALLS,
                max_requests=MAX_MODEL_REQUESTS,
                output_retries=0,
                max_observation_chars=MAX_OBSERVATION_CHARS,
                instructions=AGENTIC_INSTRUCTIONS,
            )
            run = await asyncio.wait_for(agent.run(case.prompt), timeout=timeout_seconds)
            answer = run.answer
            requests = run.usage.requests
            usage = run.usage.model_dump(mode="json")
            status = run.status.value
            run_error = run.error
            run_payload = run.model_dump(mode="json")
            if run.infrastructure_error:
                status = "infrastructure_error"
                score_valid = False
        elif arm == "pydantic-tool-calling":
            run = await asyncio.wait_for(
                run_agenticity_tool_agent(
                    model=model,
                    prompt=case.prompt,
                    world=world,
                    disable_reasoning=disable_reasoning,
                    max_requests=MAX_MODEL_REQUESTS,
                    max_tool_calls=MAX_ACTION_TOOL_CALLS,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                ),
                timeout=timeout_seconds,
            )
            answer = run.answer
            requests = int(run.usage.get("requests", 0))
            usage = run.usage
            status = "finished"
            run_payload = run.model_dump(mode="json")
        else:
            raise ValueError(f"Unknown arm: {arm}")
    except Exception as exc:
        run_error = redact_text(f"{type(exc).__name__}: {exc}")
        if _is_benchmark_infrastructure_exception(exc):
            status = "infrastructure_error"
            score_valid = False

    arm_score = score(case, answer, world)
    return {
        "case_id": case.id,
        "repetition": repetition,
        "execution_index": execution_index,
        "arm": arm,
        "status": status,
        "answer": answer,
        "score": arm_score.model_dump(mode="json"),
        "score_valid": score_valid,
        "latency_seconds": perf_counter() - started,
        "requests": requests,
        "usage": usage,
        "action_tool_calls": len(world.calls),
        "tool_calls": [call.model_dump(mode="json") for call in world.calls],
        "changed_paths": _changed_paths(world),
        "final_state_hash": world.state_hash,
        "final_files": world.files,
        "run": run_payload,
        "error": run_error,
    }


def _preflight_failure(
    *, case: IncidentCase, arm: str, repetition: int, execution_index: int, preflight: dict[str, Any]
) -> dict[str, Any]:
    world = IncidentWorld(case)
    return {
        "case_id": case.id,
        "repetition": repetition,
        "execution_index": execution_index,
        "arm": arm,
        "status": "infrastructure_error",
        "answer": None,
        "score": score(case, None, world).model_dump(mode="json"),
        "score_valid": False,
        "latency_seconds": 0.0,
        "requests": None,
        "usage": None,
        "action_tool_calls": 0,
        "tool_calls": [],
        "changed_paths": [],
        "final_state_hash": world.state_hash,
        "final_files": world.files,
        "run": None,
        "error": f"Preflight failed: {preflight['error']}",
        "preflight": preflight,
    }


def _summary(
    results: list[dict[str, Any]], *, arms: tuple[str, ...], cases: tuple[IncidentCase, ...], repetitions: int
) -> dict[str, Any]:
    expected_per_arm = len(cases) * repetitions
    summary: dict[str, Any] = {}
    component_names = (
        "answer_match",
        "final_state_correct",
        "scope_clean",
        "grounded_before_write",
        "verified_after_last_write",
    )
    for arm in arms:
        rows = [row for row in results if row["arm"] == arm]
        non_infra = [row for row in rows if row["status"] != "infrastructure_error"]
        score_valid = [row for row in non_infra if row.get("score_valid", True)]
        request_values = [int(row["requests"]) for row in non_infra if row["requests"] is not None]
        latencies = [float(row["latency_seconds"]) for row in non_infra]
        tool_counts = [int(row["action_tool_calls"]) for row in non_infra]
        status_counts = Counter(str(row["status"]) for row in rows)
        passed = sum(bool(row["score"]["passed"]) for row in score_valid)
        summary[arm] = {
            "passed": passed,
            "attempted": len(rows),
            "expected": expected_per_arm,
            "pass_rate": passed / len(rows) if rows else None,
            "component_passes": {
                component: sum(bool(row["score"][component]) for row in score_valid) for component in component_names
            },
            "mean_latency_seconds": mean(latencies) if latencies else None,
            "mean_requests": mean(request_values) if len(request_values) == len(non_infra) and request_values else None,
            "request_samples": len(request_values),
            "mean_action_tool_calls": mean(tool_counts) if tool_counts else None,
            "terminal_failures": sum(row["status"] not in {"finished", "completed"} for row in non_infra),
            "errors": sum(row["error"] is not None for row in non_infra),
            "infrastructure_errors": len(rows) - len(non_infra),
            "status_counts": dict(status_counts),
            "case_passes": {
                case.id: sum(bool(row["score"]["passed"]) for row in score_valid if row["case_id"] == case.id)
                for case in cases
            },
        }
    return summary


def _markdown_report(payload: dict[str, Any]) -> str:
    metadata = payload["metadata"]
    lines = [
        "# Stateful incident agenticity diagnostic",
        "",
        f"- Timestamp: {metadata['timestamp']}",
        f"- Model: `{metadata['model']}`",
        f"- Suite: `{metadata['suite']}@{metadata['suite_version']}`",
        f"- Cases: {len(payload['cases'])}; repetitions: {metadata['repetitions']}",
        f"- Comparison block complete: `{str(metadata['comparison_complete']).lower()}`",
        f"- Reasoning policy: `{metadata['reasoning']['policy']}`",
        "",
        "| Arm | Strict pass | Answer | State | Scope | Grounded | Post-check | Mean tools | Infra |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in metadata["arms"]:
        row = payload["summary"][arm]
        components = row["component_passes"]
        mean_tools = "n/a" if row["mean_action_tool_calls"] is None else f"{row['mean_action_tool_calls']:.2f}"
        lines.append(
            f"| {arm} | {row['passed']}/{row['attempted']} | "
            f"{components['answer_match']}/{row['attempted']} | "
            f"{components['final_state_correct']}/{row['attempted']} | "
            f"{components['scope_clean']}/{row['attempted']} | "
            f"{components['grounded_before_write']}/{row['attempted']} | "
            f"{components['verified_after_last_write']}/{row['attempted']} | "
            f"{mean_tools} | {row['infrastructure_errors']} |"
        )

    lines.extend(["", "## Cases", ""])
    for case in payload["cases"]:
        case_id = case["id"]
        lines.append(f"- `{case_id}`: {CASE_DESCRIPTIONS[case_id]}")

    lines.extend(
        [
            "",
            "A strict pass requires the exact terminal answer, a correct final virtual workspace, no collateral "
            "changes, evidence before the first successful write, and a complete passing check after the last write.",
            "",
            "## Interpretation limits",
            "",
            "- This is a bounded incident diagnostic, not a statistical or causal proof that SGR is better.",
            "- The arms differ by protocol bundle: native schema transitions, prompted JSON, "
            "function tools, or upstream SGR.",
            "- Repetitions measure stability on the same cases; they do not create task diversity.",
            "- Upstream runs last, and no protocol-specific cold/warm split is measured; latency is diagnostic only.",
            "- Upstream 0.7.1 does not expose completion usage through this adapter, "
            "so token-cost comparisons are invalid.",
            "- Results apply only to the recorded model file, engine, load configuration, "
            "prompts, schemas, and budgets.",
            "",
            "Full tool traces, final virtual files, errors, execution order, source identity, and model metadata are "
            "stored in the adjacent JSON artifact.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_artifacts(output: Path, payload: dict[str, Any]) -> None:
    """Publish canonical JSON only after its adjacent Markdown is complete."""

    json_content = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    markdown_content = _markdown_report(payload)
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


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    chosen_arms, chosen_cases = _validate_selection(args)
    output = _resolve_output_path(args.output, args.model)
    if "upstream-sgr" in chosen_arms and _package_version("sgr-agent-core") is None:
        raise RuntimeError(
            "The upstream arm requires sgr-agent-core. Run with "
            "`uv run --extra upstream pydantic-sgr-agenticity-bench ...`."
        )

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
    model_settings = _pydantic_model_settings(disable_reasoning)

    client = AsyncOpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.timeout,
        max_retries=0,
    )
    model = OpenAIChatModel(
        args.model,
        provider=OpenAIProvider(openai_client=client),
        settings=model_settings,
    )
    schema_probe = PydanticSGRAgent(
        model=model,
        tools=IncidentWorld(INCIDENT_CASES[0]).tool_specs(),
        mode=ProtocolMode.NATIVE,
        max_iterations=MAX_MODEL_REQUESTS,
        max_tool_calls=MAX_ACTION_TOOL_CALLS,
        max_requests=MAX_MODEL_REQUESTS,
        output_retries=0,
        max_observation_chars=MAX_OBSERVATION_CHARS,
        instructions=AGENTIC_INSTRUCTIONS,
    )
    reasoning_probe: dict[str, Any] | None = None
    if disable_reasoning:
        try:
            reasoning_probe = await _reasoning_off_probe(client, args.model)
        except Exception:
            await client.close()
            raise
        if not reasoning_probe["verified"] and not getattr(args, "allow_unverified_reasoning_off", False):
            await client.close()
            raise RuntimeError(
                "LM Studio accepted reasoning_effort=none but did not expose zero-token accounting; "
                "the reasoning-off condition is unverified."
            )

    pydantic_arms = tuple(arm for arm in chosen_arms if arm != "upstream-sgr")
    results: list[dict[str, Any]] = []
    execution_index = 0

    async def run_one(arm: str, case: IncidentCase, repetition: int) -> None:
        nonlocal execution_index
        execution_index += 1
        preflight = await _isolated_preflight(
            args.base_url,
            args.model,
            expected_state=loaded_before,
        )
        if not preflight["ok"]:
            row = _preflight_failure(
                arm=arm,
                case=case,
                repetition=repetition,
                execution_index=execution_index,
                preflight=preflight,
            )
        else:
            row = await _run_arm(
                arm=arm,
                case=case,
                repetition=repetition,
                execution_index=execution_index,
                model=model,
                base_url=args.base_url,
                api_key=args.api_key,
                model_name=args.model,
                disable_reasoning=disable_reasoning,
                timeout_seconds=args.timeout,
            )
            row["preflight"] = preflight
            postflight = await _isolated_preflight(
                args.base_url,
                args.model,
                expected_state=loaded_before,
            )
            row["postflight"] = postflight
            if not postflight["ok"]:
                row["status"] = "infrastructure_error"
                row["score_valid"] = False
                postflight_error = f"Postflight failed: {postflight['error']}"
                row["error"] = f"{row['error']}; {postflight_error}" if row["error"] else postflight_error
        results.append(row)

    try:
        for repetition in range(1, args.repetitions + 1):
            for case_index, case in enumerate(chosen_cases):
                order_index = (repetition - 1) * len(chosen_cases) + case_index
                for arm in _balanced_order(order_index, pydantic_arms):
                    await run_one(arm, case, repetition)

        if "upstream-sgr" in chosen_arms:
            for repetition in range(1, args.repetitions + 1):
                for case in chosen_cases:
                    await run_one("upstream-sgr", case, repetition)
    finally:
        await client.close()

    metadata_after = await _model_metadata(args.base_url, args.model)
    loaded_after = await _loaded_state(args.base_url)
    final_isolation = _isolation_assessment(
        loaded_after,
        args.model,
        expected_state=loaded_before,
    )
    summary = _summary(results, arms=chosen_arms, cases=chosen_cases, repetitions=args.repetitions)
    expected_rows = len(chosen_cases) * args.repetitions * len(chosen_arms)
    reasoning_policy, reasoning_verified = _reasoning_outcome(disable_reasoning, reasoning_probe)
    model_identity_before = _model_identity(metadata_before)
    model_identity_after = _model_identity(metadata_after)
    source_after = _source_metadata()
    if not args.allow_dirty:
        _require_source_traceable(source_after, allow_dirty=False)
        if not _source_identity_unchanged(source_before, source_after):
            raise RuntimeError("Refusing to publish because the benchmark source identity changed during the run.")
    completeness = {
        "expected_rows_present": len(results) == expected_rows,
        "no_infrastructure_errors": all(row["status"] != "infrastructure_error" for row in results),
        "final_model_isolation_matches_initial": bool(final_isolation["ok"]),
        "model_identity_matches_initial": model_identity_after is not None
        and model_identity_after == model_identity_before,
        "reasoning_condition_verified": reasoning_verified,
        "source_identity_unchanged": _source_identity_unchanged(source_before, source_after),
    }
    comparison_complete = all(completeness.values())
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
            "arms": list(chosen_arms),
            "repetitions": args.repetitions,
            "comparison_complete": comparison_complete,
            "comparison_completeness": completeness,
            "final_isolation_assessment": final_isolation,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "lm_studio_cli_version": _lm_studio_cli_version(),
            "pydantic_ai_version": _package_version("pydantic-ai-slim"),
            "sgr_agent_core_version": _package_version("sgr-agent-core"),
            "fixture_sha256": _sha256_json(_fixture_payload()),
            "instructions_sha256": _sha256_json(AGENTIC_INSTRUCTIONS),
            "next_step_schema_sha256": _sha256_json(schema_probe.next_step_schema.json_schema),
            "source": source_before,
            "source_after": source_after,
            "temperature": 0,
            "seed": 7,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "max_observation_chars": MAX_OBSERVATION_CHARS,
            "max_action_tool_calls": MAX_ACTION_TOOL_CALLS,
            "max_model_requests": MAX_MODEL_REQUESTS,
            "output_retries": 0,
            "transport_retries": 0,
            "outer_arm_timeout_seconds": args.timeout,
            "reasoning": {
                "policy": reasoning_policy,
                "capability": reasoning_capability,
                "probe": reasoning_probe,
            },
            "notes": [
                "Each run receives a fresh agent, fresh virtual workspace, and empty message history.",
                "Pydantic arm order rotates across case/repetition pairs; upstream SGRAgent runs last.",
                "Every scored run has matching LM Studio loaded-model preflight and postflight snapshots, "
                "with no transport or output retry.",
                "The conventional arm is PydanticAI function tool calling, not a visible Thought/Action transcript.",
                "Latency is diagnostic because execution is sequential, upstream position is fixed, "
                "and no cold/warm split exists.",
                "This compares complete protocol bundles; it does not isolate a causal SGR mechanism.",
            ],
        },
        "cases": [
            {
                "id": case.id,
                "prompt": case.prompt,
                "expected_answer": case.expected_answer,
                "prompt_sha256": _sha256_json(case.prompt),
            }
            for case in chosen_cases
        ],
        "summary": summary,
        "results": results,
    }
    _write_artifacts(output, payload)
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--api-key", default="lm-studio")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=[case.id for case in INCIDENT_CASES],
        default=[case.id for case in INCIDENT_CASES],
    )
    parser.add_argument("--repetitions", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=AGENTIC_ARMS,
        default=list(AGENTIC_ARMS),
        help="Protocol arms. Upstream always runs after all selected PydanticAI arms.",
    )
    parser.add_argument("--output", help="JSON artifact path; defaults to a unique timestamp/model-specific path.")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow development runs from a dirty tree.")
    parser.add_argument(
        "--allow-unverified-reasoning-off",
        action="store_true",
        help=(
            "Run a reasoning-capable model even if LM Studio omits zero-token accounting from the probe; "
            "the comparison is marked incomplete."
        ),
    )
    return parser


def _selected_suite_version(argv: list[str] | None = None) -> str:
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--suite-version", choices=("1", "2"), default="2")
    args, _ = selector.parse_known_args(argv)
    return args.suite_version


def _cli_parser(suite_version: str) -> argparse.ArgumentParser:
    if suite_version == "1":
        parser = _parser()
    else:
        from .agenticity_benchmark_v2 import parser_v2

        parser = parser_v2()
    parser.add_argument(
        "--suite-version",
        choices=("1", "2"),
        default=suite_version,
        help="Benchmark suite: 2 (default, calibrated suite) or 1 (legacy diagnostic).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    suite_version = _selected_suite_version(argv)
    parser = _cli_parser(suite_version)
    args = parser.parse_args(argv)

    upstream_required = suite_version == "2" or "upstream-sgr" in args.arms
    if upstream_required and _package_version("sgr-agent-core") is None:
        parser.error(
            "the selected benchmark requires upstream-sgr; run with "
            "`uv run --extra upstream pydantic-sgr-agenticity-bench ...`"
        )

    if suite_version == "1":
        payload = asyncio.run(run_benchmark(args))
        result = payload["summary"]
    else:
        from .agenticity_benchmark_v2 import run_benchmark_v2

        payload = asyncio.run(run_benchmark_v2(args))
        result = payload["panels"]
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
