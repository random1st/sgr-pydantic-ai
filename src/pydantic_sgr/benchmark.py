"""Single-run LM Studio compatibility smoke for upstream SGR and PydanticAI."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from .agent import PydanticSGRAgent
from .benchmark_world import FIXTURE, TASKS, BenchmarkWorld, TaskCase, score
from .models import ProtocolMode
from .react import run_react
from .redaction import redact_text

ARMS = (
    "pydantic-sgr-native",
    "pydantic-sgr-text",
    "pydantic-react",
    "upstream-sgr",
)

SGR_INSTRUCTIONS = """You are a deterministic schema-guided tool controller.
Return exactly one validated transition per response.
You MUST retrieve both requested opaque keys with lookup.
You MUST pass the returned values to calculate_total; never do the arithmetic yourself.
After calculation, select finish and set answer to only FINAL_EUR=<amount with two decimals>.
Keep decision and evidence short. Never invent an observation.
"""


def _sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _native_models_url(base_url: str) -> str:
    """Derive LM Studio's native models endpoint from an OpenAI-compatible URL."""

    parsed = urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    native_path = f"{path.rstrip('/')}/api/v1/models"
    if not native_path.startswith("/"):
        native_path = f"/{native_path}"
    return urlunsplit((parsed.scheme, parsed.netloc, native_path, "", ""))


def _source_metadata() -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    hasher = hashlib.sha256()
    source_paths = [
        root / "pyproject.toml",
        *sorted((root / "src").rglob("*.py")),
        *sorted((root / "tests").rglob("*.py")),
    ]
    for path in source_paths:
        if not path.is_file():
            continue
        hasher.update(str(path.relative_to(root)).encode())
        hasher.update(b"\0")
        hasher.update(path.read_bytes())

    def git(*args: str) -> str | None:
        try:
            completed = subprocess.run(
                ["git", *args],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return completed.stdout.strip()

    status = git("status", "--porcelain")
    return {
        "git_revision": git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "source_tree_sha256": hasher.hexdigest(),
    }


def _fixture_sha256() -> str:
    return _sha256_json(
        {
            "fixture": FIXTURE,
            "tasks": [case.model_dump(mode="json") for case in TASKS],
        }
    )


async def _model_metadata(base_url: str, model_name: str) -> dict[str, Any] | None:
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
        if any(not isinstance(model, dict) for model in models):
            raise TypeError("LM Studio models payload contains a non-object model")
        return next(
            (
                model
                for model in models
                if model.get("key") == model_name
                or any(instance.get("id") == model_name for instance in model.get("loaded_instances", []))
            ),
            None,
        )
    except (AttributeError, httpx.HTTPError, TypeError, ValueError):
        return None


async def _preflight(base_url: str, model_name: str) -> dict[str, Any]:
    metadata = await _model_metadata(base_url, model_name)
    if metadata is None:
        return {
            "ok": False,
            "error": "LM Studio model endpoint is unavailable or the model is unknown.",
            "loaded_instance_ids": [],
        }

    loaded_instance_ids = [
        str(instance.get("id")) for instance in metadata.get("loaded_instances", []) if instance.get("id")
    ]
    if not loaded_instance_ids:
        return {
            "ok": False,
            "error": f"Model {model_name!r} is available but not loaded in LM Studio.",
            "loaded_instance_ids": [],
        }
    return {"ok": True, "error": None, "loaded_instance_ids": loaded_instance_ids}


async def _run_arm(
    *,
    arm: str,
    case: TaskCase,
    model: OpenAIChatModel,
    base_url: str,
    api_key: str,
    model_name: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    world = BenchmarkWorld()
    started = perf_counter()
    try:
        if arm == "upstream-sgr":
            from .upstream import run_upstream_sgr

            run = await run_upstream_sgr(
                base_url=base_url,
                api_key=api_key,
                model_name=model_name,
                prompt=case.prompt,
                world=world,
                timeout_seconds=timeout_seconds,
            )
            answer = run.answer
            payload = run.model_dump(mode="json")
            requests = run.requests
            usage = None
            status = run.status
            run_error = run.error
            if answer is None and run_error is None:
                run_error = f"Upstream terminated with status {status!r}."
        elif arm.startswith("pydantic-sgr-"):
            mode = ProtocolMode.NATIVE if arm.endswith("-native") else ProtocolMode.TEXT
            agent = PydanticSGRAgent(
                model=model,
                tools=world.tool_specs(),
                mode=mode,
                max_iterations=4,
                max_tool_calls=3,
                max_requests=4,
                output_retries=0,
                max_observation_chars=2_000,
                instructions=SGR_INSTRUCTIONS,
            )
            run = await asyncio.wait_for(agent.run(case.prompt), timeout=timeout_seconds)
            answer = run.answer
            payload = run.model_dump(mode="json")
            requests = run.usage.requests
            usage = run.usage.model_dump(mode="json")
            status = run.status.value
            run_error = run.error
        elif arm == "pydantic-react":
            run = await asyncio.wait_for(
                run_react(
                    model=model,
                    prompt=case.prompt,
                    world=world,
                    max_requests=4,
                    max_tool_calls=3,
                ),
                timeout=timeout_seconds,
            )
            answer = run.answer
            payload = run.model_dump(mode="json")
            requests = int(run.usage.get("requests", 0))
            usage = run.usage
            status = "finished"
            run_error = None
        else:
            raise ValueError(f"Unknown arm: {arm}")
        arm_score = score(case, answer, world.calls)
        return {
            "case_id": case.id,
            "arm": arm,
            "status": status,
            "answer": answer,
            "score": arm_score.model_dump(mode="json"),
            "latency_seconds": perf_counter() - started,
            "requests": requests,
            "usage": usage,
            "tool_calls": [call.model_dump(mode="json") for call in world.calls],
            "run": payload,
            "error": run_error,
        }
    except Exception as exc:
        return {
            "case_id": case.id,
            "arm": arm,
            "status": "error",
            "answer": None,
            "score": score(case, None, world.calls).model_dump(mode="json"),
            "latency_seconds": perf_counter() - started,
            "requests": None,
            "usage": None,
            "tool_calls": [call.model_dump(mode="json") for call in world.calls],
            "run": None,
            "error": redact_text(f"{type(exc).__name__}: {exc}"),
        }


def _balanced_order(case_index: int, arms: tuple[str, ...] = ARMS) -> tuple[str, ...]:
    if not arms:
        return ()
    offset = case_index % len(arms)
    return arms[offset:] + arms[:offset]


def _preflight_failure(*, arm: str, case: TaskCase, preflight: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case.id,
        "arm": arm,
        "status": "infrastructure_error",
        "answer": None,
        "score": score(case, None, []).model_dump(mode="json"),
        "latency_seconds": 0,
        "requests": None,
        "usage": None,
        "tool_calls": [],
        "run": None,
        "error": f"Preflight failed: {preflight['error']}",
        "preflight": preflight,
    }


def _summary(results: list[dict[str, Any]], arms: tuple[str, ...] = ARMS) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in arms:
        rows = [row for row in results if row["arm"] == arm]
        evaluated_rows = [row for row in rows if row["status"] != "infrastructure_error"]
        passed = sum(bool(row["score"]["passed"]) for row in evaluated_rows)
        latencies = [float(row["latency_seconds"]) for row in evaluated_rows]
        request_values = [int(row["requests"]) for row in evaluated_rows if row["requests"] is not None]
        status_counts: dict[str, int] = {}
        for row in evaluated_rows:
            status = str(row["status"])
            status_counts[status] = status_counts.get(status, 0) + 1
        summary[arm] = {
            "passed": passed,
            "total": len(evaluated_rows),
            "attempted": len(rows),
            "pass_rate": passed / len(evaluated_rows) if evaluated_rows else None,
            "mean_latency_seconds": sum(latencies) / len(latencies) if latencies else None,
            "mean_requests": (
                sum(request_values) / len(request_values)
                if request_values and len(request_values) == len(evaluated_rows)
                else None
            ),
            "request_samples": len(request_values),
            "quality_failures": len(evaluated_rows) - passed,
            "terminal_failures": sum(row["status"] not in {"finished", "completed"} for row in evaluated_rows),
            "errors": sum(row["error"] is not None for row in evaluated_rows),
            "infrastructure_errors": len(rows) - len(evaluated_rows),
            "status_counts": status_counts,
        }
    return summary


def _markdown_report(payload: dict[str, Any]) -> str:
    report_caveats = payload["metadata"]["notes"][-2:]
    lines = [
        "# LM Studio smoke comparison",
        "",
        f"- Timestamp: {payload['metadata']['timestamp']}",
        f"- Model: `{payload['metadata']['model']}`",
        f"- PydanticAI: `{payload['metadata']['pydantic_ai_version']}`",
        f"- sgr-agent-core: `{payload['metadata']['sgr_agent_core_version']}`",
        f"- Cases: {len(payload['cases'])}; one run per case and arm",
        "",
        "| Arm | Passed | Mean requests | Mean latency (s) | Failures | Errors | Infra |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in payload["metadata"]["arms"]:
        row = payload["summary"][arm]
        mean_requests = "n/a" if row["mean_requests"] is None else f"{row['mean_requests']:.2f}"
        mean_latency = "n/a" if row["mean_latency_seconds"] is None else f"{row['mean_latency_seconds']:.2f}"
        lines.append(
            f"| {arm} | {row['passed']}/{row['total']} | {mean_requests} | {mean_latency} | "
            f"{row['quality_failures']} | {row['errors']} | {row['infrastructure_errors']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            *(f"- {caveat}" for caveat in report_caveats),
            "",
            "This is a single-run compatibility smoke, not a deterministic or statistical benchmark.",
            "The strict oracle requires the exact answer and evidence that both lookups "
            "plus the Decimal calculator ran.",
            "Pydantic SGR step traces, all tool calls, and captured failure messages are in the adjacent JSON file.",
            "",
        ]
    )
    return "\n".join(lines)


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if "upstream-sgr" in args.arms and _package_version("sgr-agent-core") is None:
        raise RuntimeError(
            "The upstream arm requires sgr-agent-core. Run with `uv run --extra upstream pydantic-sgr-bench ...`."
        )
    client = AsyncOpenAI(
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.timeout,
        max_retries=0,
    )
    model = OpenAIChatModel(
        args.model,
        provider=OpenAIProvider(openai_client=client),
        settings={
            "temperature": 0,
            "max_tokens": 512,
            "parallel_tool_calls": False,
            "seed": 7,
        },
    )
    chosen_cases = TASKS[: args.cases]
    chosen_arms = tuple(args.arms)
    pydantic_arms = tuple(arm for arm in chosen_arms if arm != "upstream-sgr")
    results: list[dict[str, Any]] = []
    metadata_before = await _model_metadata(args.base_url, args.model)

    async def run_one(arm: str, case: TaskCase) -> None:
        preflight = await _preflight(args.base_url, args.model)
        if not preflight["ok"]:
            results.append(_preflight_failure(arm=arm, case=case, preflight=preflight))
            return
        row = await _run_arm(
            arm=arm,
            case=case,
            model=model,
            base_url=args.base_url,
            api_key=args.api_key,
            model_name=args.model,
            timeout_seconds=args.timeout,
        )
        row["preflight"] = preflight
        results.append(row)

    try:
        for index, case in enumerate(chosen_cases):
            for arm in _balanced_order(index, pydantic_arms):
                await run_one(arm, case)

        # Upstream uses a streaming structured-output path that can expose
        # server-wide compatibility failures. Run it last so a dead server
        # cannot contaminate the PydanticAI arms.
        if "upstream-sgr" in chosen_arms:
            for case in chosen_cases:
                await run_one("upstream-sgr", case)
    finally:
        await client.close()

    metadata_after = await _model_metadata(args.base_url, args.model)

    payload = {
        "metadata": {
            "timestamp": datetime.now(UTC).isoformat(),
            "base_url": args.base_url,
            "model": args.model,
            "model_metadata_before": metadata_before,
            "model_metadata_after": metadata_after,
            "arms": list(chosen_arms),
            "python_version": platform.python_version(),
            "pydantic_ai_version": version("pydantic-ai-slim"),
            "sgr_agent_core_version": _package_version("sgr-agent-core"),
            "fixture_sha256": _fixture_sha256(),
            "source": _source_metadata(),
            "temperature": 0,
            "seed": 7,
            "max_output_tokens": 512,
            "max_action_tool_calls": 3,
            "max_model_requests": 4,
            "output_retries": 0,
            "outer_arm_timeout_seconds": args.timeout,
            "notes": [
                "PydanticAI arm order rotates by case; upstream SGRAgent runs last.",
                "Each arm has a native LM Studio loaded-model preflight.",
                "No transport retry is allowed.",
                "Upstream token usage is null because SGRAgent 0.7.1 discards completion usage.",
                "The upstream adapter suppresses its per-run raw disk log; execution loop and tool selection "
                "are unchanged.",
                "Latency is diagnostic only because upstream runs last and position is confounded.",
                "The local NextStep schema is not an exact mirror of upstream SGRAgent; "
                "no causal framework claim is valid.",
            ],
        },
        "cases": [case.model_dump(mode="json") for case in chosen_cases],
        "summary": _summary(results, chosen_arms),
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    output.with_suffix(".md").write_text(_markdown_report(payload), encoding="utf-8")
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--api-key", default="lm-studio")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", type=int, choices=range(1, len(TASKS) + 1), default=len(TASKS))
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=ARMS,
        default=list(ARMS),
        help="Benchmark arms to execute. Upstream always runs after all selected PydanticAI arms.",
    )
    parser.add_argument(
        "--output",
        default=f"benchmarks/results/{datetime.now(UTC).date().isoformat()}-lmstudio.json",
    )
    return parser


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if "upstream-sgr" in args.arms and _package_version("sgr-agent-core") is None:
        parser.error(
            "upstream-sgr requires the optional dependency; run with `uv run --extra upstream pydantic-sgr-bench ...`"
        )
    payload = asyncio.run(run_benchmark(args))
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
