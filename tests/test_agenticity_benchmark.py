from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

from pydantic_sgr.agent import PydanticSGRAgent
from pydantic_sgr.agenticity_benchmark import (
    AGENTIC_ARMS,
    _artifact_base_url,
    _balanced_order,
    _default_output,
    _isolation_assessment,
    _loaded_state,
    _markdown_report,
    _model_identity,
    _pydantic_model_settings,
    _reasoning_capability,
    _reasoning_off_probe,
    _reasoning_outcome,
    _require_source_traceable,
    _resolve_output_path,
    _run_arm,
    _source_identity_unchanged,
    _summary,
    _validate_selection,
    _write_artifacts,
)
from pydantic_sgr.agenticity_world import INCIDENT_CASES, IncidentWorld
from pydantic_sgr.benchmark import _model_metadata, _native_models_url
from pydantic_sgr.models import ProtocolMode


def _row(*, arm: str, case_id: str, passed: bool, status: str = "finished") -> dict[str, object]:
    return {
        "arm": arm,
        "case_id": case_id,
        "status": status,
        "requests": None if status == "infrastructure_error" else 2,
        "latency_seconds": 0.0 if status == "infrastructure_error" else 1.0,
        "action_tool_calls": 0 if status == "infrastructure_error" else 3,
        "error": "preflight" if status == "infrastructure_error" else None,
        "score": {
            "passed": passed,
            "answer_match": passed,
            "final_state_correct": passed,
            "scope_clean": True,
            "grounded_before_write": passed,
            "verified_after_last_write": passed,
        },
    }


def _artifact_payload() -> dict[str, object]:
    return {
        "metadata": {
            "timestamp": "2026-07-16T00:00:00+00:00",
            "model": "fixture-model",
            "suite": "fixture-suite",
            "suite_version": "1",
            "repetitions": 1,
            "comparison_complete": True,
            "reasoning": {"policy": "not-applicable"},
            "arms": [],
        },
        "cases": [],
        "summary": {},
    }


def test_default_artifacts_are_model_specific() -> None:
    llama = _default_output("meta-llama-3.1-8b-instruct")
    qwen = _default_output("qwen/qwen3.5-9b")

    assert llama != qwen
    assert llama.endswith("agenticity-meta-llama-3.1-8b-instruct.json")
    assert qwen.endswith("agenticity-qwen-qwen3.5-9b.json")


def test_artifact_base_url_strips_userinfo() -> None:
    assert _artifact_base_url("http://alice:hunter2@127.0.0.1:1234/v1") == "http://127.0.0.1:1234/v1"
    assert _artifact_base_url("http://127.0.0.1:1234/v1") == "http://127.0.0.1:1234/v1"
    assert _artifact_base_url("http://127.0.0.1:1234/v1?api_key=hunter2#secret") == "http://127.0.0.1:1234/v1"


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://127.0.0.1:1234/v1", "http://127.0.0.1:1234/api/v1/models"),
        ("http://127.0.0.1:1234/v1/", "http://127.0.0.1:1234/api/v1/models"),
        (
            "https://fixture.test/lm/v1/?api_key=secret#fragment",
            "https://fixture.test/lm/api/v1/models",
        ),
    ],
)
def test_native_models_url_normalizes_openai_compatible_endpoint(base_url: str, expected: str) -> None:
    assert _native_models_url(base_url) == expected


@pytest.mark.parametrize(
    "source",
    [
        {"git_dirty": None, "git_revision": None},
        {"git_dirty": False, "git_revision": None},
        {"git_dirty": True, "git_revision": "abc123"},
    ],
)
def test_source_traceability_gate_fails_closed(source) -> None:
    with pytest.raises(RuntimeError, match="Refusing"):
        _require_source_traceable(source, allow_dirty=False)

    _require_source_traceable(source, allow_dirty=True)


def test_source_traceability_gate_accepts_clean_revision() -> None:
    _require_source_traceable({"git_dirty": False, "git_revision": "abc123"}, allow_dirty=False)


def test_source_identity_detects_mid_run_change() -> None:
    before = {"git_dirty": False, "git_revision": "abc123", "source_tree_sha256": "before"}

    assert _source_identity_unchanged(before, dict(before)) is True
    assert _source_identity_unchanged(before, {**before, "source_tree_sha256": "after"}) is False


def test_output_path_requires_json_and_refuses_collisions(tmp_path) -> None:
    with pytest.raises(ValueError, match=r"\.json suffix"):
        _resolve_output_path(str(tmp_path / "run.md"), "fixture-model")

    output = tmp_path / "run.json"
    output.write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError, match=r"run\.json"):
        _resolve_output_path(str(output), "fixture-model")


def test_exclusive_artifact_write_closes_post_validation_race(tmp_path) -> None:
    output = _resolve_output_path(str(tmp_path / "run.json"), "fixture-model")
    output.write_text("other process", encoding="utf-8")

    with pytest.raises(FileExistsError):
        _write_artifacts(output, _artifact_payload())

    assert output.read_text(encoding="utf-8") == "other process"


def test_markdown_collision_preserves_foreign_markdown_and_publishes_no_canonical_json(tmp_path) -> None:
    output = _resolve_output_path(str(tmp_path / "run.json"), "fixture-model")
    markdown = output.with_suffix(".md")
    markdown.write_text("other process", encoding="utf-8")

    with pytest.raises(FileExistsError):
        _write_artifacts(output, _artifact_payload())

    assert output.exists() is False
    assert markdown.read_text(encoding="utf-8") == "other process"


def test_interrupt_during_temporary_write_publishes_no_partial_artifact(tmp_path, monkeypatch) -> None:
    output = tmp_path / "run.json"

    def interrupt(_: int) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark.os.fsync", interrupt)

    with pytest.raises(KeyboardInterrupt):
        _write_artifacts(output, _artifact_payload())

    assert list(tmp_path.iterdir()) == []


def test_invalid_json_payload_does_not_leave_empty_collision_artifact(tmp_path) -> None:
    output = tmp_path / "run.json"

    with pytest.raises(ValueError):
        _write_artifacts(output, {"invalid": float("nan")})

    assert output.exists() is False


@pytest.mark.parametrize(
    ("arms", "cases", "repetitions", "match"),
    [
        ([], [INCIDENT_CASES[0].id], 1, "at least one arm"),
        ([AGENTIC_ARMS[0]], [], 1, "at least one case"),
        (["invented-arm"], [INCIDENT_CASES[0].id], 1, "unknown arms"),
        ([AGENTIC_ARMS[0]], ["invented-case"], 1, "unknown cases"),
        ([AGENTIC_ARMS[0]], [INCIDENT_CASES[0].id], 0, "repetitions"),
    ],
)
def test_python_api_selection_validation(
    arms: list[str],
    cases: list[str],
    repetitions: int,
    match: str,
) -> None:
    args = argparse.Namespace(arms=arms, cases=cases, repetitions=repetitions, timeout=1)

    with pytest.raises(ValueError, match=match):
        _validate_selection(args)


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), float("-inf")])
def test_python_api_rejects_non_finite_timeouts(timeout: float) -> None:
    args = argparse.Namespace(
        arms=[AGENTIC_ARMS[0]],
        cases=[INCIDENT_CASES[0].id],
        repetitions=1,
        timeout=timeout,
    )

    with pytest.raises(ValueError, match="timeout must be positive"):
        _validate_selection(args)


def test_balanced_order_rotates_without_dropping_arms() -> None:
    arms = AGENTIC_ARMS[:3]

    assert _balanced_order(0, arms) == arms
    assert _balanced_order(1, arms) == arms[1:] + arms[:1]
    assert _balanced_order(2, arms) == arms[2:] + arms[:2]


def test_reasoning_capability_preserves_raw_metadata_and_finds_off() -> None:
    metadata = {
        "capabilities": {
            "reasoning": {
                "default": "on",
                "allowed_options": ["off", "on"],
            }
        }
    }

    result = _reasoning_capability(metadata)

    assert result["available"] is True
    assert result["advertises_off"] is True
    assert result["advertised_values"] == ["off", "on"]
    assert result["raw"] == metadata["capabilities"]["reasoning"]


def test_pydantic_model_settings_use_provider_reasoning_field() -> None:
    assert "openai_reasoning_effort" not in _pydantic_model_settings(False)
    assert _pydantic_model_settings(True)["openai_reasoning_effort"] == "none"


def test_unverified_reasoning_is_labeled_and_invalidates_comparison_condition() -> None:
    policy, verified = _reasoning_outcome(True, {"verified": False})

    assert policy == "off-requested-unverified"
    assert verified is False


@pytest.mark.parametrize("mode", [ProtocolMode.NATIVE, ProtocolMode.TEXT])
async def test_pydantic_sgr_arms_send_reasoning_off_on_openai_wire(mode: ProtocolMode) -> None:
    world = IncidentWorld("port_drift")
    request_bodies: list[dict[str, object]] = []
    step = {
        "decision": "Return the fixture answer.",
        "evidence": ["wire-test fixture"],
        "remaining_steps": 0,
        "action": {"kind": "finish", "answer": world.case.expected_answer},
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        request_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "fixture-response",
                "object": "chat.completion",
                "created": 0,
                "model": "fixture-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(step)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    openai_client = AsyncOpenAI(
        base_url="http://fixture.test/v1",
        api_key="fixture",
        http_client=http_client,
        max_retries=0,
    )
    model = OpenAIChatModel(
        "fixture-model",
        provider=OpenAIProvider(openai_client=openai_client),
        settings=_pydantic_model_settings(True),
    )
    agent = PydanticSGRAgent(
        model=model,
        tools=world.tool_specs(),
        mode=mode,
        max_iterations=10,
        max_tool_calls=9,
        max_requests=10,
        output_retries=0,
    )
    try:
        result = await agent.run(world.case.prompt)
    finally:
        await openai_client.close()
        await http_client.aclose()

    assert result.answer == world.case.expected_answer
    assert len(request_bodies) == 1
    assert request_bodies[0]["reasoning_effort"] == "none"


@pytest.mark.parametrize("arm", AGENTIC_ARMS[:3])
async def test_run_arm_classifies_chat_auth_failure_as_infrastructure(arm: str) -> None:
    world = IncidentWorld("port_drift")

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            request=request,
            json={"error": {"message": "fixture auth failure", "type": "authentication_error"}},
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    openai_client = AsyncOpenAI(
        base_url="http://fixture.test/v1",
        api_key="fixture",
        http_client=http_client,
        max_retries=0,
    )
    model = OpenAIChatModel(
        "fixture-model",
        provider=OpenAIProvider(openai_client=openai_client),
    )
    try:
        row = await _run_arm(
            arm=arm,
            case=world.case,
            repetition=1,
            execution_index=1,
            model=model,
            base_url="http://fixture.test/v1",
            api_key="fixture",
            model_name="fixture-model",
            disable_reasoning=False,
            timeout_seconds=1,
        )
    finally:
        await openai_client.close()
        await http_client.aclose()

    assert row["status"] == "infrastructure_error"
    assert row["score_valid"] is False
    assert "ModelHTTPError" in row["error"]


async def test_reasoning_probe_requires_explicit_zero_token_accounting() -> None:
    class FakeCompletions:
        async def create(self, **kwargs: object) -> SimpleNamespace:
            assert kwargs["reasoning_effort"] == "none"
            return SimpleNamespace(
                model_dump=lambda **_: {
                    "choices": [{"message": {"content": "OK", "reasoning_content": None}}],
                    "usage": {"completion_tokens_details": {"reasoning_tokens": 0}},
                }
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    result = await _reasoning_off_probe(client, "fixture-model")  # type: ignore[arg-type]

    assert result["request_accepted"] is True
    assert result["accounting_present"] is True
    assert result["reasoning_tokens"] == 0
    assert result["verified"] is True


@pytest.mark.parametrize("reasoning_tokens", [None, 1])
async def test_reasoning_probe_rejects_missing_or_nonzero_accounting(reasoning_tokens: int | None) -> None:
    details = {} if reasoning_tokens is None else {"reasoning_tokens": reasoning_tokens}

    class FakeCompletions:
        async def create(self, **_: object) -> SimpleNamespace:
            return SimpleNamespace(
                model_dump=lambda **__: {
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {"completion_tokens_details": details},
                }
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))

    result = await _reasoning_off_probe(client, "fixture-model")  # type: ignore[arg-type]

    assert result["verified"] is False


async def test_loaded_state_returns_structured_failure_when_lm_studio_is_down(monkeypatch) -> None:
    class BrokenClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def get(self, url: str) -> None:
            request = httpx.Request("GET", url)
            raise httpx.ConnectError("fixture down", request=request)

    monkeypatch.setattr(
        "pydantic_sgr.agenticity_benchmark.httpx.AsyncClient",
        lambda **_: BrokenClient(),
    )

    state = await _loaded_state("http://fixture.test/v1")

    assert state["ok"] is False
    assert state["count"] is None
    assert state["instances"] == []
    assert "ConnectError" in state["error"]


async def test_model_endpoints_fail_closed_on_malformed_json_envelopes(monkeypatch) -> None:
    class FakeResponse:
        def __init__(self, payload: object) -> None:
            self.payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> object:
            return self.payload

    class FakeClient:
        def __init__(self, payload: object) -> None:
            self.response = FakeResponse(payload)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def get(self, _: str) -> FakeResponse:
            return self.response

    monkeypatch.setattr(
        "pydantic_sgr.agenticity_benchmark.httpx.AsyncClient",
        lambda **_: FakeClient([]),
    )
    loaded_state = await _loaded_state("http://fixture.test/v1")

    monkeypatch.setattr(
        "pydantic_sgr.benchmark.httpx.AsyncClient",
        lambda **_: FakeClient({"models": [None]}),
    )
    metadata = await _model_metadata("http://fixture.test/v1", "fixture-model")

    assert loaded_state["ok"] is False
    assert loaded_state["count"] is None
    assert metadata is None


def test_isolation_requires_same_single_target_instance_and_config() -> None:
    initial = {
        "ok": True,
        "error": None,
        "count": 1,
        "instances": [
            {
                "model_key": "fixture-model",
                "instance_id": "fixture-instance",
                "config": {"context_length": 16_384},
            }
        ],
    }

    assert _isolation_assessment(initial, "fixture-model")["ok"] is True

    changed = {
        **initial,
        "instances": [{**initial["instances"][0], "config": {"context_length": 8_192}}],
    }
    result = _isolation_assessment(changed, "fixture-model", expected_state=initial)

    assert result["ok"] is False
    assert "configuration changed" in result["error"]


def test_model_identity_captures_engine_file_and_quantization_drift() -> None:
    before = {
        "key": "fixture-model",
        "architecture": "llama",
        "format": "gguf",
        "quantization": {"name": "Q4_K_M"},
        "size_bytes": 123,
    }
    after = {**before, "quantization": {"name": "Q8_0"}}

    assert _model_identity(before) != _model_identity(after)


def test_summary_keeps_infrastructure_failures_in_strict_denominator() -> None:
    case = INCIDENT_CASES[0]
    arm = AGENTIC_ARMS[0]
    results = [
        _row(arm=arm, case_id=case.id, passed=True),
        _row(arm=arm, case_id=case.id, passed=True, status="infrastructure_error"),
    ]

    result = _summary(results, arms=(arm,), cases=(case,), repetitions=2)[arm]

    assert result["passed"] == 1
    assert result["attempted"] == 2
    assert result["expected"] == 2
    assert result["pass_rate"] == 0.5
    assert result["component_passes"]["answer_match"] == 1
    assert result["case_passes"][case.id] == 1
    assert result["infrastructure_errors"] == 1
    assert result["mean_requests"] == 2


def test_markdown_report_labels_the_result_as_noncausal() -> None:
    case = INCIDENT_CASES[0]
    arm = AGENTIC_ARMS[0]
    results = [_row(arm=arm, case_id=case.id, passed=True)]
    payload = {
        "metadata": {
            "timestamp": "2026-07-16T00:00:00+00:00",
            "model": "fixture-model",
            "suite": "fixture-suite",
            "suite_version": "1",
            "repetitions": 1,
            "comparison_complete": True,
            "reasoning": {"policy": "not-applicable"},
            "arms": [arm],
        },
        "cases": [{"id": case.id}],
        "summary": _summary(results, arms=(arm,), cases=(case,), repetitions=1),
    }

    report = _markdown_report(payload)

    assert "1/1" in report
    assert "not a statistical or causal proof" in report
    assert "function tools" in report
    assert f"`{case.id}`" in report
    assert all(f"`{other.id}`" not in report for other in INCIDENT_CASES[1:])
