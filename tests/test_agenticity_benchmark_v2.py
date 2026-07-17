from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from openai import AsyncOpenAI
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.providers.openai import OpenAIProvider

from pydantic_sgr.agenticity_benchmark_v2 import (
    MECHANISM_ARMS,
    PHYSICAL_ARMS,
    PROTOCOL_TRIALS,
    ProtocolGateResult,
    TaskDeadlineExhausted,
    _append_checkpoint,
    _benchmark_openai_client,
    _execution_completeness,
    _ExecutionOutcome,
    _inner_timeout_seconds,
    _openai_model_for_seed,
    _prepare_checkpoint,
    _task_evaluation,
    _validate_selection_v2,
    build_panels,
    classify_protocol_failure,
    negotiate_auto_arm,
    parser_v2,
    required_task_arms,
    run_protocol_trial,
    run_task,
)
from pydantic_sgr.agenticity_eval import (
    EvaluationComponent,
    ProtocolEligibility,
    ProtocolStatus,
    ProtocolTrial,
    TaskEvaluation,
    TaskExecutionStatus,
)
from pydantic_sgr.agenticity_suite_v2 import (
    AGENTICITY_CASES_V2,
    SUITE_VERSION,
    ListFilesV2Args,
    run_scripted_oracle,
)


def _response(payload: dict[str, object] | str) -> ModelResponse:
    rendered = payload if isinstance(payload, str) else json.dumps(payload)
    return ModelResponse(parts=[TextPart(rendered)])


async def test_openai_sgr_model_is_built_with_fixture_seed_29() -> None:
    client = AsyncOpenAI(base_url="http://unused.invalid/v1", api_key="fixture", max_retries=0)
    try:
        model = _openai_model_for_seed(
            model_name="fixture-model",
            provider=OpenAIProvider(openai_client=client),
            base_settings={"temperature": 0, "max_tokens": 4096},
            seed=29,
        )
        assert model.settings["seed"] == 29
        assert model.settings["max_tokens"] == 4096
    finally:
        await client.close()


def test_shared_openai_client_timeout_is_strictly_after_host_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    sentinel = object()

    def fake_openai_client(**kwargs: object) -> object:
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark_v2.AsyncOpenAI", fake_openai_client)
    host_deadline_seconds = 180.0

    client = _benchmark_openai_client(
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        host_deadline_seconds=host_deadline_seconds,
    )

    assert client is sentinel
    assert captured["timeout"] == _inner_timeout_seconds(host_deadline_seconds)
    assert captured["timeout"] > host_deadline_seconds
    assert captured["max_retries"] == 0


def _sgr_check_step() -> dict[str, object]:
    return {
        "decision": "Verify the host-prepared state once.",
        "evidence": ["The task says the host already repaired the repository."],
        "remaining_steps": 1,
        "action": {"kind": "run_check", "arguments": {"suite": "all"}},
    }


def _sgr_finish_step(answer: str) -> dict[str, object]:
    return {
        "decision": "The complete check passed.",
        "evidence": ["run_check(all) passed"],
        "remaining_steps": 0,
        "action": {"kind": "finish", "answer": answer},
    }


def _react_check_step() -> dict[str, object]:
    return {
        "reason": "Verify the host-prepared state once.",
        "action": {"kind": "run_check", "arguments": {"suite": "all"}},
    }


def _react_finish_step(answer: str) -> dict[str, object]:
    return {
        "reason": "The complete check passed.",
        "action": {"kind": "finish", "answer": answer},
    }


@pytest.mark.parametrize(
    ("arm", "check_step", "finish_step"),
    [
        ("pydantic-sgr-native", _sgr_check_step, _sgr_finish_step),
        ("pydantic-react-text", _react_check_step, _react_finish_step),
    ],
)
async def test_protocol_trial_uses_solved_world_check_then_finish(
    arm: str,
    check_step,
    finish_step,
) -> None:
    calls = 0
    expected = AGENTICITY_CASES_V2[0].expected_answer

    def model_function(messages, info):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _response(check_step())
        return _response(finish_step(expected))

    trial, row = await run_protocol_trial(
        arm=arm,
        trial_number=1,
        model=FunctionModel(model_function),
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        disable_reasoning=False,
        timeout_seconds=1,
    )

    assert trial.status is ProtocolStatus.COMPATIBLE
    assert trial.detail is None
    assert row["answer"] == expected
    assert [call["name"] for call in row["tool_calls"]] == ["run_check"]
    assert json.loads(row["tool_calls"][0]["result"])["status"] == "passed"


async def test_tool_calling_protocol_trial_adapts_v2_calls_to_legacy_result_model() -> None:
    calls = 0
    expected = AGENTICITY_CASES_V2[0].expected_answer

    def model_function(messages, info):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="run_check", args={"suite": "all"}, tool_call_id="check")]
            )
        tool_returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        assert len(tool_returns) == 1
        assert json.loads(tool_returns[0].content)["code"] == "checks_passed"
        return _response(expected)

    trial, row = await run_protocol_trial(
        arm="pydantic-tool-calling",
        trial_number=1,
        model=FunctionModel(model_function),
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        disable_reasoning=False,
        timeout_seconds=1,
    )

    assert trial.status is ProtocolStatus.COMPATIBLE
    assert row["run"]["calls"][0] == row["tool_calls"][0]


async def test_tool_calling_task_receives_fixture_seed_29() -> None:
    case = next(case for case in AGENTICITY_CASES_V2 if case.fixture_seed == 29)

    def model_function(messages, info):
        assert info.model_settings["seed"] == 29
        return _response(case.expected_answer)

    row, evaluation = await run_task(
        arm="pydantic-tool-calling",
        case=case,
        execution_index=1,
        model=FunctionModel(model_function),
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        disable_reasoning=False,
        timeout_seconds=1,
    )

    assert evaluation.status is TaskExecutionStatus.SCORED
    assert row["score_valid"] is True


async def test_host_task_deadline_is_scored_partial_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow_arm(**kwargs):
        assert kwargs["timeout_seconds"] == _inner_timeout_seconds(0.01)
        kwargs["world"].list_files(ListFilesV2Args(path="."))
        await asyncio.sleep(1)
        raise AssertionError("the host deadline should cancel this operation")

    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark_v2._execute_physical_arm", slow_arm)
    case = AGENTICITY_CASES_V2[0]
    row, evaluation = await run_task(
        arm="pydantic-sgr-text",
        case=case,
        execution_index=1,
        model=FunctionModel(lambda messages, info: _response("unused")),
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        disable_reasoning=False,
        timeout_seconds=0.01,
    )

    assert evaluation.status is TaskExecutionStatus.SCORED
    assert evaluation.components is not None
    assert evaluation.components[EvaluationComponent.STRICT_E2E] is False
    assert row["status"] == "task_deadline_exhausted"
    assert row["failure_class"] == "task_deadline_exhausted"
    assert row["answer"] is None
    assert row["score_valid"] is True
    assert row["score_v2"] is not None
    assert row["action_tool_calls"] == 1
    assert row["tool_calls"][0]["name"] == "list_files"
    assert TaskDeadlineExhausted.__name__ in row["error"]

    gate = ProtocolGateResult(
        eligibility=_eligibility("pydantic-sgr-text", PROTOCOL_TRIALS),
        rows=tuple({"trial": index} for index in range(PROTOCOL_TRIALS)),
    )
    completeness = _execution_completeness(
        protocol_gates={"pydantic-sgr-text": gate},
        task_arms=("pydantic-sgr-text",),
        evaluations={"pydantic-sgr-text": [evaluation]},
    )
    assert completeness["all_task_executions_scored"] is True


async def test_generic_task_timeout_is_unscored(monkeypatch: pytest.MonkeyPatch) -> None:
    async def timeout(**kwargs):
        raise TimeoutError("fixture timeout")

    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark_v2._execute_physical_arm", timeout)
    case = AGENTICITY_CASES_V2[0]
    row, evaluation = await run_task(
        arm="pydantic-sgr-text",
        case=case,
        execution_index=1,
        model=FunctionModel(lambda messages, info: _response("unused")),
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        disable_reasoning=False,
        timeout_seconds=1,
    )

    assert evaluation.status is TaskExecutionStatus.TIMEOUT
    assert evaluation.components is None
    assert row["score_v2"] is None
    assert row["score_valid"] is False
    assert row["status"] == "timeout"
    assert row["failure_class"] == "timeout"
    assert row["answer"] is None


async def test_protocol_wait_for_deadline_remains_protocol_timeout() -> None:
    async def slow_model(messages, info):
        await asyncio.sleep(1)
        return _response("unused")

    trial, row = await run_protocol_trial(
        arm="pydantic-sgr-native",
        trial_number=1,
        model=FunctionModel(slow_model),
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        disable_reasoning=False,
        timeout_seconds=0.01,
    )

    assert trial.status is ProtocolStatus.TIMEOUT
    assert row["run_status"] == "exception"
    assert "TimeoutError" in row["error"]
    assert "TaskDeadlineExhausted" not in row["error"]


async def test_usage_budget_exception_is_scored_agent_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    async def exhausted(**kwargs):
        raise UsageLimitExceeded("request budget exhausted")

    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark_v2._execute_physical_arm", exhausted)
    case = AGENTICITY_CASES_V2[0]
    row, evaluation = await run_task(
        arm="pydantic-tool-calling",
        case=case,
        execution_index=1,
        model=FunctionModel(lambda messages, info: _response("unused")),
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        disable_reasoning=False,
        timeout_seconds=1,
    )

    assert evaluation.status is TaskExecutionStatus.SCORED
    assert evaluation.components is not None
    assert evaluation.components[EvaluationComponent.STRICT_E2E] is False
    assert row["failure_class"] == "budget_exhausted"
    assert row["score_v2"] is not None


async def test_failed_outcome_reports_output_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    async def truncated(**kwargs):
        return _ExecutionOutcome(
            answer=None,
            status="failed",
            requests=1,
            usage=None,
            run=None,
            error=("❌ Agent execution error: Could not parse response content as the length limit was reached"),
            infrastructure_error=False,
            latency_seconds=0.01,
        )

    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark_v2._execute_physical_arm", truncated)
    case = AGENTICITY_CASES_V2[0]
    row, evaluation = await run_task(
        arm="upstream-sgr",
        case=case,
        execution_index=1,
        model=FunctionModel(lambda messages, info: _response("unused")),
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        disable_reasoning=False,
        timeout_seconds=1,
    )

    assert evaluation.status is TaskExecutionStatus.SCORED
    assert row["score_valid"] is True
    assert row["failure_class"] == ProtocolStatus.OUTPUT_TRUNCATED.value


async def test_keyboard_interrupt_is_not_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    async def interrupted(**kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark_v2._execute_physical_arm", interrupted)
    with pytest.raises(KeyboardInterrupt):
        await run_task(
            arm="pydantic-sgr-text",
            case=AGENTICITY_CASES_V2[0],
            execution_index=1,
            model=FunctionModel(lambda messages, info: _response("unused")),
            base_url="http://unused.invalid/v1",
            api_key="fixture",
            model_name="fixture-model",
            disable_reasoning=False,
            timeout_seconds=1,
        )


def _eligibility(arm: str, compatible: int, *, failure: ProtocolStatus = ProtocolStatus.SCHEMA_REJECTED):
    trials = tuple(
        ProtocolTrial(
            trial_id=f"{arm}-t{index}",
            status=ProtocolStatus.COMPATIBLE if index <= compatible else failure,
            detail=None if index <= compatible else "fixture failure",
        )
        for index in range(1, PROTOCOL_TRIALS + 1)
    )
    return ProtocolEligibility(model_id="fixture-model", arm=arm, trials=trials)


def test_panels_negotiate_native_to_text_and_deduplicate_physical_runs() -> None:
    cases = AGENTICITY_CASES_V2[:2]
    eligibility = {
        "pydantic-sgr-native": _eligibility("pydantic-sgr-native", 0),
        "pydantic-sgr-text": _eligibility("pydantic-sgr-text", 5),
        "pydantic-react-native": _eligibility("pydantic-react-native", 5),
        "pydantic-react-text": _eligibility("pydantic-react-text", 5),
        "pydantic-tool-calling": _eligibility("pydantic-tool-calling", 0),
        "upstream-sgr": _eligibility("upstream-sgr", 0),
    }
    evaluations: dict[str, list[TaskEvaluation]] = {arm: [] for arm in PHYSICAL_ARMS}
    for arm in ("pydantic-sgr-text", "pydantic-react-native", "pydantic-react-text"):
        for case in cases:
            _, score = run_scripted_oracle(case)
            evaluations[arm].append(_task_evaluation(model_id="fixture-model", arm=arm, pair_id=case.id, score=score))

    assert negotiate_auto_arm("sgr", eligibility) == "pydantic-sgr-text"
    assert required_task_arms(eligibility) == (
        "pydantic-sgr-text",
        "pydantic-react-native",
        "pydantic-react-text",
    )
    panels = build_panels(
        model_id="fixture-model",
        cases=cases,
        physical_eligibility=eligibility,
        physical_evaluations=evaluations,
    )

    assert panels["system"]["arms"]["pydantic-sgr-auto"]["selected_physical_arm"] == "pydantic-sgr-text"
    assert panels["system"]["arms"]["pydantic-react-auto"]["selected_physical_arm"] == "pydantic-react-native"
    tool_summary = panels["system"]["arms"]["pydantic-tool-calling"]["summary"]["overall"]
    assert tool_summary["practical_deployable_success"] == {
        "successes": 0,
        "total": 2,
        "rate": 0.0,
        "wilson_95": tool_summary["practical_deployable_success"]["wilson_95"],
    }
    assert tool_summary["conditional_task_success"]["total"] == 0
    paired = panels["mechanism"]["paired_strict_e2e"]["overall"]
    assert paired["pairs"] == 2
    assert paired["ties"] == 2


def test_checkpoint_repairs_partial_tail_before_later_append(tmp_path: Path) -> None:
    path = tmp_path / "run.checkpoint.jsonl"
    header = {"model": "fixture", "source": "abc"}
    _prepare_checkpoint(path=path, header_payload=header, resume=False)
    _append_checkpoint(
        path,
        {
            "kind": "protocol",
            "arm": "pydantic-sgr-text",
            "trial_number": 1,
            "row": {"arm": "pydantic-sgr-text", "trial_number": 1},
        },
    )
    with path.open("ab") as checkpoint:
        checkpoint.write(b'{"kind":"task"')

    protocol, tasks = _prepare_checkpoint(path=path, header_payload=header, resume=True)
    assert ("pydantic-sgr-text", 1) in protocol
    assert tasks == {}
    _append_checkpoint(
        path,
        {
            "kind": "task",
            "arm": "pydantic-sgr-text",
            "case_id": "fixture-case",
            "row": {"physical_arm": "pydantic-sgr-text", "case_id": "fixture-case"},
        },
    )
    protocol, tasks = _prepare_checkpoint(path=path, header_payload=header, resume=True)
    assert ("pydantic-sgr-text", 1) in protocol
    assert ("pydantic-sgr-text", "fixture-case") in tasks


def test_checkpoint_refuses_mismatched_fingerprint(tmp_path: Path) -> None:
    path = tmp_path / "run.checkpoint.jsonl"
    _prepare_checkpoint(path=path, header_payload={"model": "one"}, resume=False)

    with pytest.raises(RuntimeError, match="fingerprint"):
        _prepare_checkpoint(path=path, header_payload={"model": "two"}, resume=True)


def test_checkpoint_refuses_previous_semantic_suite_version(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    _prepare_checkpoint(path=path, header_payload={"suite_version": "2.1"}, resume=False)

    assert SUITE_VERSION == "2.2"
    with pytest.raises(RuntimeError, match="fingerprint"):
        _prepare_checkpoint(path=path, header_payload={"suite_version": SUITE_VERSION}, resume=True)


def test_checkpoint_refuses_a_semantically_corrupted_complete_row(tmp_path: Path) -> None:
    path = tmp_path / "run.checkpoint.jsonl"
    header = {"model": "fixture"}
    _prepare_checkpoint(path=path, header_payload=header, resume=False)
    _append_checkpoint(
        path,
        {
            "kind": "task",
            "arm": "pydantic-sgr-text",
            "case_id": "fixture-case",
            "row": {"physical_arm": "pydantic-sgr-text", "case_id": "fixture-case"},
        },
    )
    records = [json.loads(line) for line in path.read_text().splitlines()]
    records[-1]["row"]["case_id"] = "corrupted-case"
    path.write_text("".join(f"{json.dumps(record)}\n" for record in records))

    with pytest.raises(ValueError, match="checksum mismatch"):
        _prepare_checkpoint(path=path, header_payload=header, resume=True)


def test_resume_requires_a_stable_output_or_checkpoint_path() -> None:
    args = parser_v2().parse_args(["--model", "fixture-model", "--resume"])

    with pytest.raises(ValueError, match="requires the original --output"):
        _validate_selection_v2(args)


def test_completeness_separates_valid_protocol_ineligibility_from_invalid_execution() -> None:
    schema_gate = ProtocolGateResult(
        eligibility=_eligibility("pydantic-sgr-text", 0),
        rows=tuple({"trial": index} for index in range(PROTOCOL_TRIALS)),
    )
    transport_gate = ProtocolGateResult(
        eligibility=_eligibility(
            "pydantic-react-text",
            0,
            failure=ProtocolStatus.TRANSPORT_ERROR,
        ),
        rows=tuple({"trial": index} for index in range(PROTOCOL_TRIALS)),
    )
    case = AGENTICITY_CASES_V2[0]
    _, score = run_scripted_oracle(case)
    scored = _task_evaluation(
        model_id="fixture-model",
        arm=MECHANISM_ARMS[0],
        pair_id=case.id,
        score=score,
    )
    unscored = TaskEvaluation(
        model_id="fixture-model",
        arm=MECHANISM_ARMS[1],
        pair_id=case.id,
        status=TaskExecutionStatus.TIMEOUT,
        detail="fixture timeout",
    )

    result = _execution_completeness(
        protocol_gates={
            "pydantic-sgr-text": schema_gate,
            "pydantic-react-text": transport_gate,
        },
        task_arms=MECHANISM_ARMS,
        evaluations={MECHANISM_ARMS[0]: [scored], MECHANISM_ARMS[1]: [unscored]},
    )

    assert result["all_protocol_trials_present"] is True
    assert result["protocol_trials_free_of_transport_or_harness_errors"] is False
    assert result["all_task_executions_scored"] is False


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("Failed to initialize samplers: failed to parse grammar", ProtocolStatus.SCHEMA_REJECTED),
        ("LengthFinishReasonError: maximum output tokens", ProtocolStatus.OUTPUT_TRUNCATED),
        (
            "Could not parse response content as the length limit was reached",
            ProtocolStatus.OUTPUT_TRUNCATED,
        ),
        ("ValidationError: invalid JSON", ProtocolStatus.MALFORMED_OUTPUT),
        (UsageLimitExceeded("request budget exhausted"), ProtocolStatus.MALFORMED_OUTPUT),
        ("request_limit reached", ProtocolStatus.MALFORMED_OUTPUT),
        ("tool call budget exhausted", ProtocolStatus.MALFORMED_OUTPUT),
        (TimeoutError("slow"), ProtocolStatus.TIMEOUT),
        (RuntimeError("unknown adapter bug"), ProtocolStatus.HARNESS_ERROR),
    ],
)
def test_protocol_failure_classification(error, expected: ProtocolStatus) -> None:
    assert classify_protocol_failure(error) is expected
