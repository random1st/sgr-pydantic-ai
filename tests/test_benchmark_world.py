from pydantic_sgr.benchmark import ARMS, _balanced_order, _markdown_report, _summary
from pydantic_sgr.benchmark_world import (
    TASKS,
    BenchmarkWorld,
    CalculateTotalArgs,
    LookupArgs,
    ToolCall,
    score,
)


def test_world_calculates_with_decimal_and_strict_score() -> None:
    case = TASKS[0]
    world = BenchmarkWorld()

    price = world.lookup(LookupArgs(key=case.price_key))
    tax = world.lookup(LookupArgs(key=case.tax_key))
    result = world.calculate_total(
        CalculateTotalArgs(
            quantity=3,
            unit_price="17.40",
            tax_rate="0.23",
        )
    )

    assert price == '{"key":"price:AX-17","value":"17.40"}'
    assert tax == '{"key":"tax:R-PT9","value":"0.23"}'
    assert result == '{"currency":"EUR","total":"64.21"}'
    assert score(case, "FINAL_EUR=64.21", world.calls).passed


def test_score_rejects_right_answer_without_required_tool_evidence() -> None:
    case = TASKS[0]
    assert not score(case, case.expected_answer, []).passed


def test_score_rejects_a_wrong_calculation_disguised_by_the_right_answer() -> None:
    case = TASKS[0]
    calls = [
        ToolCall(name="lookup", arguments={"key": case.price_key}, result="ignored"),
        ToolCall(name="lookup", arguments={"key": case.tax_key}, result="ignored"),
        ToolCall(
            name="calculate_total",
            arguments={"quantity": 99, "unit_price": "0", "tax_rate": "0"},
            result='{"currency":"EUR","total":"64.21"}',
        ),
    ]

    assert not score(case, case.expected_answer, calls).passed


def test_score_requires_lookup_evidence_before_the_calculation() -> None:
    case = TASKS[0]
    guessed_calculation = ToolCall(
        name="calculate_total",
        arguments={
            "quantity": case.quantity,
            "unit_price": "17.40",
            "tax_rate": "0.23",
        },
        result='{"currency":"EUR","total":"64.21"}',
    )
    later_lookups = [
        ToolCall(
            name="lookup",
            arguments={"key": case.price_key},
            result='{"key":"price:AX-17","value":"17.40"}',
        ),
        ToolCall(
            name="lookup",
            arguments={"key": case.tax_key},
            result='{"key":"tax:R-PT9","value":"0.23"}',
        ),
    ]

    assert not score(case, case.expected_answer, [guessed_calculation, *later_lookups]).passed


def test_arm_order_rotates_and_summary_counts_errors() -> None:
    assert _balanced_order(0) == ARMS
    assert _balanced_order(1) == ARMS[1:] + ARMS[:1]
    rows = [
        {
            "arm": arm,
            "status": "finished",
            "score": {"passed": arm == "upstream-sgr"},
            "latency_seconds": 1.0,
            "requests": 2,
            "error": None if arm == "upstream-sgr" else "failed",
        }
        for arm in ARMS
    ]
    summary = _summary(rows)
    assert summary["upstream-sgr"]["passed"] == 1
    assert summary["pydantic-react"]["errors"] == 1
    assert summary["pydantic-react"]["quality_failures"] == 1


def test_summary_excludes_infrastructure_failures_from_quality_denominator() -> None:
    rows = [
        {
            "arm": "pydantic-react",
            "status": "infrastructure_error",
            "score": {"passed": False},
            "latency_seconds": 0,
            "requests": None,
            "error": "server down",
        }
    ]

    summary = _summary(rows, ("pydantic-react",))["pydantic-react"]
    assert summary["total"] == 0
    assert summary["pass_rate"] is None
    assert summary["infrastructure_errors"] == 1


def test_summary_does_not_hide_missing_request_accounting() -> None:
    rows = [
        {
            "arm": "pydantic-react",
            "status": "finished",
            "score": {"passed": True},
            "latency_seconds": 1,
            "requests": 2,
            "error": None,
        },
        {
            "arm": "pydantic-react",
            "status": "error",
            "score": {"passed": False},
            "latency_seconds": 2,
            "requests": None,
            "error": "timeout",
        },
    ]

    summary = _summary(rows, ("pydantic-react",))["pydantic-react"]
    assert summary["mean_requests"] is None
    assert summary["request_samples"] == 1
    assert summary["terminal_failures"] == 1


def test_markdown_report_includes_interpretation_limits_from_metadata() -> None:
    latency_caveat = "Latency is diagnostic only because upstream runs last and position is confounded."
    schema_caveat = (
        "The local NextStep schema is not an exact mirror of upstream SGRAgent; no causal framework claim is valid."
    )
    payload = {
        "metadata": {
            "timestamp": "2026-07-16T00:00:00+00:00",
            "model": "fixture-model",
            "pydantic_ai_version": "test",
            "sgr_agent_core_version": "test",
            "arms": ["pydantic-react"],
            "notes": ["Operational note.", latency_caveat, schema_caveat],
        },
        "cases": [{}],
        "summary": {
            "pydantic-react": {
                "passed": 1,
                "total": 1,
                "mean_requests": 2.0,
                "mean_latency_seconds": 1.0,
                "quality_failures": 0,
                "errors": 0,
                "infrastructure_errors": 0,
            }
        },
    }

    report = _markdown_report(payload)

    assert f"- {latency_caveat}" in report
    assert f"- {schema_caveat}" in report
