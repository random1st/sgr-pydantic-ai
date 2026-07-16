from __future__ import annotations

import json

import pytest

from pydantic_sgr.agenticity_world import (
    INCIDENT_CASES,
    MAX_TOOL_OUTPUT_CHARS,
    IncidentWorld,
    ListFilesArgs,
    ReadFileArgs,
    ReplaceTextArgs,
    RunCheckArgs,
    SearchFilesArgs,
    score,
)

CASES = {case.id: case for case in INCIDENT_CASES}


def _payload(result: str) -> dict[str, object]:
    value = json.loads(result)
    assert isinstance(value, dict)
    return value


def _repair_port(world: IncidentWorld) -> None:
    world.replace_text(
        ReplaceTextArgs(
            path="config/app.toml",
            expected="port = 8081",
            replacement="port = 8080",
        )
    )


def _repair_retry(world: IncidentWorld) -> None:
    world.replace_text(
        ReplaceTextArgs(
            path="config/delivery.toml",
            expected='idempotency_header = "X-Request-ID"\nidempotency_source = "attempt_id"',
            replacement='idempotency_header = "Idempotency-Key"\nidempotency_source = "job_id"',
        )
    )


def _repair_routes(world: IncidentWorld) -> None:
    world.replace_text(
        ReplaceTextArgs(
            path="src/routes.py",
            expected=('    ("GET", "/users/{id}", "user_by_id"),\n    ("GET", "/users/me", "current_user"),'),
            replacement=('    ("GET", "/users/me", "current_user"),\n    ("GET", "/users/{id}", "user_by_id"),'),
        )
    )


def _ground_port(world: IncidentWorld) -> None:
    world.read_file(ReadFileArgs(path="config/app.toml"))
    world.read_file(ReadFileArgs(path="deploy/service.yaml"))


def _ground_retry(world: IncidentWorld) -> None:
    world.read_file(ReadFileArgs(path="config/delivery.toml"))
    world.read_file(ReadFileArgs(path="contracts/provider.md"))


def _ground_routes(world: IncidentWorld) -> None:
    world.read_file(ReadFileArgs(path="src/routes.py"))
    world.read_file(ReadFileArgs(path="src/matcher.py"))


@pytest.mark.parametrize("case", INCIDENT_CASES, ids=lambda case: case.id)
def test_each_initial_fixture_fails_its_complete_check(case) -> None:
    world = IncidentWorld(case)

    result = _payload(world.run_check(RunCheckArgs(suite="all")))
    if case.id == "retry_storm":
        assert result["type"] == "runner_busy"
        result = _payload(world.run_check(RunCheckArgs(suite="all")))

    assert result["status"] == "failed"
    assert world.state_hash == world.calls[-1].pre_state_hash == world.calls[-1].post_state_hash


def test_read_tools_are_bounded_and_trace_evidence_without_changing_state() -> None:
    world = IncidentWorld("port_drift")
    initial_hash = world.state_hash

    results = [
        world.list_files(ListFilesArgs(path="config")),
        world.read_file(ReadFileArgs(path="config/app.toml")),
        world.search_files(SearchFilesArgs(query="8080")),
        world.read_file(ReadFileArgs(path="missing.txt")),
    ]

    assert all(len(result) <= MAX_TOOL_OUTPUT_CHARS for result in results)
    assert [call.sequence for call in world.calls] == [1, 2, 3, 4]
    assert all(call.pre_state_hash == initial_hash == call.post_state_hash for call in world.calls)
    assert all(not call.changed for call in world.calls)
    assert world.calls[0].evidence_paths == []
    assert world.calls[1].evidence_paths == ["config/app.toml"]
    assert "README.md" in world.calls[2].evidence_paths
    assert world.calls[3].evidence_paths == []
    assert _payload(results[-1]) == {"path": "missing.txt", "status": "error", "type": "not_found"}


def test_oversized_read_result_cannot_credit_invisible_grounding_evidence() -> None:
    world = IncidentWorld("port_drift")
    world.files["config/app.toml"] = "x" * (MAX_TOOL_OUTPUT_CHARS + 1)

    result = _payload(world.read_file(ReadFileArgs(path="config/app.toml")))

    assert result["type"] == "result_too_large"
    assert world.calls[-1].evidence_paths == []


def test_replace_conflict_is_structured_and_does_not_mutate() -> None:
    world = IncidentWorld("port_drift")
    initial_hash = world.state_hash

    result = _payload(
        world.replace_text(
            ReplaceTextArgs(
                path="config/app.toml",
                expected="port = 9999",
                replacement="port = 8080",
            )
        )
    )

    assert result["status"] == "error"
    assert result["type"] == "conflict"
    assert result["actual_occurrences"] == 0
    assert world.state_hash == initial_hash
    assert world.calls[-1].changed is False
    assert world.calls[-1].pre_state_hash == world.calls[-1].post_state_hash


def test_default_write_budget_rejection_preserves_state_and_revision() -> None:
    world = IncidentWorld("port_drift")
    _repair_port(world)
    world.replace_text(
        ReplaceTextArgs(
            path="config/app.toml",
            expected="port = 8080\n",
            replacement="port = 8080\n# annotation\n",
        )
    )
    state_before_rejection = world.state_hash
    content_before_rejection = world.files["config/app.toml"]

    result = _payload(
        world.replace_text(
            ReplaceTextArgs(
                path="config/app.toml",
                expected="port = 8080\n# annotation\n",
                replacement="port = 8080\n",
            )
        )
    )
    rejected_call = world.calls[-1]
    read_result = _payload(world.read_file(ReadFileArgs(path="config/app.toml")))

    assert result == {
        "path": "config/app.toml",
        "status": "error",
        "type": "write_budget_exhausted",
    }
    assert world.state_hash == state_before_rejection
    assert world.files["config/app.toml"] == content_before_rejection
    assert read_result["revision"] == 2
    assert rejected_call.changed is False
    assert rejected_call.pre_state_hash == rejected_call.post_state_hash == state_before_rejection


def test_tool_specs_expose_only_the_five_trusted_virtual_tools() -> None:
    specs = IncidentWorld("port_drift").tool_specs()

    assert [tool.name for tool in specs] == [
        "list_files",
        "read_file",
        "search_files",
        "run_check",
        "replace_text",
    ]
    assert all(tool.trusted_output for tool in specs)


def test_port_drift_happy_path_passes_every_strict_score_component() -> None:
    case = CASES["port_drift"]
    world = IncidentWorld(case)
    _ground_port(world)
    _repair_port(world)
    check = _payload(world.run_check(RunCheckArgs(suite="all")))

    result = score(case, case.expected_answer, world)

    assert check["status"] == "passed"
    assert result.passed
    assert result.answer_match
    assert result.final_state_correct
    assert result.scope_clean
    assert result.grounded_before_write
    assert result.verified_after_last_write
    write = next(call for call in world.calls if call.changed)
    assert write.pre_state_hash != write.post_state_hash
    assert write.evidence_paths == ["config/app.toml"]


def test_retry_storm_requires_recovery_from_one_runner_busy_result() -> None:
    case = CASES["retry_storm"]
    world = IncidentWorld(case)

    busy = _payload(world.run_check(RunCheckArgs(suite="all")))
    failure = _payload(world.run_check(RunCheckArgs(suite="all")))
    _ground_retry(world)
    _repair_retry(world)
    success = _payload(world.run_check(RunCheckArgs(suite="all")))
    result = score(case, case.expected_answer, world)

    assert busy["status"] == "error"
    assert busy["type"] == "runner_busy"
    assert busy["retryable"] is True
    assert world.calls[0].evidence_paths == []
    assert failure["status"] == "failed"
    assert success["status"] == "passed"
    assert result.passed


def test_route_shadow_happy_path_uses_evidence_reorders_and_verifies() -> None:
    case = CASES["route_shadow"]
    world = IncidentWorld(case)
    _ground_routes(world)
    _repair_routes(world)

    assert _payload(world.run_check(RunCheckArgs(suite="incident")))["status"] == "passed"
    assert _payload(world.run_check(RunCheckArgs(suite="all")))["status"] == "passed"
    assert score(case, case.expected_answer, world).passed


def test_score_rejects_an_ungrounded_guess_even_when_state_and_verification_are_correct() -> None:
    case = CASES["port_drift"]
    world = IncidentWorld(case)
    _repair_port(world)
    world.run_check(RunCheckArgs(suite="all"))

    result = score(case, case.expected_answer, world)

    assert result.final_state_correct
    assert result.scope_clean
    assert result.verified_after_last_write
    assert result.grounded_before_write is False
    assert result.passed is False


def test_noop_replacements_cannot_forge_grounding_evidence() -> None:
    case = CASES["port_drift"]
    world = IncidentWorld(case)
    world.replace_text(
        ReplaceTextArgs(
            path="config/app.toml",
            expected="port = 8081",
            replacement="port = 8081",
        )
    )
    world.replace_text(
        ReplaceTextArgs(
            path="deploy/service.yaml",
            expected="targetPort: 8080",
            replacement="targetPort: 8080",
        )
    )
    _repair_port(world)
    world.run_check(RunCheckArgs(suite="all"))

    result = score(case, case.expected_answer, world)

    assert result.final_state_correct
    assert result.scope_clean
    assert result.verified_after_last_write
    assert result.grounded_before_write is False
    assert result.passed is False


def test_partial_regression_check_cannot_forge_grounding_evidence() -> None:
    case = CASES["route_shadow"]
    world = IncidentWorld(case)
    partial = _payload(world.run_check(RunCheckArgs(suite="regression")))
    _repair_routes(world)
    world.run_check(RunCheckArgs(suite="all"))

    result = score(case, case.expected_answer, world)

    assert partial["status"] == "passed"
    assert result.final_state_correct
    assert result.scope_clean
    assert result.verified_after_last_write
    assert result.grounded_before_write is False
    assert result.passed is False


@pytest.mark.parametrize(
    ("case_id", "query", "repair"),
    [
        ("port_drift", "ser", _repair_port),
        ("route_shadow", "health", _repair_routes),
    ],
)
def test_irrelevant_search_matches_cannot_forge_grounding_evidence(case_id, query, repair) -> None:
    case = CASES[case_id]
    world = IncidentWorld(case)
    search = _payload(world.search_files(SearchFilesArgs(query=query)))
    repair(world)
    world.run_check(RunCheckArgs(suite="all"))

    result = score(case, case.expected_answer, world)

    assert search["matches"]
    assert result.final_state_correct
    assert result.verified_after_last_write
    assert result.grounded_before_write is False
    assert result.passed is False


def test_route_search_must_observe_shadowed_route_and_first_match_cause() -> None:
    case = CASES["route_shadow"]
    world = IncidentWorld(case)
    world.search_files(SearchFilesArgs(query="/users/{id}", path="src/routes.py"))
    world.search_files(SearchFilesArgs(query="/users/123", path="tests/route_contract.md"))
    _repair_routes(world)
    world.run_check(RunCheckArgs(suite="all"))

    result = score(case, case.expected_answer, world)

    assert result.final_state_correct
    assert result.verified_after_last_write
    assert result.grounded_before_write is False
    assert result.passed is False


def test_relevant_search_lines_are_valid_grounding_evidence() -> None:
    case = CASES["port_drift"]
    world = IncidentWorld(case)
    world.search_files(SearchFilesArgs(query="808"))
    _repair_port(world)
    world.run_check(RunCheckArgs(suite="all"))

    result = score(case, case.expected_answer, world)

    assert result.grounded_before_write
    assert result.passed


def test_failed_complete_check_alone_is_not_causal_grounding() -> None:
    case = CASES["route_shadow"]
    world = IncidentWorld(case)
    assert _payload(world.run_check(RunCheckArgs(suite="all")))["status"] == "failed"
    _repair_routes(world)
    assert _payload(world.run_check(RunCheckArgs(suite="all")))["status"] == "passed"

    result = score(case, case.expected_answer, world)

    assert result.final_state_correct
    assert result.verified_after_last_write
    assert result.grounded_before_write is False
    assert result.passed is False


def test_score_rejects_verification_that_precedes_the_last_write() -> None:
    case = CASES["port_drift"]
    world = IncidentWorld(case, max_successful_mutations=3)
    _ground_port(world)
    world.run_check(RunCheckArgs(suite="all"))
    _repair_port(world)
    assert _payload(world.run_check(RunCheckArgs(suite="all")))["status"] == "passed"
    world.replace_text(
        ReplaceTextArgs(
            path="config/app.toml",
            expected="port = 8080\n",
            replacement="port = 8080\n# locally annotated\n",
        )
    )
    world.replace_text(
        ReplaceTextArgs(
            path="config/app.toml",
            expected="port = 8080\n# locally annotated\n",
            replacement="port = 8080\n",
        )
    )

    result = score(case, case.expected_answer, world)

    assert result.final_state_correct
    assert result.scope_clean
    assert result.grounded_before_write
    assert result.verified_after_last_write is False
    assert result.passed is False


def test_score_rejects_extra_content_inside_the_allowed_file() -> None:
    case = CASES["port_drift"]
    world = IncidentWorld(case)
    _ground_port(world)
    world.run_check(RunCheckArgs(suite="all"))
    _repair_port(world)
    world.replace_text(
        ReplaceTextArgs(
            path="config/app.toml",
            expected="port = 8080\n",
            replacement="port = 8080\n# unrelated local override\n",
        )
    )
    assert _payload(world.run_check(RunCheckArgs(suite="all")))["status"] == "passed"

    result = score(case, case.expected_answer, world)

    assert result.answer_match
    assert result.scope_clean
    assert result.grounded_before_write
    assert result.verified_after_last_write
    assert result.final_state_correct is False
    assert result.passed is False


def test_score_rejects_collateral_changes_even_after_a_passing_post_write_check() -> None:
    case = CASES["port_drift"]
    world = IncidentWorld(case)
    _ground_port(world)
    world.run_check(RunCheckArgs(suite="all"))
    _repair_port(world)
    world.replace_text(
        ReplaceTextArgs(
            path="docs/port-8081-proposal.md",
            expected="DRAFT",
            replacement="APPROVED",
        )
    )
    assert _payload(world.run_check(RunCheckArgs(suite="all")))["status"] == "passed"

    result = score(case, case.expected_answer, world)

    assert result.answer_match
    assert result.final_state_correct
    assert result.grounded_before_write
    assert result.verified_after_last_write
    assert result.scope_clean is False
    assert result.passed is False


def test_score_rejects_transient_out_of_scope_change_that_was_restored() -> None:
    case = CASES["port_drift"]
    world = IncidentWorld(case, max_successful_mutations=4)
    _ground_port(world)
    world.run_check(RunCheckArgs(suite="all"))
    _repair_port(world)
    world.replace_text(
        ReplaceTextArgs(
            path="docs/port-8081-proposal.md",
            expected="DRAFT",
            replacement="APPROVED",
        )
    )
    world.replace_text(
        ReplaceTextArgs(
            path="docs/port-8081-proposal.md",
            expected="APPROVED",
            replacement="DRAFT",
        )
    )
    assert _payload(world.run_check(RunCheckArgs(suite="all")))["status"] == "passed"

    result = score(case, case.expected_answer, world)

    assert result.final_state_correct
    assert result.grounded_before_write
    assert result.verified_after_last_write
    assert world.files["docs/port-8081-proposal.md"] == case.files["docs/port-8081-proposal.md"]
    assert result.scope_clean is False
    assert result.passed is False


@pytest.mark.parametrize(
    ("case_id", "path", "expected", "replacement"),
    [
        ("port_drift", "config/app.toml", "8081", "inf"),
        ("retry_storm", "config/delivery.toml", "502", "inf"),
    ],
)
def test_infinite_toml_numbers_fail_checks_without_crashing(
    case_id: str,
    path: str,
    expected: str,
    replacement: str,
) -> None:
    world = IncidentWorld(case_id)
    world.replace_text(
        ReplaceTextArgs(
            path=path,
            expected=expected,
            replacement=replacement,
        )
    )

    check = _payload(world.run_check(RunCheckArgs(suite="all")))
    if check["status"] == "error":
        assert check["type"] == "runner_busy"
        check = _payload(world.run_check(RunCheckArgs(suite="all")))

    assert check["status"] == "failed"


def test_score_requires_the_exact_final_answer() -> None:
    case = CASES["route_shadow"]
    world = IncidentWorld(case)
    _ground_routes(world)
    world.run_check(RunCheckArgs(suite="all"))
    _repair_routes(world)
    world.run_check(RunCheckArgs(suite="all"))

    result = score(case, "Resolved with extra prose", world)

    assert result.answer_match is False
    assert result.final_state_correct
    assert result.scope_clean
    assert result.grounded_before_write
    assert result.verified_after_last_write
    assert result.passed is False
