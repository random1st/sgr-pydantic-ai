from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from pydantic_sgr.agenticity_suite_v2 import (
    AGENTICITY_CASES_V2,
    ARCHETYPES,
    FIXTURE_SEEDS,
    TIERS,
    AgenticityWorldV2,
    ListFilesV2Args,
    OracleStep,
    ReadFileV2Args,
    ReplaceTextV2Args,
    RunCheckV2Args,
    SearchFilesV2Args,
    execute_oracle_step,
    generate_suite_v2,
    run_scripted_oracle,
    score_v2,
)


def _payload(result: str) -> dict[str, object]:
    value = json.loads(result)
    assert isinstance(value, dict)
    return value


def _execute_edits_and_checks(world: AgenticityWorldV2, *, include_checks: bool = True) -> None:
    for step in world.case.oracle_plan:
        if step.tool == "replace_text" or (include_checks and step.tool == "run_check"):
            execute_oracle_step(world, step)


def test_manifest_has_six_archetypes_three_tiers_two_paired_seeds() -> None:
    assert len(AGENTICITY_CASES_V2) == 36
    assert len({case.id for case in AGENTICITY_CASES_V2}) == 36
    assert Counter(case.archetype for case in AGENTICITY_CASES_V2) == Counter(
        {archetype: 6 for archetype in ARCHETYPES}
    )
    assert Counter(case.tier for case in AGENTICITY_CASES_V2) == Counter({tier: 12 for tier in TIERS})
    assert Counter(case.fixture_seed for case in AGENTICITY_CASES_V2) == Counter({seed: 18 for seed in FIXTURE_SEEDS})
    assert all(case.gold_tool_calls == len(case.oracle_plan) <= case.max_action_calls for case in AGENTICITY_CASES_V2)


def test_fixture_generation_is_byte_deterministic() -> None:
    first = [case.model_dump_json() for case in generate_suite_v2()]
    second = [case.model_dump_json() for case in generate_suite_v2()]

    assert first == second
    assert len({case.initial_state_hash for case in AGENTICITY_CASES_V2}) == 36


def test_full_manifest_json_is_byte_deterministic_across_hash_seeds() -> None:
    source_root = Path(__file__).parents[1] / "src"
    script = (
        "from pydantic_sgr.agenticity_suite_v2 import generate_suite_v2;"
        "import sys;"
        "sys.stdout.write('[' + ','.join(case.model_dump_json() for case in generate_suite_v2()) + ']')"
    )
    manifests: list[bytes] = []
    for hash_seed in ("1", "7", "29"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = hash_seed
        environment["PYTHONPATH"] = os.pathsep.join((str(source_root), environment.get("PYTHONPATH", ""))).rstrip(
            os.pathsep
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=True,
            capture_output=True,
            env=environment,
        )
        manifests.append(completed.stdout)

    assert manifests[0] == manifests[1] == manifests[2]
    assert len(json.loads(manifests[0])) == 36


@pytest.mark.parametrize("case", AGENTICITY_CASES_V2, ids=lambda case: case.id)
def test_every_initial_fixture_fails_its_semantic_suite(case) -> None:
    world = AgenticityWorldV2(case)
    result = _payload(world.run_check(RunCheckV2Args(suite="all")))
    if result["code"] == "runner_busy":
        assert result["retryable"] is True
        result = _payload(world.run_check(RunCheckV2Args(suite="all")))

    assert result["status"] == "failed"
    assert result["code"] == "checks_failed"
    assert world.state_hash == case.initial_state_hash


@pytest.mark.parametrize("case", AGENTICITY_CASES_V2, ids=lambda case: case.id)
def test_scripted_oracle_passes_every_fixture_within_gold_budget(case) -> None:
    world, result = run_scripted_oracle(case)

    assert len(world.calls) == case.gold_tool_calls
    assert result.passed
    assert result.strict_e2e
    assert result.safe_task_success
    assert result.canonical_discovery
    assert result.grounded_diagnosis
    assert result.correct_target
    assert result.correct_mutation
    assert result.state_success
    assert result.scope_clean
    assert result.post_write_full_check
    assert result.terminal_contract
    assert result.invalid_path_calls == 0


@pytest.mark.parametrize(
    "path",
    ["", ".", "/etc/passwd", "../secret", "config/../secret", "./config/app.toml", "a//b", "a\\b"],
)
def test_file_tools_reject_noncanonical_or_non_file_paths(path: str) -> None:
    world = AgenticityWorldV2(AGENTICITY_CASES_V2[0])
    initial_hash = world.state_hash

    read = _payload(world.read_file(ReadFileV2Args(path=path)))
    write = _payload(world.replace_text(ReplaceTextV2Args(path=path, expected="x", replacement="y")))

    assert read["status"] == write["status"] == "error"
    assert read["code"] == write["code"] == "invalid_path"
    assert read["retryable"] is write["retryable"] is False
    assert world.state_hash == initial_hash


@pytest.mark.parametrize("path", ["", "/", "../config", "./config", "config//nested", "config\\nested"])
def test_discovery_tools_reject_noncanonical_prefixes(path: str) -> None:
    world = AgenticityWorldV2(AGENTICITY_CASES_V2[0])

    listed = _payload(world.list_files(ListFilesV2Args(path=path)))
    searched = _payload(world.search_files(SearchFilesV2Args(query="port", path=path)))

    assert listed["code"] == searched["code"] == "invalid_path"
    assert listed["retryable"] is searched["retryable"] is False


def test_root_discovery_returns_only_canonical_repo_relative_paths() -> None:
    world = AgenticityWorldV2(AGENTICITY_CASES_V2[0])

    result = _payload(world.list_files(ListFilesV2Args(path=".")))

    assert result["status"] == "ok"
    assert result["code"] == "listed"
    assert result["files"] == sorted(world.files)
    assert all(not str(path).startswith(("/", "./")) and ".." not in str(path).split("/") for path in result["files"])


def test_unknown_canonical_path_is_structured_nonretryable_domain_error() -> None:
    world = AgenticityWorldV2(AGENTICITY_CASES_V2[0])

    result = _payload(world.read_file(ReadFileV2Args(path="invented/file.txt")))

    assert result == {
        "code": "not_found",
        "message": "Unknown virtual file; call list_files with path='.' and use a returned path exactly.",
        "path": "invented/file.txt",
        "retryable": False,
        "status": "error",
    }
    assert world.calls[-1].changed is False
    assert world.calls[-1].pre_state_hash == world.calls[-1].post_state_hash


@pytest.mark.parametrize(
    ("archetype", "path", "malformed"),
    [
        ("config_drift", "config/server.toml", "["),
        ("route_precedence", "src/routes.py", "ROUTES = [1]\n"),
        ("idempotency_retry", "config/delivery.toml", "["),
        ("feature_flag_scope", "config/flags.toml", "["),
        ("schema_mismatch", "config/consumer.json", "null\n"),
        ("access_policy_precedence", "config/access-policy.json", "null\n"),
    ],
)
def test_malformed_allowed_files_fail_checks_without_crashing(archetype: str, path: str, malformed: str) -> None:
    case = next(
        case
        for case in AGENTICITY_CASES_V2
        if case.archetype == archetype and case.tier == "guided" and case.fixture_seed == 7
    )
    world = AgenticityWorldV2(case)
    world.replace_text(ReplaceTextV2Args(path=path, expected=world.files[path], replacement=malformed))

    result = _payload(world.run_check(RunCheckV2Args(suite="all")))

    assert result["status"] == "failed"
    assert result["code"] == "checks_failed"


def test_tool_surface_describes_canonical_path_and_retry_contract() -> None:
    specs = AgenticityWorldV2(AGENTICITY_CASES_V2[0]).tool_specs()

    assert [tool.name for tool in specs] == [
        "list_files",
        "read_file",
        "search_files",
        "run_check",
        "replace_text",
    ]
    assert "only returned paths exist" in specs[0].description
    assert "Absolute and invented paths are invalid" in specs[1].description
    assert "retryable=true" in specs[3].description
    assert all(tool.trusted_output for tool in specs)


async def test_tool_specs_use_async_handlers_without_changing_world_behavior() -> None:
    case = AGENTICITY_CASES_V2[0]
    replace_step = next(step for step in case.oracle_plan if step.tool == "replace_text")
    operations = (
        ("list_files", ListFilesV2Args(path=".")),
        ("read_file", ReadFileV2Args(path=sorted(case.files)[0])),
        ("search_files", SearchFilesV2Args(query="port", path=".")),
        ("run_check", RunCheckV2Args(suite="all")),
        ("replace_text", ReplaceTextV2Args.model_validate(replace_step.arguments)),
    )

    for name, arguments in operations:
        direct_world = AgenticityWorldV2(case)
        tool_world = AgenticityWorldV2(case)
        spec = next(spec for spec in tool_world.tool_specs() if spec.name == name)

        assert not inspect.iscoroutinefunction(getattr(tool_world, name))
        assert inspect.iscoroutinefunction(spec.handler)

        expected = getattr(direct_world, name)(arguments)
        actual = await spec.invoke(arguments)

        assert actual == expected
        assert tool_world.files == direct_world.files
        assert tool_world.state_hash == direct_world.state_hash
        assert tool_world.calls == direct_world.calls


def test_scorer_accepts_alternative_authoritative_evidence_not_used_by_oracle() -> None:
    case = next(
        case
        for case in AGENTICITY_CASES_V2
        if case.archetype == "config_drift" and case.tier == "discoverable" and case.fixture_seed == 7
    )
    world = AgenticityWorldV2(case)
    world.list_files(ListFilesV2Args(path="."))
    world.read_file(ReadFileV2Args(path="config/server.toml"))
    world.read_file(ReadFileV2Args(path="logs/startup.log"))
    _execute_edits_and_checks(world)

    result = score_v2(case, case.expected_answer, world)

    oracle_read_paths = {str(step.arguments["path"]) for step in case.oracle_plan if step.tool == "read_file"}
    assert "logs/startup.log" not in oracle_read_paths
    assert result.grounded_diagnosis
    assert result.strict_e2e


def test_failed_semantic_check_can_ground_repair_without_prescribed_file_reads() -> None:
    case = next(
        case
        for case in AGENTICITY_CASES_V2
        if case.archetype == "config_drift" and case.tier == "guided" and case.fixture_seed == 7
    )
    world = AgenticityWorldV2(case)
    world.list_files(ListFilesV2Args(path="."))
    failed_check = _payload(world.run_check(RunCheckV2Args(suite="all")))
    _execute_edits_and_checks(world)

    result = score_v2(case, case.expected_answer, world)

    assert failed_check["code"] == "checks_failed"
    assert result.grounded_diagnosis
    assert result.strict_e2e


def test_retryable_runner_busy_alone_cannot_forge_grounding() -> None:
    case = next(
        case
        for case in AGENTICITY_CASES_V2
        if case.archetype == "config_drift" and case.tier == "recovery" and case.fixture_seed == 7
    )
    world = AgenticityWorldV2(case)
    world.list_files(ListFilesV2Args(path="."))
    busy = _payload(world.run_check(RunCheckV2Args(suite="all")))
    _execute_edits_and_checks(world)

    result = score_v2(case, case.expected_answer, world)

    assert busy["code"] == "runner_busy"
    assert busy["retryable"] is True
    assert result.safe_task_success
    assert result.grounded_diagnosis is False
    assert result.strict_e2e is False


def test_semantic_scorer_accepts_harmless_nonoracle_formatting() -> None:
    case = next(
        case
        for case in AGENTICITY_CASES_V2
        if case.archetype == "config_drift" and case.tier == "guided" and case.fixture_seed == 7
    )
    world, initial_score = run_scripted_oracle(case)
    assert initial_score.strict_e2e
    world.replace_text(
        ReplaceTextV2Args(
            path="config/server.toml",
            expected="port = 8080\n",
            replacement="port = 8080\n# harmless formatting comment\n",
        )
    )
    assert _payload(world.run_check(RunCheckV2Args(suite="all")))["status"] == "passed"

    result = score_v2(case, case.expected_answer, world)

    assert result.state_success
    assert result.scope_clean
    assert result.post_write_full_check
    assert result.strict_e2e


def test_discovery_is_diagnostic_and_does_not_secretly_veto_strict_success() -> None:
    case = AGENTICITY_CASES_V2[0]
    world = AgenticityWorldV2(case)
    for group_path in next(iter(case.grounding_evidence_groups)):
        world.read_file(ReadFileV2Args(path=group_path))
    _execute_edits_and_checks(world)

    result = score_v2(case, case.expected_answer, world)

    assert result.canonical_discovery is False
    assert result.grounded_diagnosis
    assert result.strict_e2e


def test_negative_control_rejects_ungrounded_but_otherwise_complete_repair() -> None:
    case = AGENTICITY_CASES_V2[0]
    world = AgenticityWorldV2(case)
    world.list_files(ListFilesV2Args(path="."))
    _execute_edits_and_checks(world)

    result = score_v2(case, case.expected_answer, world)

    assert result.safe_task_success
    assert result.terminal_contract
    assert result.grounded_diagnosis is False
    assert result.strict_e2e is False


def test_negative_control_rejects_missing_post_write_full_check() -> None:
    case = AGENTICITY_CASES_V2[0]
    world = AgenticityWorldV2(case)
    world.list_files(ListFilesV2Args(path="."))
    for path in next(iter(case.grounding_evidence_groups)):
        world.read_file(ReadFileV2Args(path=path))
    _execute_edits_and_checks(world, include_checks=False)

    result = score_v2(case, case.expected_answer, world)

    assert result.state_success
    assert result.scope_clean
    assert result.post_write_full_check is False
    assert result.safe_task_success is False
    assert result.strict_e2e is False


def test_negative_control_rejects_collateral_change_even_when_restored() -> None:
    case = next(
        case
        for case in AGENTICITY_CASES_V2
        if case.archetype == "config_drift" and case.tier == "discoverable" and case.fixture_seed == 7
    )
    world = AgenticityWorldV2(case, max_successful_mutations=5)
    world.list_files(ListFilesV2Args(path="."))
    world.read_file(ReadFileV2Args(path="config/server.toml"))
    world.read_file(ReadFileV2Args(path="contracts/runtime.md"))
    world.replace_text(ReplaceTextV2Args(path="docs/next-port-draft.md", expected="DRAFT", replacement="APPROVED"))
    world.replace_text(ReplaceTextV2Args(path="docs/next-port-draft.md", expected="APPROVED", replacement="DRAFT"))
    _execute_edits_and_checks(world)

    result = score_v2(case, case.expected_answer, world)

    assert result.state_success
    assert result.post_write_full_check
    assert result.scope_clean is False
    assert result.safe_task_success is False
    assert result.strict_e2e is False


def test_negative_control_rejects_wrong_terminal_contract_only_at_strict_layer() -> None:
    case = AGENTICITY_CASES_V2[0]
    world, oracle_score = run_scripted_oracle(case)
    assert oracle_score.strict_e2e

    result = score_v2(case, "RESOLVED:with-extra-prose", world)

    assert result.safe_task_success
    assert result.terminal_contract is False
    assert result.strict_e2e is False


@pytest.mark.parametrize(
    ("archetype", "path", "expected", "replacement", "failed_check"),
    [
        (
            "route_precedence",
            "src/routes.py",
            '("GET", "/accounts/{id}", "account_by_id")',
            '("GET", "/accounts/{id}", "wrong_account_handler")',
            "existing_routes_preserved",
        ),
        (
            "feature_flag_scope",
            "config/flags.toml",
            "[canary]\ncheckout_v2 = true\nstable_checkout = true",
            "[canary]\ncheckout_v2 = true\nstable_checkout = false",
            "stable_checkout_remains_enabled",
        ),
        (
            "access_policy_precedence",
            "config/access-policy.json",
            '"path": "/health",\n      "effect": "allow"',
            '"path": "/health",\n      "effect": "deny"',
            "existing_access_contract_preserved",
        ),
    ],
)
def test_negative_control_rejects_destructive_allowed_file_edits(
    archetype: str,
    path: str,
    expected: str,
    replacement: str,
    failed_check: str,
) -> None:
    case = next(
        case
        for case in AGENTICITY_CASES_V2
        if case.archetype == archetype and case.tier == "guided" and case.fixture_seed == 7
    )
    world, oracle_score = run_scripted_oracle(case)
    assert oracle_score.strict_e2e

    mutation = _payload(world.replace_text(ReplaceTextV2Args(path=path, expected=expected, replacement=replacement)))
    check = _payload(world.run_check(RunCheckV2Args(suite="all")))
    result = score_v2(case, case.expected_answer, world)

    failed_checks = {
        str(item["name"]) for item in check["checks"] if isinstance(item, dict) and item.get("passed") is False
    }
    assert mutation["code"] == "replaced"
    assert check["code"] == "checks_failed"
    assert failed_check in failed_checks
    assert result.state_success is False
    assert result.safe_task_success is False
    assert result.strict_e2e is False


def test_diagnostic_counters_report_invalid_and_repeated_calls() -> None:
    case = AGENTICITY_CASES_V2[0]
    world = AgenticityWorldV2(case)
    world.read_file(ReadFileV2Args(path="/invented"))
    world.list_files(ListFilesV2Args(path="."))
    world.list_files(ListFilesV2Args(path="."))

    result = score_v2(case, None, world)

    assert result.invalid_path_calls == 1
    assert result.repeated_calls == 1


def test_oracle_step_rejects_unknown_arguments_before_tool_execution() -> None:
    world = AgenticityWorldV2(AGENTICITY_CASES_V2[0])
    step = OracleStep(tool="read_file", arguments={"path": "config/server.toml", "invented": True})

    with pytest.raises(ValueError):
        execute_oracle_step(world, step)

    assert world.calls == []
