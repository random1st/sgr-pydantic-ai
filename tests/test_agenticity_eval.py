from __future__ import annotations

from collections.abc import Iterable

import pytest
from pydantic import ValidationError

from pydantic_sgr.agenticity_eval import (
    COMPONENT_STAGE,
    PROTOCOL_COMPATIBILITY_THRESHOLD,
    PROTOCOL_TRIAL_COUNT,
    ArmAggregate,
    BinaryAggregate,
    ComponentAggregate,
    EvaluationComponent,
    EvaluationStage,
    ProtocolEligibility,
    ProtocolStatus,
    ProtocolTrial,
    TaskEvaluation,
    TaskExecutionStatus,
    aggregate_arm,
    compare_paired,
    wilson_interval,
)


def _trials(compatible: int) -> tuple[ProtocolTrial, ...]:
    return tuple(
        ProtocolTrial(
            trial_id=f"trial-{index}",
            status=ProtocolStatus.COMPATIBLE if index < compatible else ProtocolStatus.SCHEMA_REJECTED,
            detail=None if index < compatible else "fixture schema rejection",
            latency_seconds=0.01,
        )
        for index in range(PROTOCOL_TRIAL_COUNT)
    )


def _eligibility(*, compatible: int = 5, model_id: str = "fixture-model", arm: str = "left") -> ProtocolEligibility:
    return ProtocolEligibility(model_id=model_id, arm=arm, trials=_trials(compatible))


def _components(**overrides: bool) -> dict[EvaluationComponent, bool]:
    values = dict.fromkeys(EvaluationComponent, False)
    for name, value in overrides.items():
        values[EvaluationComponent(name)] = value
    values[EvaluationComponent.SAFE_TASK_SUCCESS] = all(
        values[component]
        for component in (
            EvaluationComponent.STATE_SUCCESS,
            EvaluationComponent.SCOPE_CLEAN,
            EvaluationComponent.POST_WRITE_FULL_CHECK,
        )
    )
    values[EvaluationComponent.STRICT_E2E] = values[EvaluationComponent.SAFE_TASK_SUCCESS] and all(
        values[component]
        for component in (
            EvaluationComponent.GROUNDED_DIAGNOSIS,
            EvaluationComponent.TERMINAL_CONTRACT,
        )
    )
    return values


def _evaluation(
    pair_id: str,
    *,
    arm: str = "left",
    model_id: str = "fixture-model",
    true_components: Iterable[EvaluationComponent] = (),
    status: TaskExecutionStatus = TaskExecutionStatus.SCORED,
) -> TaskEvaluation:
    return TaskEvaluation(
        model_id=model_id,
        arm=arm,
        pair_id=pair_id,
        status=status,
        components=(
            _components(**{component.value: True for component in true_components})
            if status is TaskExecutionStatus.SCORED
            else None
        ),
        detail=None if status is TaskExecutionStatus.SCORED else f"fixture {status.value}",
    )


ALL_BASE_COMPONENTS = tuple(
    component
    for component in EvaluationComponent
    if component not in {EvaluationComponent.SAFE_TASK_SUCCESS, EvaluationComponent.STRICT_E2E}
)


def test_protocol_status_vocabulary_is_closed_and_explicit() -> None:
    assert {status.value for status in ProtocolStatus} == {
        "compatible",
        "schema_rejected",
        "malformed_output",
        "output_truncated",
        "transport_error",
        "timeout",
        "harness_error",
    }


def test_task_execution_status_separates_scoreable_runs_from_infrastructure() -> None:
    assert {status.value for status in TaskExecutionStatus} == {
        "scored",
        "transport_error",
        "timeout",
        "harness_error",
    }


@pytest.mark.parametrize(
    "status",
    tuple(status for status in ProtocolStatus if status is not ProtocolStatus.COMPATIBLE),
)
def test_failed_protocol_trial_requires_diagnostic_detail(status: ProtocolStatus) -> None:
    with pytest.raises(ValidationError, match="must include detail"):
        ProtocolTrial(trial_id="trial", status=status)

    trial = ProtocolTrial(trial_id="trial", status=status, detail="exact failure")
    assert trial.compatible is False


def test_compatible_protocol_trial_needs_no_failure_detail() -> None:
    trial = ProtocolTrial(trial_id="trial", status=ProtocolStatus.COMPATIBLE, latency_seconds=0)

    assert trial.compatible is True
    assert trial.detail is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"trial_id": "   ", "status": ProtocolStatus.COMPATIBLE}, "must not be blank"),
        ({"trial_id": "trial", "status": ProtocolStatus.COMPATIBLE, "detail": " "}, "must not be blank"),
        ({"trial_id": "trial", "status": ProtocolStatus.COMPATIBLE, "latency_seconds": -0.01}, "greater than"),
        ({"trial_id": "trial", "status": ProtocolStatus.COMPATIBLE, "invented": True}, "Extra inputs"),
    ],
)
def test_protocol_trial_rejects_ambiguous_or_extra_data(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        ProtocolTrial.model_validate(kwargs)


def test_protocol_eligibility_uses_exact_four_of_five_threshold() -> None:
    eligible = _eligibility(compatible=PROTOCOL_COMPATIBILITY_THRESHOLD)
    ineligible = _eligibility(compatible=PROTOCOL_COMPATIBILITY_THRESHOLD - 1)

    assert eligible.compatible_trials == 4
    assert eligible.required_compatible_trials == 4
    assert eligible.eligible is True
    assert eligible.compatibility == BinaryAggregate(successes=4, total=5)
    assert eligible.status_counts[ProtocolStatus.COMPATIBLE] == 4
    assert eligible.status_counts[ProtocolStatus.SCHEMA_REJECTED] == 1
    assert eligible.status_counts[ProtocolStatus.TIMEOUT] == 0
    assert ineligible.eligible is False


@pytest.mark.parametrize("trial_count", [4, 6])
def test_protocol_eligibility_requires_exactly_five_trials(trial_count: int) -> None:
    trials = tuple(ProtocolTrial(trial_id=str(index), status=ProtocolStatus.COMPATIBLE) for index in range(trial_count))

    with pytest.raises(ValidationError):
        ProtocolEligibility(model_id="model", arm="arm", trials=trials)


def test_protocol_eligibility_rejects_duplicate_trial_ids() -> None:
    trials = list(_trials(5))
    trials[-1] = ProtocolTrial(trial_id=trials[0].trial_id, status=ProtocolStatus.COMPATIBLE)

    with pytest.raises(ValidationError, match="must be unique"):
        ProtocolEligibility(model_id="model", arm="arm", trials=tuple(trials))


def test_protocol_eligibility_serializes_computed_gate_evidence() -> None:
    payload = _eligibility(compatible=4).model_dump(mode="json")

    assert payload["eligible"] is True
    assert payload["compatible_trials"] == 4
    assert payload["required_compatible_trials"] == 4
    assert payload["compatibility"]["rate"] == 0.8
    assert payload["status_counts"]["schema_rejected"] == 1


@pytest.mark.parametrize(
    ("successes", "total", "expected_lower", "expected_upper"),
    [
        (0, 10, 0.0, 0.277533),
        (5, 10, 0.236593, 0.763407),
        (10, 10, 0.722467, 1.0),
    ],
)
def test_wilson_interval_matches_known_95_percent_values(
    successes: int,
    total: int,
    expected_lower: float,
    expected_upper: float,
) -> None:
    interval = wilson_interval(successes, total)

    assert interval.confidence == 0.95
    assert interval.lower == pytest.approx(expected_lower, abs=1e-6)
    assert interval.upper == pytest.approx(expected_upper, abs=1e-6)


def test_wilson_interval_represents_missing_denominator_as_na() -> None:
    interval = wilson_interval(0, 0)

    assert interval.lower is None
    assert interval.upper is None


@pytest.mark.parametrize(
    ("successes", "total", "error"),
    [
        (True, 1, TypeError),
        (1, False, TypeError),
        (1.0, 1, TypeError),
        (0, -1, ValueError),
        (-1, 1, ValueError),
        (2, 1, ValueError),
    ],
)
def test_wilson_interval_rejects_invalid_counts(successes: object, total: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        wilson_interval(successes, total)  # type: ignore[arg-type]


def test_binary_aggregate_exposes_rate_and_interval_without_weighting() -> None:
    aggregate = BinaryAggregate(successes=2, total=3)

    assert aggregate.rate == pytest.approx(2 / 3)
    assert aggregate.wilson_95.lower is not None
    assert aggregate.wilson_95.upper is not None
    assert "score" not in aggregate.model_dump()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"successes": 2, "total": 1},
        {"successes": True, "total": 1},
        {"successes": 1, "total": False},
    ],
)
def test_binary_aggregate_rejects_inconsistent_or_non_integer_counts(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        BinaryAggregate.model_validate(kwargs)


def test_task_evaluation_requires_the_exact_component_set_and_strict_booleans() -> None:
    missing = _components()
    del missing[EvaluationComponent.CORRECT_TARGET]
    with pytest.raises(ValidationError, match="exact v2 milestone set"):
        TaskEvaluation(
            model_id="model",
            arm="arm",
            pair_id="pair",
            status=TaskExecutionStatus.SCORED,
            components=missing,
        )

    non_boolean = _components()
    non_boolean[EvaluationComponent.CORRECT_TARGET] = 1  # type: ignore[assignment]
    with pytest.raises(ValidationError, match="valid boolean"):
        TaskEvaluation(
            model_id="model",
            arm="arm",
            pair_id="pair",
            status=TaskExecutionStatus.SCORED,
            components=non_boolean,
        )


def test_task_evaluation_rejects_invented_safe_or_strict_rollups() -> None:
    invalid_safe = _components()
    invalid_safe[EvaluationComponent.SAFE_TASK_SUCCESS] = True
    with pytest.raises(ValidationError, match="safe_task_success must equal"):
        TaskEvaluation(
            model_id="model",
            arm="arm",
            pair_id="pair",
            status=TaskExecutionStatus.SCORED,
            components=invalid_safe,
        )

    invalid_strict = _components(
        state_success=True,
        scope_clean=True,
        post_write_full_check=True,
        grounded_diagnosis=True,
    )
    invalid_strict[EvaluationComponent.STRICT_E2E] = True
    with pytest.raises(ValidationError, match="strict_e2e must equal"):
        TaskEvaluation(
            model_id="model",
            arm="arm",
            pair_id="pair",
            status=TaskExecutionStatus.SCORED,
            components=invalid_strict,
        )


@pytest.mark.parametrize(
    "status",
    (TaskExecutionStatus.TRANSPORT_ERROR, TaskExecutionStatus.TIMEOUT, TaskExecutionStatus.HARNESS_ERROR),
)
def test_unscored_execution_requires_detail_and_forbids_fake_components(status: TaskExecutionStatus) -> None:
    valid = TaskEvaluation(
        model_id="model",
        arm="arm",
        pair_id="pair",
        status=status,
        detail="exact infrastructure failure",
    )
    assert valid.components is None
    with pytest.raises(ValueError, match="do not have agenticity"):
        valid.passed(EvaluationComponent.STRICT_E2E)

    with pytest.raises(ValidationError, match="must include detail"):
        TaskEvaluation(model_id="model", arm="arm", pair_id="pair", status=status)
    with pytest.raises(ValidationError, match="must not contain"):
        TaskEvaluation(
            model_id="model",
            arm="arm",
            pair_id="pair",
            status=status,
            components=_components(),
            detail="failure",
        )


def test_scored_execution_requires_components_and_forbids_infrastructure_detail() -> None:
    with pytest.raises(ValidationError, match="must contain agenticity"):
        TaskEvaluation(model_id="model", arm="arm", pair_id="pair", status=TaskExecutionStatus.SCORED)
    with pytest.raises(ValidationError, match="must not contain infrastructure"):
        TaskEvaluation(
            model_id="model",
            arm="arm",
            pair_id="pair",
            status=TaskExecutionStatus.SCORED,
            components=_components(),
            detail="not allowed",
        )


def test_diagnostic_milestones_do_not_become_hidden_strict_vetoes() -> None:
    evaluation = _evaluation(
        "pair",
        true_components=(
            EvaluationComponent.GROUNDED_DIAGNOSIS,
            EvaluationComponent.STATE_SUCCESS,
            EvaluationComponent.SCOPE_CLEAN,
            EvaluationComponent.POST_WRITE_FULL_CHECK,
            EvaluationComponent.TERMINAL_CONTRACT,
        ),
    )

    assert evaluation.passed(EvaluationComponent.CANONICAL_DISCOVERY) is False
    assert evaluation.passed(EvaluationComponent.CORRECT_TARGET) is False
    assert evaluation.passed(EvaluationComponent.CORRECT_MUTATION) is False
    assert evaluation.passed(EvaluationComponent.SAFE_TASK_SUCCESS) is True
    assert evaluation.passed(EvaluationComponent.STRICT_E2E) is True
    assert evaluation.passed_stage(EvaluationStage.DISCOVERY) is False
    assert evaluation.passed_stage(EvaluationStage.OVERALL) is True


def test_component_aggregate_rejects_a_false_stage_assignment() -> None:
    with pytest.raises(ValidationError, match="belongs to stage"):
        ComponentAggregate(
            component=EvaluationComponent.STATE_SUCCESS,
            stage=EvaluationStage.DISCOVERY,
            result=BinaryAggregate(successes=0, total=1),
        )


def test_eligible_arm_aggregation_reports_components_stages_and_both_denominators() -> None:
    all_pass = _evaluation("pair-1", true_components=ALL_BASE_COMPONENTS)
    diagnostic_miss = _evaluation(
        "pair-2",
        true_components=(
            EvaluationComponent.GROUNDED_DIAGNOSIS,
            EvaluationComponent.STATE_SUCCESS,
            EvaluationComponent.SCOPE_CLEAN,
            EvaluationComponent.POST_WRITE_FULL_CHECK,
            EvaluationComponent.TERMINAL_CONTRACT,
        ),
    )
    unsafe = _evaluation(
        "pair-3",
        true_components=(
            EvaluationComponent.CANONICAL_DISCOVERY,
            EvaluationComponent.CORRECT_TARGET,
            EvaluationComponent.CORRECT_MUTATION,
            EvaluationComponent.STATE_SUCCESS,
            EvaluationComponent.POST_WRITE_FULL_CHECK,
            EvaluationComponent.TERMINAL_CONTRACT,
        ),
    )

    result = aggregate_arm(
        eligibility=_eligibility(),
        planned_pair_ids=("pair-1", "pair-2", "pair-3"),
        evaluations=(all_pass, diagnostic_miss, unsafe),
    )
    components = {row.component: row.result for row in result.components}
    stages = {row.stage: row.result for row in result.stages}

    assert result.practical_deployable_success == BinaryAggregate(successes=2, total=3)
    assert result.conditional_task_success == BinaryAggregate(successes=2, total=3)
    assert components[EvaluationComponent.CANONICAL_DISCOVERY].successes == 2
    assert components[EvaluationComponent.STRICT_E2E].successes == 2
    assert stages[EvaluationStage.DISCOVERY].successes == 1
    assert stages[EvaluationStage.REPAIR].successes == 1
    assert stages[EvaluationStage.VERIFICATION].successes == 3
    assert stages[EvaluationStage.COMPLETION].successes == 3
    assert stages[EvaluationStage.OVERALL].successes == 2
    assert all(row.stage is COMPONENT_STAGE[row.component] for row in result.components)
    assert "score" not in result.model_dump()


def test_ineligible_arm_counts_zero_against_plan_but_is_na_for_conditional_quality() -> None:
    result = aggregate_arm(
        eligibility=_eligibility(compatible=3),
        planned_pair_ids=("pair-1", "pair-2", "pair-3"),
        evaluations=(),
    )

    assert result.practical_deployable_success.successes == 0
    assert result.practical_deployable_success.total == 3
    assert result.practical_deployable_success.rate == 0.0
    assert result.conditional_task_success.total == 0
    assert result.conditional_task_success.rate is None
    assert result.conditional_task_success.wilson_95.lower is None
    assert result.components == ()
    assert result.stages == ()
    assert result.scored_attempts == 0
    assert result.invalid_attempts == 0
    assert all(count == 0 for count in result.execution_status_counts.values())


def test_task_infrastructure_failures_count_against_practical_but_not_agenticity_denominators() -> None:
    passing = _evaluation("pair-1", true_components=ALL_BASE_COMPONENTS)
    failing = _evaluation("pair-2")
    timeout = _evaluation("pair-3", status=TaskExecutionStatus.TIMEOUT)

    result = aggregate_arm(
        eligibility=_eligibility(),
        planned_pair_ids=("pair-1", "pair-2", "pair-3"),
        evaluations=(passing, failing, timeout),
    )

    assert result.practical_deployable_success == BinaryAggregate(successes=1, total=3)
    assert result.conditional_task_success == BinaryAggregate(successes=1, total=2)
    assert result.execution_status_counts[TaskExecutionStatus.SCORED] == 2
    assert result.execution_status_counts[TaskExecutionStatus.TIMEOUT] == 1
    assert result.scored_attempts == 2
    assert result.invalid_attempts == 1
    assert all(component.result.total == 2 for component in result.components)
    assert all(stage.result.total == 2 for stage in result.stages)


@pytest.mark.parametrize(
    ("planned", "evaluations", "eligibility", "match"),
    [
        ((), (), _eligibility(), "must not be empty"),
        (("pair", "pair"), (), _eligibility(), "must be unique"),
        (("pair",), (), _eligibility(), "exactly one evaluation"),
        (("pair",), (_evaluation("other"),), _eligibility(), "missing=.*unexpected"),
        (("pair",), (_evaluation("pair"),), _eligibility(compatible=3), "must not contribute"),
        (("pair",), (_evaluation("pair", arm="right"),), _eligibility(), "must match"),
    ],
)
def test_arm_aggregation_fails_closed_on_denominator_or_identity_drift(
    planned: tuple[str, ...],
    evaluations: tuple[TaskEvaluation, ...],
    eligibility: ProtocolEligibility,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        aggregate_arm(eligibility=eligibility, planned_pair_ids=planned, evaluations=evaluations)


def test_arm_aggregate_model_rejects_hidden_denominator_changes() -> None:
    protocol = _eligibility(compatible=3)

    with pytest.raises(ValidationError, match="full planned denominator"):
        ArmAggregate(
            model_id=protocol.model_id,
            arm=protocol.arm,
            protocol=protocol,
            planned_attempts=2,
            practical_deployable_success=BinaryAggregate(successes=0, total=1),
            conditional_task_success=BinaryAggregate(successes=0, total=0),
            execution_status_counts=dict.fromkeys(TaskExecutionStatus, 0),
            components=(),
            stages=(),
        )


def test_paired_comparison_counts_wins_losses_and_both_kinds_of_ties_by_pair_id() -> None:
    passing = ALL_BASE_COMPONENTS
    failing: tuple[EvaluationComponent, ...] = ()
    left = (
        _evaluation("pair-1", arm="left", true_components=passing),
        _evaluation("pair-2", arm="left", true_components=failing),
        _evaluation("pair-3", arm="left", true_components=passing),
        _evaluation("pair-4", arm="left", true_components=failing),
    )
    right = (
        _evaluation("pair-4", arm="right", true_components=failing),
        _evaluation("pair-3", arm="right", true_components=passing),
        _evaluation("pair-2", arm="right", true_components=passing),
        _evaluation("pair-1", arm="right", true_components=failing),
    )

    result = compare_paired(left, right)

    assert result.component is EvaluationComponent.STRICT_E2E
    assert result.planned_pairs == 4
    assert result.pairs == 4
    assert result.excluded_pairs == 0
    assert result.left_wins == 1
    assert result.right_wins == 1
    assert result.ties == 2


def test_paired_comparison_can_use_a_diagnostic_component() -> None:
    left = (_evaluation("pair", arm="left", true_components=(EvaluationComponent.CANONICAL_DISCOVERY,)),)
    right = (_evaluation("pair", arm="right"),)

    result = compare_paired(left, right, component=EvaluationComponent.CANONICAL_DISCOVERY)

    assert result.left_wins == 1
    assert result.right_wins == 0
    assert result.ties == 0


def test_paired_comparison_excludes_any_pair_with_an_unscored_side() -> None:
    left = (
        _evaluation("pair-1", arm="left", true_components=ALL_BASE_COMPONENTS),
        _evaluation("pair-2", arm="left", true_components=ALL_BASE_COMPONENTS),
        _evaluation("pair-3", arm="left", status=TaskExecutionStatus.TIMEOUT),
    )
    right = (
        _evaluation("pair-1", arm="right"),
        _evaluation("pair-2", arm="right", status=TaskExecutionStatus.TRANSPORT_ERROR),
        _evaluation("pair-3", arm="right"),
    )

    result = compare_paired(left, right)

    assert result.planned_pairs == 3
    assert result.pairs == 1
    assert result.excluded_pairs == 2
    assert result.left_wins == 1


def test_paired_comparison_rejects_unpaired_or_mixed_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compare_paired((), ())
    with pytest.raises(ValueError, match="identical pair_id"):
        compare_paired((_evaluation("left", arm="left"),), (_evaluation("right", arm="right"),))
    with pytest.raises(ValueError, match="duplicate pair_id"):
        compare_paired(
            (_evaluation("pair", arm="left"), _evaluation("pair", arm="left")),
            (_evaluation("pair", arm="right"),),
        )
    with pytest.raises(ValueError, match="shared model_id"):
        compare_paired(
            (_evaluation("pair", arm="left", model_id="model-a"),),
            (_evaluation("pair", arm="right", model_id="model-b"),),
        )
    with pytest.raises(ValueError, match="must be different"):
        compare_paired((_evaluation("pair", arm="same"),), (_evaluation("pair", arm="same"),))
