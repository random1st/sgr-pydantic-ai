"""Protocol eligibility and unweighted aggregation for agenticity benchmark v2.

The module deliberately knows nothing about a benchmark world or its tools.  It
accepts already-scored binary milestones, keeps protocol compatibility separate
from task quality, and exposes only counts and proportions.  In particular,
there is no weighted "agenticity score".
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
from math import sqrt
from typing import ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    computed_field,
    field_validator,
    model_validator,
)

PROTOCOL_TRIAL_COUNT = 5
PROTOCOL_COMPATIBILITY_THRESHOLD = 4
_WILSON_95_Z = 1.959963984540054


class ProtocolStatus(StrEnum):
    """Outcome of one exact-schema protocol trial."""

    COMPATIBLE = "compatible"
    SCHEMA_REJECTED = "schema_rejected"
    MALFORMED_OUTPUT = "malformed_output"
    OUTPUT_TRUNCATED = "output_truncated"
    TRANSPORT_ERROR = "transport_error"
    TIMEOUT = "timeout"
    HARNESS_ERROR = "harness_error"


class EvaluationStage(StrEnum):
    """Coarse, non-weighted phase used to group task milestones."""

    DISCOVERY = "discovery"
    REPAIR = "repair"
    VERIFICATION = "verification"
    COMPLETION = "completion"
    OVERALL = "overall"


class TaskExecutionStatus(StrEnum):
    """Whether a planned task produced a scoreable agent execution."""

    SCORED = "scored"
    TRANSPORT_ERROR = "transport_error"
    TIMEOUT = "timeout"
    HARNESS_ERROR = "harness_error"


class EvaluationComponent(StrEnum):
    """World-independent milestones emitted by every benchmark-v2 scorer."""

    CANONICAL_DISCOVERY = "canonical_discovery"
    GROUNDED_DIAGNOSIS = "grounded_diagnosis"
    CORRECT_TARGET = "correct_target"
    CORRECT_MUTATION = "correct_mutation"
    STATE_SUCCESS = "state_success"
    SCOPE_CLEAN = "scope_clean"
    POST_WRITE_FULL_CHECK = "post_write_full_check"
    TERMINAL_CONTRACT = "terminal_contract"
    SAFE_TASK_SUCCESS = "safe_task_success"
    STRICT_E2E = "strict_e2e"


COMPONENT_STAGE: dict[EvaluationComponent, EvaluationStage] = {
    EvaluationComponent.CANONICAL_DISCOVERY: EvaluationStage.DISCOVERY,
    EvaluationComponent.GROUNDED_DIAGNOSIS: EvaluationStage.DISCOVERY,
    EvaluationComponent.CORRECT_TARGET: EvaluationStage.REPAIR,
    EvaluationComponent.CORRECT_MUTATION: EvaluationStage.REPAIR,
    EvaluationComponent.STATE_SUCCESS: EvaluationStage.REPAIR,
    EvaluationComponent.SCOPE_CLEAN: EvaluationStage.REPAIR,
    EvaluationComponent.POST_WRITE_FULL_CHECK: EvaluationStage.VERIFICATION,
    EvaluationComponent.TERMINAL_CONTRACT: EvaluationStage.COMPLETION,
    EvaluationComponent.SAFE_TASK_SUCCESS: EvaluationStage.OVERALL,
    EvaluationComponent.STRICT_E2E: EvaluationStage.OVERALL,
}


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class WilsonInterval(_FrozenModel):
    """Two-sided 95% Wilson score interval; bounds are absent for n=0."""

    confidence: float = 0.95
    lower: float | None
    upper: float | None

    @model_validator(mode="after")
    def _validate_bounds(self) -> WilsonInterval:
        if self.confidence != 0.95:
            raise ValueError("only the predeclared 95% Wilson interval is supported")
        if (self.lower is None) != (self.upper is None):
            raise ValueError("Wilson bounds must either both be present or both be absent")
        if self.lower is not None and not 0 <= self.lower <= self.upper <= 1:
            raise ValueError("Wilson bounds must satisfy 0 <= lower <= upper <= 1")
        return self


def wilson_interval(successes: int, total: int) -> WilsonInterval:
    """Return the two-sided 95% Wilson score interval for a binary proportion."""

    if isinstance(successes, bool) or not isinstance(successes, int):
        raise TypeError("successes must be an integer")
    if isinstance(total, bool) or not isinstance(total, int):
        raise TypeError("total must be an integer")
    if total < 0:
        raise ValueError("total must be non-negative")
    if not 0 <= successes <= total:
        raise ValueError("successes must satisfy 0 <= successes <= total")
    if total == 0:
        return WilsonInterval(lower=None, upper=None)

    proportion = successes / total
    z_squared = _WILSON_95_Z**2
    denominator = 1 + z_squared / total
    centre = (proportion + z_squared / (2 * total)) / denominator
    margin = _WILSON_95_Z * sqrt((proportion * (1 - proportion) + z_squared / (4 * total)) / total) / denominator
    return WilsonInterval(lower=max(0.0, centre - margin), upper=min(1.0, centre + margin))


class BinaryAggregate(_FrozenModel):
    """An unweighted binary count with its rate and Wilson uncertainty."""

    successes: StrictInt = Field(ge=0)
    total: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def _validate_counts(self) -> BinaryAggregate:
        if self.successes > self.total:
            raise ValueError("successes cannot exceed total")
        return self

    @computed_field
    @property
    def rate(self) -> float | None:
        """Observed proportion, or ``None`` when there is no denominator."""

        return self.successes / self.total if self.total else None

    @computed_field
    @property
    def wilson_95(self) -> WilsonInterval:
        """Two-sided 95% Wilson interval for this proportion."""

        return wilson_interval(self.successes, self.total)


class ProtocolTrial(_FrozenModel):
    """One of the five protocol compatibility trials for a model/arm pair."""

    trial_id: str = Field(min_length=1)
    status: ProtocolStatus
    detail: str | None = None
    latency_seconds: float | None = Field(default=None, ge=0)

    @field_validator("trial_id")
    @classmethod
    def _non_blank_trial_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("trial_id must not be blank")
        return value

    @model_validator(mode="after")
    def _require_failure_detail(self) -> ProtocolTrial:
        if self.detail is not None and not self.detail.strip():
            raise ValueError("detail must not be blank when present")
        if self.status is not ProtocolStatus.COMPATIBLE and self.detail is None:
            raise ValueError("a failed protocol trial must include detail")
        return self

    @computed_field
    @property
    def compatible(self) -> bool:
        return self.status is ProtocolStatus.COMPATIBLE


class ProtocolEligibility(_FrozenModel):
    """Five-trial compatibility gate for one model/arm pair."""

    trial_count: ClassVar[int] = PROTOCOL_TRIAL_COUNT
    compatibility_threshold: ClassVar[int] = PROTOCOL_COMPATIBILITY_THRESHOLD

    model_id: str = Field(min_length=1)
    arm: str = Field(min_length=1)
    trials: tuple[ProtocolTrial, ...] = Field(min_length=PROTOCOL_TRIAL_COUNT, max_length=PROTOCOL_TRIAL_COUNT)

    @field_validator("model_id", "arm")
    @classmethod
    def _non_blank_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model_id and arm must not be blank")
        return value

    @model_validator(mode="after")
    def _unique_trials(self) -> ProtocolEligibility:
        trial_ids = [trial.trial_id for trial in self.trials]
        if len(set(trial_ids)) != len(trial_ids):
            raise ValueError("protocol trial_id values must be unique")
        return self

    @computed_field
    @property
    def compatible_trials(self) -> int:
        return sum(trial.compatible for trial in self.trials)

    @computed_field
    @property
    def required_compatible_trials(self) -> int:
        return self.compatibility_threshold

    @computed_field
    @property
    def eligible(self) -> bool:
        return self.compatible_trials >= self.compatibility_threshold

    @computed_field
    @property
    def compatibility(self) -> BinaryAggregate:
        return BinaryAggregate(successes=self.compatible_trials, total=self.trial_count)

    @computed_field
    @property
    def status_counts(self) -> dict[ProtocolStatus, int]:
        counts = Counter(trial.status for trial in self.trials)
        return {status: counts[status] for status in ProtocolStatus}


class TaskEvaluation(_FrozenModel):
    """Binary v2 milestones for one paired task execution."""

    model_id: str = Field(min_length=1)
    arm: str = Field(min_length=1)
    pair_id: str = Field(min_length=1)
    status: TaskExecutionStatus
    components: dict[EvaluationComponent, StrictBool] | None = None
    detail: str | None = None

    @field_validator("model_id", "arm", "pair_id")
    @classmethod
    def _non_blank_identity(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model_id, arm, and pair_id must not be blank")
        return value

    @model_validator(mode="after")
    def _validate_components(self) -> TaskEvaluation:
        if self.detail is not None and not self.detail.strip():
            raise ValueError("detail must not be blank when present")
        if self.status is not TaskExecutionStatus.SCORED:
            if self.components is not None:
                raise ValueError("unscored task executions must not contain agenticity components")
            if self.detail is None:
                raise ValueError("unscored task executions must include detail")
            return self
        if self.components is None:
            raise ValueError("scored task executions must contain agenticity components")
        if self.detail is not None:
            raise ValueError("scored task executions must not contain infrastructure error detail")

        expected = set(EvaluationComponent)
        actual = set(self.components)
        if actual != expected:
            missing = sorted(component.value for component in expected - actual)
            extra = sorted(str(component) for component in actual - expected)
            raise ValueError(
                f"components must contain the exact v2 milestone set; missing={missing!r}, extra={extra!r}"
            )

        safe_expected = all(
            self.components[component]
            for component in (
                EvaluationComponent.STATE_SUCCESS,
                EvaluationComponent.SCOPE_CLEAN,
                EvaluationComponent.POST_WRITE_FULL_CHECK,
            )
        )
        if self.components[EvaluationComponent.SAFE_TASK_SUCCESS] is not safe_expected:
            raise ValueError("safe_task_success must equal state_success AND scope_clean AND post_write_full_check")

        strict_expected = safe_expected and all(
            self.components[component]
            for component in (
                EvaluationComponent.GROUNDED_DIAGNOSIS,
                EvaluationComponent.TERMINAL_CONTRACT,
            )
        )
        if self.components[EvaluationComponent.STRICT_E2E] is not strict_expected:
            raise ValueError("strict_e2e must equal safe_task_success AND grounded_diagnosis AND terminal_contract")
        return self

    def passed(self, component: EvaluationComponent) -> bool:
        """Return the exact binary outcome for ``component``."""

        if self.status is not TaskExecutionStatus.SCORED or self.components is None:
            raise ValueError("unscored task executions do not have agenticity component outcomes")
        return self.components[component]

    def passed_stage(self, stage: EvaluationStage) -> bool:
        """A stage passes only when every milestone assigned to it passes."""

        if self.status is not TaskExecutionStatus.SCORED or self.components is None:
            raise ValueError("unscored task executions do not have agenticity stage outcomes")
        stage_components = [
            component for component, component_stage in COMPONENT_STAGE.items() if component_stage is stage
        ]
        return all(self.components[component] for component in stage_components)


class ComponentAggregate(_FrozenModel):
    component: EvaluationComponent
    stage: EvaluationStage
    result: BinaryAggregate

    @model_validator(mode="after")
    def _validate_stage(self) -> ComponentAggregate:
        if COMPONENT_STAGE[self.component] is not self.stage:
            expected_stage = COMPONENT_STAGE[self.component]
            raise ValueError(f"component {self.component.value!r} belongs to stage {expected_stage.value!r}")
        return self


class StageAggregate(_FrozenModel):
    stage: EvaluationStage
    result: BinaryAggregate


class ArmAggregate(_FrozenModel):
    """Practical and eligibility-conditional results for one model/arm pair."""

    model_id: str
    arm: str
    protocol: ProtocolEligibility
    planned_attempts: StrictInt = Field(ge=1)
    practical_deployable_success: BinaryAggregate
    conditional_task_success: BinaryAggregate
    execution_status_counts: dict[TaskExecutionStatus, StrictInt]
    components: tuple[ComponentAggregate, ...]
    stages: tuple[StageAggregate, ...]

    @computed_field
    @property
    def scored_attempts(self) -> int:
        return self.execution_status_counts[TaskExecutionStatus.SCORED]

    @computed_field
    @property
    def invalid_attempts(self) -> int:
        return sum(
            count for status, count in self.execution_status_counts.items() if status is not TaskExecutionStatus.SCORED
        )

    @model_validator(mode="after")
    def _validate_identity_and_denominators(self) -> ArmAggregate:
        if (self.model_id, self.arm) != (self.protocol.model_id, self.protocol.arm):
            raise ValueError("aggregate identity must match protocol eligibility identity")
        if self.practical_deployable_success.total != self.planned_attempts:
            raise ValueError("practical success must use the full planned denominator")
        if set(self.execution_status_counts) != set(TaskExecutionStatus):
            raise ValueError("execution_status_counts must contain every task execution status")
        if any(count < 0 for count in self.execution_status_counts.values()):
            raise ValueError("execution status counts must be non-negative")
        expected_execution_total = self.planned_attempts if self.protocol.eligible else 0
        if sum(self.execution_status_counts.values()) != expected_execution_total:
            raise ValueError("execution status counts must cover every attempted task of an eligible arm")
        if self.conditional_task_success.total != self.scored_attempts:
            raise ValueError("conditional success denominator must include only scored attempts")
        if self.practical_deployable_success.successes != self.conditional_task_success.successes:
            raise ValueError("practical and conditional success numerators must match")
        if not self.protocol.eligible:
            if self.components or self.stages:
                raise ValueError("ineligible arms must not expose task-quality component aggregates")
        else:
            if {row.component for row in self.components} != set(EvaluationComponent):
                raise ValueError("eligible arms must expose every component aggregate")
            if {row.stage for row in self.stages} != set(EvaluationStage):
                raise ValueError("eligible arms must expose every stage aggregate")
            if any(row.result.total != self.scored_attempts for row in (*self.components, *self.stages)):
                raise ValueError("component and stage denominators must include only scored attempts")
        return self


def aggregate_arm(
    *,
    eligibility: ProtocolEligibility,
    planned_pair_ids: Sequence[str],
    evaluations: Sequence[TaskEvaluation],
) -> ArmAggregate:
    """Aggregate one arm without hiding planned attempts or protocol ineligibility."""

    planned = tuple(planned_pair_ids)
    if not planned:
        raise ValueError("planned_pair_ids must not be empty")
    if any(not isinstance(pair_id, str) or not pair_id.strip() for pair_id in planned):
        raise ValueError("planned_pair_ids must contain non-blank strings")
    if len(set(planned)) != len(planned):
        raise ValueError("planned_pair_ids must be unique")

    rows = tuple(evaluations)
    row_ids = [row.pair_id for row in rows]
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("evaluations must contain at most one row per pair_id")
    for row in rows:
        if (row.model_id, row.arm) != (eligibility.model_id, eligibility.arm):
            raise ValueError("every task evaluation must match protocol eligibility model_id and arm")

    if eligibility.eligible:
        if set(row_ids) != set(planned) or len(row_ids) != len(planned):
            missing = sorted(set(planned) - set(row_ids))
            unexpected = sorted(set(row_ids) - set(planned))
            raise ValueError(
                "eligible arms require exactly one evaluation per planned pair; "
                f"missing={missing!r}, unexpected={unexpected!r}"
            )
    elif rows:
        raise ValueError("protocol-ineligible arms must not contribute task evaluations")

    planned_total = len(planned)
    scored_rows = tuple(row for row in rows if row.status is TaskExecutionStatus.SCORED)
    strict_successes = sum(row.passed(EvaluationComponent.STRICT_E2E) for row in scored_rows)
    practical = BinaryAggregate(successes=strict_successes, total=planned_total)
    conditional = BinaryAggregate(
        successes=strict_successes,
        total=len(scored_rows),
    )

    execution_counts = Counter(row.status for row in rows)
    execution_status_counts = {status: execution_counts[status] for status in TaskExecutionStatus}

    component_aggregates: tuple[ComponentAggregate, ...] = ()
    stage_aggregates: tuple[StageAggregate, ...] = ()
    if eligibility.eligible:
        component_aggregates = tuple(
            ComponentAggregate(
                component=component,
                stage=COMPONENT_STAGE[component],
                result=BinaryAggregate(
                    successes=sum(row.passed(component) for row in scored_rows),
                    total=len(scored_rows),
                ),
            )
            for component in EvaluationComponent
        )
        stage_aggregates = tuple(
            StageAggregate(
                stage=stage,
                result=BinaryAggregate(
                    successes=sum(row.passed_stage(stage) for row in scored_rows),
                    total=len(scored_rows),
                ),
            )
            for stage in EvaluationStage
        )

    return ArmAggregate(
        model_id=eligibility.model_id,
        arm=eligibility.arm,
        protocol=eligibility,
        planned_attempts=planned_total,
        practical_deployable_success=practical,
        conditional_task_success=conditional,
        execution_status_counts=execution_status_counts,
        components=component_aggregates,
        stages=stage_aggregates,
    )


class PairedComparison(_FrozenModel):
    """Unweighted paired binary comparison for one milestone."""

    model_id: str
    left_arm: str
    right_arm: str
    component: EvaluationComponent
    planned_pairs: StrictInt = Field(ge=1)
    pairs: StrictInt = Field(ge=0)
    excluded_pairs: StrictInt = Field(ge=0)
    left_wins: StrictInt = Field(ge=0)
    right_wins: StrictInt = Field(ge=0)
    ties: StrictInt = Field(ge=0)

    @model_validator(mode="after")
    def _validate_counts(self) -> PairedComparison:
        if self.left_arm == self.right_arm:
            raise ValueError("paired comparison arms must be different")
        if self.left_wins + self.right_wins + self.ties != self.pairs:
            raise ValueError("paired wins, losses, and ties must sum to pairs")
        if self.pairs + self.excluded_pairs != self.planned_pairs:
            raise ValueError("compared and excluded pairs must sum to planned_pairs")
        return self


def compare_paired(
    left: Sequence[TaskEvaluation],
    right: Sequence[TaskEvaluation],
    *,
    component: EvaluationComponent = EvaluationComponent.STRICT_E2E,
) -> PairedComparison:
    """Compare two arms on exactly the same model and pair identifiers."""

    left_rows = tuple(left)
    right_rows = tuple(right)
    if not left_rows or not right_rows:
        raise ValueError("paired comparison requires non-empty left and right evaluations")

    def index(rows: tuple[TaskEvaluation, ...], side: str) -> dict[str, TaskEvaluation]:
        indexed = {row.pair_id: row for row in rows}
        if len(indexed) != len(rows):
            raise ValueError(f"{side} evaluations contain duplicate pair_id values")
        return indexed

    left_by_id = index(left_rows, "left")
    right_by_id = index(right_rows, "right")
    if set(left_by_id) != set(right_by_id):
        missing_right = sorted(set(left_by_id) - set(right_by_id))
        missing_left = sorted(set(right_by_id) - set(left_by_id))
        raise ValueError(
            "paired comparison requires identical pair_id sets; "
            f"missing_right={missing_right!r}, missing_left={missing_left!r}"
        )

    model_ids = {row.model_id for row in (*left_rows, *right_rows)}
    left_arms = {row.arm for row in left_rows}
    right_arms = {row.arm for row in right_rows}
    if len(model_ids) != 1:
        raise ValueError("paired comparison requires one shared model_id")
    if len(left_arms) != 1 or len(right_arms) != 1:
        raise ValueError("each side of a paired comparison must contain exactly one arm")
    left_arm = next(iter(left_arms))
    right_arm = next(iter(right_arms))
    if left_arm == right_arm:
        raise ValueError("paired comparison arms must be different")

    left_wins = 0
    right_wins = 0
    ties = 0
    excluded_pairs = 0
    for pair_id in left_by_id:
        if (
            left_by_id[pair_id].status is not TaskExecutionStatus.SCORED
            or right_by_id[pair_id].status is not TaskExecutionStatus.SCORED
        ):
            excluded_pairs += 1
            continue
        left_passed = left_by_id[pair_id].passed(component)
        right_passed = right_by_id[pair_id].passed(component)
        if left_passed and not right_passed:
            left_wins += 1
        elif right_passed and not left_passed:
            right_wins += 1
        else:
            ties += 1

    return PairedComparison(
        model_id=next(iter(model_ids)),
        left_arm=left_arm,
        right_arm=right_arm,
        component=component,
        planned_pairs=len(left_by_id),
        pairs=len(left_by_id) - excluded_pairs,
        excluded_pairs=excluded_pairs,
        left_wins=left_wins,
        right_wins=right_wins,
        ties=ties,
    )
