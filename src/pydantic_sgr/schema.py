"""Dynamic Pydantic schemas used by one SGR transition."""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, create_model

from .models import ToolSpec


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FinishAction(_StrictModel):
    """Return the final answer and stop the SGR loop."""

    kind: Literal["finish"]
    answer: Annotated[str, Field(min_length=1, description="Final answer returned to the caller.")]


@dataclass(frozen=True, slots=True)
class NextStepSchema:
    """A generated transition model plus adapters and action lookup metadata."""

    model: type[BaseModel]
    adapter: TypeAdapter[BaseModel]
    action_models: Mapping[str, type[BaseModel]]

    @property
    def json_schema(self) -> dict[str, Any]:
        return self.adapter.json_schema()


def _model_stem(tool_name: str) -> str:
    words = [word for word in re.split(r"[^A-Za-z0-9]+", tool_name) if word]
    stem = "".join(word[:1].upper() + word[1:] for word in words)
    return stem or "Tool"


def _build_action_models(tools: Sequence[ToolSpec[Any]]) -> dict[str, type[BaseModel]]:
    names = [tool.name for tool in tools]
    duplicate_names = sorted({name for name in names if names.count(name) > 1})
    if duplicate_names:
        raise ValueError(f"Tool names must be unique, duplicates: {duplicate_names!r}.")

    action_models: dict[str, type[BaseModel]] = {"finish": FinishAction}
    for index, tool in enumerate(tools, start=1):
        action_model = create_model(
            f"{_model_stem(tool.name)}Action{index}",
            __base__=_StrictModel,
            __doc__=tool.description,
            __module__=__name__,
            kind=(Literal[tool.name], Field(description=f"Select the {tool.name!r} action.")),
            arguments=(tool.input_model, Field(description=tool.description)),
        )
        action_models[tool.name] = action_model
    return action_models


def _action_annotation(action_models: Mapping[str, type[BaseModel]]) -> Any:
    action_types = tuple(action_models.values())
    if len(action_types) == 1:
        return action_types[0]
    action_union = reduce(operator.or_, action_types)
    return Annotated[action_union, Field(discriminator="kind")]


def build_next_step_schema(
    tools: Sequence[ToolSpec[Any]],
    *,
    max_remaining_steps: int,
) -> NextStepSchema:
    """Build a strict NextStep with one discriminated action per tool plus ``finish``."""

    if max_remaining_steps < 0:
        raise ValueError("max_remaining_steps must be non-negative.")

    action_models = _build_action_models(tools)
    action_annotation = _action_annotation(action_models)

    evidence_item = Annotated[
        str,
        Field(
            min_length=1,
            max_length=300,
            description="One short fact from the question or a prior observation.",
        ),
    ]
    next_step_model = create_model(
        "NextStep",
        __base__=_StrictModel,
        __doc__="One bounded, auditable schema-guided transition.",
        __module__=__name__,
        decision=(
            Annotated[
                str,
                Field(
                    min_length=1,
                    max_length=500,
                    description="Concise decision summary; do not emit private chain-of-thought.",
                ),
            ],
            ...,
        ),
        evidence=(
            Annotated[
                list[evidence_item],
                Field(
                    min_length=1,
                    max_length=4,
                    description="Short evidence supporting this transition.",
                ),
            ],
            ...,
        ),
        remaining_steps=(
            Annotated[
                int,
                Field(
                    ge=0,
                    le=max_remaining_steps,
                    description="Estimated number of further transitions after this one.",
                ),
            ],
            ...,
        ),
        action=(action_annotation, Field(description="Exactly one next action.")),
    )

    return NextStepSchema(
        model=next_step_model,
        adapter=TypeAdapter(next_step_model),
        action_models=MappingProxyType(action_models),
    )


def build_react_step_schema(tools: Sequence[ToolSpec[Any]]) -> NextStepSchema:
    """Build a strict public-reason/action transition with exactly one action."""

    action_models = _build_action_models(tools)
    action_annotation = _action_annotation(action_models)
    react_step_model = create_model(
        "ReActStep",
        __base__=_StrictModel,
        __doc__="One bounded ReAct transition with a public, auditable reason.",
        __module__=__name__,
        reason=(
            Annotated[
                str,
                Field(
                    min_length=1,
                    max_length=300,
                    description=(
                        "One concise, auditable reason for this action; do not emit private chain-of-thought."
                    ),
                ),
            ],
            ...,
        ),
        action=(action_annotation, Field(description="Exactly one next action.")),
    )

    return NextStepSchema(
        model=react_step_model,
        adapter=TypeAdapter(react_step_model),
        action_models=MappingProxyType(action_models),
    )
