from __future__ import annotations

import threading

import pytest
from pydantic import BaseModel, ValidationError

from pydantic_sgr.models import ToolSpec
from pydantic_sgr.schema import FinishAction, build_next_step_schema


class SearchInput(BaseModel):
    query: str


class AddInput(BaseModel):
    left: int
    right: int


def _search(value: SearchInput) -> str:
    return value.query.upper()


async def _add(value: AddInput) -> int:
    return value.left + value.right


def test_dynamic_next_step_has_one_discriminated_typed_action() -> None:
    schema = build_next_step_schema(
        [
            ToolSpec("search", "Search an evidence source.", SearchInput, _search),
            ToolSpec("add", "Add two integers.", AddInput, _add),
        ],
        max_remaining_steps=5,
    )

    step = schema.adapter.validate_python(
        {
            "decision": "Find direct evidence.",
            "evidence": ["The question requires a source."],
            "remaining_steps": 2,
            "action": {"kind": "search", "arguments": {"query": "pydantic"}},
        }
    )

    assert step.action.kind == "search"
    assert isinstance(step.action.arguments, SearchInput)
    assert step.action.arguments.query == "pydantic"
    action_schema = schema.json_schema["properties"]["action"]
    assert action_schema["discriminator"]["propertyName"] == "kind"
    assert set(schema.action_models) == {"finish", "search", "add"}


def test_finish_is_built_in_and_invalid_or_multiple_actions_are_rejected() -> None:
    schema = build_next_step_schema(
        [ToolSpec("search", "Search an evidence source.", SearchInput, _search)],
        max_remaining_steps=3,
    )
    common = {
        "decision": "Enough evidence is available.",
        "evidence": ["The observation contains the answer."],
        "remaining_steps": 0,
    }

    finished = schema.adapter.validate_python({**common, "action": {"kind": "finish", "answer": "42"}})
    assert isinstance(finished.action, FinishAction)
    assert finished.action.answer == "42"

    with pytest.raises(ValidationError):
        schema.adapter.validate_python(
            {
                **common,
                "action": {"kind": "unknown", "answer": "42"},
            }
        )

    with pytest.raises(ValidationError):
        schema.adapter.validate_python(
            {
                **common,
                "action": {"kind": "finish", "answer": "42"},
                "second_action": {"kind": "search", "arguments": {"query": "x"}},
            }
        )


@pytest.mark.asyncio
async def test_tool_spec_validates_input_and_supports_sync_and_async_handlers() -> None:
    sync_tool = ToolSpec("search", "Search an evidence source.", SearchInput, _search)
    async_tool = ToolSpec("add", "Add two integers.", AddInput, _add)

    assert await sync_tool.invoke({"query": "typed"}) == "TYPED"
    assert await async_tool.invoke({"left": 20, "right": 22}) == 42

    with pytest.raises(ValidationError):
        await async_tool.invoke({"left": "not-an-int", "right": 1})


@pytest.mark.asyncio
async def test_sync_tool_handler_runs_off_the_event_loop_thread() -> None:
    event_loop_thread = threading.current_thread()

    def thread_name(value: SearchInput) -> str:
        assert threading.current_thread() is not event_loop_thread
        return value.query

    tool = ToolSpec("thread_name", "Report the worker thread.", SearchInput, thread_name)

    assert await tool.invoke({"query": "ok"}) == "ok"


def test_tool_names_are_unique_and_finish_is_reserved() -> None:
    tool = ToolSpec("search", "Search an evidence source.", SearchInput, _search)

    with pytest.raises(ValueError, match="unique"):
        build_next_step_schema([tool, tool], max_remaining_steps=2)

    with pytest.raises(ValueError, match="reserved"):
        ToolSpec("finish", "Collision.", SearchInput, _search)
