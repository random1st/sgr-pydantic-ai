from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, ValidationError
from pydantic_ai.messages import ModelResponse, TextPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.profiles import ModelProfile

from pydantic_sgr import ProtocolMode, PydanticReActAgent, RunResult, RunStatus, ToolSpec


class LookupInput(BaseModel):
    key: str


def _response(payload: dict[str, object]) -> ModelResponse:
    return ModelResponse(parts=[TextPart(json.dumps(payload))])


def _lookup_step() -> dict[str, object]:
    return {
        "reason": "The requested value has not been observed yet.",
        "action": {"kind": "lookup", "arguments": {"key": "answer"}},
    }


def _finish_step(answer: str = "42") -> dict[str, object]:
    return {
        "reason": "The lookup observation supports the final answer.",
        "action": {"kind": "finish", "answer": answer},
    }


def test_react_schema_contains_only_public_reason_and_one_typed_action() -> None:
    agent = PydanticReActAgent(
        FunctionModel(lambda messages, info: _response(_finish_step())),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lambda value: value.key)],
    )

    json_schema = agent.next_step_schema.json_schema
    assert set(json_schema["properties"]) == {"reason", "action"}
    assert set(json_schema["required"]) == {"reason", "action"}
    assert json_schema["additionalProperties"] is False
    step = agent.next_step_schema.adapter.validate_python(_lookup_step())
    assert step.reason == "The requested value has not been observed yet."
    assert isinstance(step.action.arguments, LookupInput)

    with pytest.raises(ValidationError):
        agent.next_step_schema.adapter.validate_python(
            {
                **_lookup_step(),
                "evidence": ["This field belongs to SGR, not ReAct."],
            }
        )


async def test_react_native_mode_reuses_bounded_loop_and_run_result() -> None:
    model_calls = 0
    handler_inputs: list[LookupInput] = []
    tool_role_was_observed = False

    def model_function(messages, info):
        nonlocal model_calls, tool_role_was_observed
        model_calls += 1
        if model_calls == 1:
            return _response(_lookup_step())
        tool_role_was_observed = any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        return _response(_finish_step("native-ok"))

    def lookup(value: LookupInput) -> dict[str, str]:
        handler_inputs.append(value)
        return {"value": value.key}

    agent = PydanticReActAgent(
        FunctionModel(model_function),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lookup)],
        mode=ProtocolMode.NATIVE,
        max_iterations=3,
        max_tool_calls=1,
    )

    result = await agent.run("Look up the answer and finish.")

    assert isinstance(result, RunResult)
    assert result.status is RunStatus.FINISHED
    assert result.answer == "native-ok"
    assert result.requested_mode is ProtocolMode.NATIVE
    assert result.effective_mode is ProtocolMode.NATIVE
    assert result.tool_calls == 1
    assert handler_inputs == [LookupInput(key="answer")]
    assert tool_role_was_observed is True
    assert [step.decision for step in result.trace] == [
        "The requested value has not been observed yet.",
        "The lookup observation supports the final answer.",
    ]
    assert [step.evidence for step in result.trace] == [[], []]
    assert [step.remaining_steps for step in result.trace] == [2, 0]


async def test_react_text_mode_uses_plain_json_without_function_tools() -> None:
    model_calls = 0

    def model_function(messages, info):
        nonlocal model_calls
        parameters = info.model_request_parameters
        assert parameters.output_mode == "text"
        assert parameters.output_object is None
        assert parameters.function_tools == []
        assert parameters.output_tools == []
        model_calls += 1
        return _response(_lookup_step() if model_calls == 1 else _finish_step("text-ok"))

    agent = PydanticReActAgent(
        FunctionModel(model_function),
        [
            ToolSpec(
                "lookup",
                "Look up a key.",
                LookupInput,
                lambda value: {"value": value.key},
                trusted_output=True,
            )
        ],
        mode=ProtocolMode.TEXT,
        max_iterations=2,
        max_tool_calls=1,
    )

    result = await agent.run("Use plain JSON.")

    assert result.status is RunStatus.FINISHED
    assert result.answer == "text-ok"
    assert result.effective_mode is ProtocolMode.TEXT
    assert result.tool_calls == 1
    assert model_calls == 2


async def test_react_auto_falls_back_only_on_native_protocol_failure() -> None:
    model = FunctionModel(
        lambda messages, info: _response(_finish_step("fallback-ok")),
        profile=ModelProfile(supports_json_schema_output=False),
    )
    agent = PydanticReActAgent(model, mode=ProtocolMode.AUTO, max_iterations=1)

    result = await agent.run("Exercise auto mode.")

    assert result.status is RunStatus.FINISHED
    assert result.answer == "fallback-ok"
    assert result.requested_mode is ProtocolMode.AUTO
    assert result.effective_mode is ProtocolMode.TEXT
    assert "Native structured output is not supported" in (result.fallback_reason or "")


async def test_react_tool_call_limit_prevents_handler_execution() -> None:
    handler_calls = 0

    def lookup(value: LookupInput) -> str:
        nonlocal handler_calls
        handler_calls += 1
        return value.key

    agent = PydanticReActAgent(
        FunctionModel(lambda messages, info: _response(_lookup_step())),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lookup)],
        mode=ProtocolMode.NATIVE,
        max_iterations=1,
        max_tool_calls=0,
    )

    result = await agent.run("Do not execute tools.")

    assert result.status is RunStatus.MAX_TOOL_CALLS
    assert result.tool_calls == 0
    assert result.trace[0].executed is False
    assert handler_calls == 0
