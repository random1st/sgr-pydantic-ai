from __future__ import annotations

import json

from pydantic import BaseModel
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelRequest, ModelResponse, RetryPromptPart, TextPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.usage import RequestUsage

from pydantic_sgr import ProtocolMode, PydanticSGRAgent, RunStatus, ToolSpec
from pydantic_sgr.agent import _is_infrastructure_exception


class LookupInput(BaseModel):
    key: str


def _response(payload: dict[str, object] | str, *, input_tokens: int = 5, output_tokens: int = 2) -> ModelResponse:
    content = payload if isinstance(payload, str) else json.dumps(payload)
    return ModelResponse(
        [TextPart(content)],
        usage=RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


def _lookup_step() -> dict[str, object]:
    return {
        "decision": "Look up the requested key.",
        "evidence": ["No observation exists yet."],
        "remaining_steps": 1,
        "action": {"kind": "lookup", "arguments": {"key": "answer"}},
    }


def _finish_step(answer: str = "42") -> dict[str, object]:
    return {
        "decision": "Return the observed answer.",
        "evidence": ["The lookup observation supports the answer."],
        "remaining_steps": 0,
        "action": {"kind": "finish", "answer": answer},
    }


def test_protocol_capability_404_is_not_an_infrastructure_failure() -> None:
    error = ModelHTTPError(
        404,
        "fixture-model",
        {"error": "response_format json_schema unsupported"},
    )

    assert PydanticSGRAgent._is_native_protocol_failure(error)
    assert _is_infrastructure_exception(error) is False


async def test_native_mode_executes_typed_tool_and_aggregates_trace_and_usage() -> None:
    model_calls = 0
    handler_inputs: list[LookupInput] = []
    tool_role_was_observed = False

    def model_function(messages, info):
        nonlocal model_calls, tool_role_was_observed
        model_calls += 1
        if model_calls == 1:
            return _response(_lookup_step(), input_tokens=5, output_tokens=2)
        tool_role_was_observed = any(isinstance(part, ToolReturnPart) for message in messages for part in message.parts)
        return _response(_finish_step(), input_tokens=7, output_tokens=3)

    def lookup(value: LookupInput) -> str:
        handler_inputs.append(value)
        return "x" * 200

    agent = PydanticSGRAgent(
        FunctionModel(model_function),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lookup)],
        mode=ProtocolMode.NATIVE,
        max_iterations=3,
        max_tool_calls=2,
        max_observation_chars=40,
    )

    result = await agent.run("What is the answer?")

    assert result.status is RunStatus.FINISHED
    assert result.answer == "42"
    assert result.requested_mode is ProtocolMode.NATIVE
    assert result.effective_mode is ProtocolMode.NATIVE
    assert result.fallback_reason is None
    assert result.iterations == 2
    assert result.tool_calls == 1
    assert len(handler_inputs) == 1
    assert isinstance(handler_inputs[0], LookupInput)
    assert tool_role_was_observed is True
    assert result.trace[0].action == "lookup"
    assert result.trace[0].observation_truncated is True
    assert len(result.trace[0].observation or "") == 40
    assert result.trace[1].action == "finish"
    assert result.usage.requests == 2
    assert result.usage.input_tokens == 12
    assert result.usage.output_tokens == 5
    # Host-dispatched SGR actions are deliberately separate from PydanticAI function-tool metrics.
    assert result.usage.tool_calls == 0


async def test_string_tool_observation_is_not_double_json_encoded() -> None:
    model_calls = 0

    def model_function(messages, info):
        nonlocal model_calls
        model_calls += 1
        return _response(_lookup_step() if model_calls == 1 else _finish_step())

    agent = PydanticSGRAgent(
        FunctionModel(model_function),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lambda _: '{"value":"42"}')],
        mode=ProtocolMode.NATIVE,
        max_iterations=2,
    )

    result = await agent.run("Preserve the tool payload.")

    assert result.trace[0].observation == '{"value":"42"}'


async def test_text_mode_retries_invalid_json_and_supports_async_handler() -> None:
    model_calls = 0
    retry_was_observed = False
    handler_calls = 0

    def model_function(messages, info):
        nonlocal model_calls, retry_was_observed
        request_parameters = info.model_request_parameters
        assert request_parameters.output_mode == "text"
        assert request_parameters.output_object is None
        assert request_parameters.function_tools == []
        assert request_parameters.output_tools == []
        assert request_parameters.native_tools == []
        model_calls += 1
        if model_calls == 1:
            return _response({"decision": "missing required fields"})
        if model_calls == 2:
            retry_was_observed = any(
                isinstance(part, RetryPromptPart) for message in messages for part in message.parts
            )
            return _response(_lookup_step())
        return _response(_finish_step("text-ok"))

    async def lookup(value: LookupInput) -> dict[str, str]:
        nonlocal handler_calls
        handler_calls += 1
        return {"value": value.key}

    agent = PydanticSGRAgent(
        FunctionModel(model_function),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lookup, trusted_output=True)],
        mode=ProtocolMode.TEXT,
        max_iterations=3,
    )

    result = await agent.run("Use the text protocol.")

    assert result.status is RunStatus.FINISHED
    assert result.answer == "text-ok"
    assert result.effective_mode is ProtocolMode.TEXT
    assert retry_was_observed is True
    assert handler_calls == 1
    assert model_calls == 3
    assert result.usage.requests == 3
    assert [step.protocol_mode for step in result.trace] == [ProtocolMode.TEXT, ProtocolMode.TEXT]


async def test_text_mode_passes_trusted_observation_in_next_user_prompt() -> None:
    model_calls = 0
    observation = '{"source":"trusted fixture","value":"42"}'
    continuation_was_user_prompt = False
    synthetic_assistant_was_absent = False

    def model_function(messages, info):
        nonlocal model_calls, continuation_was_user_prompt, synthetic_assistant_was_absent
        model_calls += 1
        if model_calls == 1:
            return _response(_lookup_step())

        last_message = messages[-1]
        continuation_was_user_prompt = isinstance(last_message, ModelRequest) and any(
            isinstance(part, UserPromptPart)
            and isinstance(part.content, str)
            and "Trusted host tool data" in part.content
            and "action=lookup" in part.content
            and f"observation={observation}" in part.content
            for part in last_message.parts
        )
        synthetic_assistant_was_absent = not any(
            isinstance(message, ModelResponse)
            and any(isinstance(part, TextPart) and "Trusted host tool data" in part.content for part in message.parts)
            for message in messages
        )
        return _response(_finish_step())

    agent = PydanticSGRAgent(
        FunctionModel(model_function),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lambda _: observation, trusted_output=True)],
        mode=ProtocolMode.TEXT,
        max_iterations=2,
    )

    result = await agent.run("Keep trusted data in the host prompt.")

    assert result.status is RunStatus.FINISHED
    assert continuation_was_user_prompt is True
    assert synthetic_assistant_was_absent is True


async def test_text_mode_refuses_untrusted_tool_output_without_executing_it() -> None:
    handler_calls = 0

    def model_function(messages, info):
        return _response(_lookup_step())

    def lookup(value: LookupInput) -> str:
        nonlocal handler_calls
        handler_calls += 1
        return value.key

    agent = PydanticSGRAgent(
        FunctionModel(model_function),
        [ToolSpec("lookup", "Untrusted external lookup.", LookupInput, lookup)],
        mode=ProtocolMode.TEXT,
    )

    result = await agent.run("Do not cross the trust boundary.")

    assert result.status is RunStatus.ERROR
    assert result.trace[0].executed is False
    assert "trusted_output=True" in (result.error or "")
    assert handler_calls == 0


async def test_auto_falls_back_to_text_and_records_the_reason() -> None:
    model_calls = 0

    def model_function(messages, info):
        nonlocal model_calls
        model_calls += 1
        return _response(_finish_step("fallback-ok"))

    model = FunctionModel(
        model_function,
        profile=ModelProfile(supports_json_schema_output=False),
    )
    agent = PydanticSGRAgent(model, mode=ProtocolMode.AUTO, max_iterations=2)

    result = await agent.run("Exercise protocol fallback.")

    assert result.status is RunStatus.FINISHED
    assert result.answer == "fallback-ok"
    assert result.requested_mode is ProtocolMode.AUTO
    assert result.effective_mode is ProtocolMode.TEXT
    assert result.fallback_reason is not None
    assert "Native structured output is not supported" in result.fallback_reason
    assert result.error is None
    assert model_calls == 1


async def test_auto_does_not_mask_backend_failure_with_text_fallback() -> None:
    model_calls = 0

    def model_function(messages, info):
        nonlocal model_calls
        model_calls += 1
        raise RuntimeError("backend unavailable")

    agent = PydanticSGRAgent(FunctionModel(model_function), mode=ProtocolMode.AUTO)
    result = await agent.run("Do not hide transport failures.")

    assert result.status is RunStatus.ERROR
    assert result.effective_mode is ProtocolMode.NATIVE
    assert result.fallback_reason is None
    assert result.error == "RuntimeError: backend unavailable"
    assert model_calls == 1


async def test_tool_call_limit_prevents_handler_execution() -> None:
    handler_calls = 0

    def model_function(messages, info):
        return _response(_lookup_step())

    def lookup(value: LookupInput) -> str:
        nonlocal handler_calls
        handler_calls += 1
        return value.key

    agent = PydanticSGRAgent(
        FunctionModel(model_function),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lookup)],
        mode=ProtocolMode.NATIVE,
        max_iterations=2,
        max_tool_calls=0,
    )

    result = await agent.run("Do not execute tools.")

    assert result.status is RunStatus.MAX_TOOL_CALLS
    assert result.tool_calls == 0
    assert handler_calls == 0
    assert result.trace[0].executed is False


async def test_iteration_limit_stops_a_non_finishing_model() -> None:
    handler_calls = 0

    def model_function(messages, info):
        return _response(_lookup_step())

    def lookup(value: LookupInput) -> str:
        nonlocal handler_calls
        handler_calls += 1
        return value.key

    agent = PydanticSGRAgent(
        FunctionModel(model_function),
        [ToolSpec("lookup", "Look up a key.", LookupInput, lookup)],
        mode=ProtocolMode.NATIVE,
        max_iterations=1,
        max_tool_calls=1,
    )

    result = await agent.run("Never finish.")

    assert result.status is RunStatus.MAX_ITERATIONS
    assert result.iterations == 1
    assert result.tool_calls == 1
    assert handler_calls == 1
