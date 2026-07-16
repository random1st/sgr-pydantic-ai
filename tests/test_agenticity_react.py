from __future__ import annotations

import json

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers.openai import OpenAIProvider

from pydantic_sgr.agenticity_react import AGENTIC_INSTRUCTIONS, run_agenticity_tool_agent
from pydantic_sgr.agenticity_world import IncidentWorld


def _tool_call(name: str, arguments: dict[str, object], call_id: str) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name=name, args=arguments, tool_call_id=call_id)])


@pytest.mark.parametrize("disable_reasoning", [False, True])
async def test_conventional_tool_agent_exposes_exact_tools_settings_and_structured_errors(
    disable_reasoning: bool,
) -> None:
    world = IncidentWorld("port_drift")
    model_calls = 0

    def model_function(messages, info):
        nonlocal model_calls
        model_calls += 1
        parameters = info.model_request_parameters
        assert {tool.name for tool in parameters.function_tools} == {
            "list_files",
            "read_file",
            "search_files",
            "run_check",
            "replace_text",
        }
        assert parameters.thinking is None
        assert info.instructions == AGENTIC_INSTRUCTIONS
        expected_settings = {
            "temperature": 0,
            "max_tokens": 1024,
            "parallel_tool_calls": False,
            "seed": 7,
        }
        if disable_reasoning:
            expected_settings["openai_reasoning_effort"] = "none"
        assert info.model_settings == expected_settings
        if model_calls == 1:
            return _tool_call("read_file", {"path": "missing.txt"}, "read-missing")

        tool_returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        assert len(tool_returns) == 1
        assert json.loads(tool_returns[0].content) == {
            "path": "missing.txt",
            "status": "error",
            "type": "not_found",
        }
        return ModelResponse(parts=[TextPart(world.case.expected_answer)])

    model = FunctionModel(
        model_function,
        profile=ModelProfile(supports_thinking=True),
    )
    result = await run_agenticity_tool_agent(
        model=model,
        prompt=world.case.prompt,
        world=world,
        disable_reasoning=disable_reasoning,
    )

    assert result.answer == world.case.expected_answer
    assert result.requests == 2
    assert result.tool_attempts == 1
    assert result.usage["requests"] == 2
    assert result.usage["tool_calls"] == 1
    assert len(result.calls) == 1
    assert json.loads(result.calls[0].result)["type"] == "not_found"


async def test_conventional_tool_agent_sends_reasoning_off_on_openai_wire() -> None:
    world = IncidentWorld("port_drift")
    request_bodies: list[dict[str, object]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        request_bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "fixture-response",
                "object": "chat.completion",
                "created": 0,
                "model": "fixture-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": world.case.expected_answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    openai_client = AsyncOpenAI(
        base_url="http://fixture.test/v1",
        api_key="fixture",
        http_client=http_client,
        max_retries=0,
    )
    model = OpenAIChatModel(
        "fixture-model",
        provider=OpenAIProvider(openai_client=openai_client),
    )
    try:
        result = await run_agenticity_tool_agent(
            model=model,
            prompt=world.case.prompt,
            world=world,
            disable_reasoning=True,
        )
    finally:
        await openai_client.close()
        await http_client.aclose()

    assert result.answer == world.case.expected_answer
    assert len(request_bodies) == 1
    assert request_bodies[0]["reasoning_effort"] == "none"


async def test_conventional_tool_agent_enforces_default_request_and_tool_limits() -> None:
    world = IncidentWorld("port_drift")
    model_calls = 0

    def model_function(messages, info):
        nonlocal model_calls
        model_calls += 1
        return _tool_call("read_file", {"path": "missing.txt"}, f"read-{model_calls}")

    with pytest.raises(UsageLimitExceeded):
        await run_agenticity_tool_agent(
            model=FunctionModel(model_function),
            prompt=world.case.prompt,
            world=world,
        )

    assert model_calls == 10
    assert len(world.calls) == 9
    assert all(json.loads(call.result)["type"] == "not_found" for call in world.calls)
