from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError, AsyncOpenAI
from pydantic import ValidationError

pytest.importorskip("sgr_agent_core")

from sgr_agent_core.agent_config import GlobalConfig
from sgr_agent_core.base_tool import SystemBaseTool
from sgr_agent_core.next_step_tool import NextStepToolsBuilder

from pydantic_sgr import agenticity_upstream as upstream
from pydantic_sgr.agenticity_react import AGENTIC_INSTRUCTIONS
from pydantic_sgr.agenticity_world import IncidentWorld

UPSTREAM_TOOL_CLASSES = (
    upstream.ListFilesTool,
    upstream.ReadFileTool,
    upstream.SearchFilesTool,
    upstream.RunCheckTool,
    upstream.ReplaceTextTool,
    upstream.FinishTool,
)
VALID_TOOL_ARGUMENTS = {
    "list_files": {"path": "."},
    "read_file": {"path": "config/app.toml"},
    "search_files": {"query": "8080", "path": "."},
    "run_check": {"suite": "all"},
    "replace_text": {"path": "a", "expected": "x", "replacement": "y"},
    "finish": {"answer": "RESOLVED:fixture"},
}


@pytest.mark.parametrize("tool_class", UPSTREAM_TOOL_CLASSES, ids=lambda tool: tool.tool_name)
def test_upstream_tool_models_reject_extra_arguments(tool_class) -> None:
    arguments = {**VALID_TOOL_ARGUMENTS[tool_class.tool_name], "garbage": "must fail"}

    with pytest.raises(ValidationError, match="extra_forbidden"):
        tool_class.model_validate(arguments)

    assert tool_class.model_json_schema()["additionalProperties"] is False


def test_upstream_wire_schema_is_strict_and_snapshot_exposes_actual_tool_order() -> None:
    schema_model = NextStepToolsBuilder.build_NextStepTools(
        list(UPSTREAM_TOOL_CLASSES),
        base_reasoning_cls=upstream.StrictReasoningTool,
    )
    schema = schema_model.model_json_schema()
    _, tool_order = upstream._schema_snapshot(schema)

    discriminant_definitions = {
        name: definition for name, definition in schema["$defs"].items() if name.startswith("D_")
    }
    assert set(tool_order) == set(VALID_TOOL_ARGUMENTS)
    assert len(tool_order) == len(VALID_TOOL_ARGUMENTS)
    assert schema["additionalProperties"] is False
    assert all(definition["additionalProperties"] is False for definition in discriminant_definitions.values())

    payload = {
        "reasoning_steps": ["Inspect the current state.", "Choose one bounded action."],
        "current_situation": "Fixture",
        "plan_status": "Inspect",
        "remaining_steps": ["Read configuration"],
        "task_completed": False,
        "function": {"tool_name_discriminator": "list_files", "path": "."},
        "garbage": "must fail",
    }
    with pytest.raises(ValidationError, match="extra_forbidden"):
        schema_model.model_validate(payload)


async def test_wire_recorder_hashes_the_openai_serialized_strict_schema() -> None:
    recorder = upstream._WireSchemaRecorder()
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content))
        return httpx.Response(500, request=request, json={"error": {"message": "stop after capture"}})

    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        event_hooks={"request": [recorder.capture_request]},
    )
    client = AsyncOpenAI(
        base_url="http://fixture.test/v1",
        api_key="fixture",
        max_retries=0,
        http_client=http_client,
    )
    schema_model = NextStepToolsBuilder.build_NextStepTools(
        list(UPSTREAM_TOOL_CLASSES),
        base_reasoning_cls=upstream.StrictReasoningTool,
    )
    try:
        with pytest.raises(APIStatusError):
            async with client.chat.completions.stream(
                model="fixture-model",
                messages=[{"role": "user", "content": "fixture"}],
                response_format=schema_model,
            ):
                pass
    finally:
        await client.close()

    response_format = captured_body["response_format"]
    assert isinstance(response_format, dict)
    json_schema = response_format["json_schema"]
    assert isinstance(json_schema, dict)
    actual_schema = json_schema["schema"]
    assert isinstance(actual_schema, dict)
    expected_hash = hashlib.sha256(
        json.dumps(actual_schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    assert recorder.schema_sha256s == [expected_hash]
    assert set(recorder.tool_orders[0]) == set(VALID_TOOL_ARGUMENTS)
    assert actual_schema["additionalProperties"] is False
    list_files_schema = actual_schema["$defs"]["D_ListFilesTool"]
    assert set(list_files_schema["required"]) == {"tool_name_discriminator", "path"}


@pytest.mark.parametrize("disable_reasoning", [False, True])
async def test_upstream_agenticity_config_tools_domain_errors_unvalidated_finish_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    disable_reasoning: bool,
) -> None:
    world = IncidentWorld("port_drift")
    captured: dict[str, object] = {}
    observed_attempt_counts: list[int] = []
    client_closed = False
    raw_log_calls = 0

    original_read_file = world.read_file

    def observed_read_file(args):
        budget = upstream._ACTIVE_TOOL_ATTEMPTS.get()
        assert budget is not None
        observed_attempt_counts.append(budget.count)
        return original_read_file(args)

    world.read_file = observed_read_file

    class FakeClient:
        def __init__(self, **kwargs: object) -> None:
            captured["client_kwargs"] = kwargs

        async def close(self) -> None:
            nonlocal client_closed
            client_closed = True

    class FakeAgent:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            self.logger = logging.Logger(f"fake-agenticity-upstream-{disable_reasoning}")
            self._context = SimpleNamespace(state=upstream.AgentStatesEnum.INITED, iteration=0, execution_result=None)

        def _save_agent_log(self) -> None:
            nonlocal raw_log_calls
            raw_log_calls += 1
            (tmp_path / "unexpected-raw-log.json").write_text("raw", encoding="utf-8")

        async def _reasoning_phase(self) -> None:
            pass

        async def execute(self) -> str:
            toolkit = captured["toolkit"]
            assert isinstance(toolkit, list)
            by_name = {tool.tool_name: tool for tool in toolkit}

            domain_result = await by_name["read_file"](path="missing.txt")(
                self._context,
                captured["agent_config"],
            )
            assert json.loads(domain_result)["type"] == "not_found"

            answer = await by_name["finish"](answer="RESOLVED:wrong")(
                self._context,
                captured["agent_config"],
            )
            assert answer == "RESOLVED:wrong"
            assert self._context.state is upstream.AgentStatesEnum.COMPLETED
            self._context.iteration = 2
            self._save_agent_log()
            return answer

    monkeypatch.setattr(upstream, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(upstream, "SGRAgent", FakeAgent)

    global_config = GlobalConfig()
    original_logs_dir = global_config.execution.logs_dir
    global_config.execution.logs_dir = str(tmp_path / "configured-raw-logs")
    try:
        result = await upstream.run_upstream_agenticity(
            base_url="http://unused.invalid/v1",
            api_key="fixture",
            model_name="fixture-model",
            prompt=world.case.prompt,
            world=world,
            disable_reasoning=disable_reasoning,
            seed=29,
        )

        config = captured["agent_config"]
        llm_kwargs = config.llm.to_openai_client_kwargs()
        assert llm_kwargs == {
            "model": "fixture-model",
            "max_tokens": 1024,
            "temperature": 0.0,
            "parallel_tool_calls": False,
            "seed": 29,
            **({"reasoning_effort": "none"} if disable_reasoning else {}),
        }
        assert config.execution.max_iterations == 10
        assert config.prompts.system_prompt_str.startswith(AGENTIC_INSTRUCTIONS)
        assert captured["reasoning_tool_cls"] is upstream.StrictReasoningTool

        toolkit = captured["toolkit"]
        incident_tools = [tool for tool in toolkit if not issubclass(tool, SystemBaseTool)]
        assert [tool.tool_name for tool in incident_tools] == [
            "list_files",
            "read_file",
            "search_files",
            "run_check",
            "replace_text",
        ]
        assert all(tool.__module__ == "pydantic_sgr.agenticity_upstream" for tool in toolkit)
        assert observed_attempt_counts == [1]
        assert result.answer == "RESOLVED:wrong"
        assert result.tool_attempts == 1
        assert result.rejected_tool_selections == []
        assert len(result.calls) == 1
        assert raw_log_calls == 0
        assert not (tmp_path / "unexpected-raw-log.json").exists()
        assert global_config.execution.logs_dir == str(tmp_path / "configured-raw-logs")
        assert client_closed is True
    finally:
        global_config.execution.logs_dir = original_logs_dir


async def test_upstream_agenticity_counts_domain_errors_before_handlers_and_caps_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = IncidentWorld("port_drift")
    outputs: list[str] = []
    client_closed = False

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def close(self) -> None:
            nonlocal client_closed
            client_closed = True

    class FakeAgent:
        def __init__(self, **kwargs: object) -> None:
            self.config = kwargs["agent_config"]
            self.toolkit = kwargs["toolkit"]
            self.logger = logging.Logger("fake-agenticity-budget")
            self._context = SimpleNamespace(state=upstream.AgentStatesEnum.RESEARCHING, iteration=10)

        def _save_agent_log(self) -> None:
            raise AssertionError("adapter must suppress raw disk logs")

        async def _reasoning_phase(self) -> None:
            pass

        async def execute(self) -> str:
            read_tool = next(tool for tool in self.toolkit if tool.tool_name == "read_file")
            try:
                for index in range(10):
                    outputs.append(await read_tool(path=f"missing-{index}.txt")(self._context, self.config))
            except RuntimeError as exc:
                self.logger.error(str(exc))
                self._context.state = upstream.AgentStatesEnum.FAILED
            self._save_agent_log()
            return None

    monkeypatch.setattr(upstream, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(upstream, "SGRAgent", FakeAgent)

    result = await upstream.run_upstream_agenticity(
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        prompt=world.case.prompt,
        world=world,
    )

    assert result.tool_attempts == 9
    assert len(world.calls) == 9
    assert len(outputs) == 9
    assert all(json.loads(output)["type"] == "not_found" for output in outputs)
    assert result.rejected_tool_selections == ["read_file"]
    assert result.status == "failed"
    assert result.answer is None
    assert result.error == "tool call budget exhausted: limit=9; rejected=read_file"
    assert client_closed is True


@pytest.mark.parametrize("failure", ["init", "execute", "timeout"])
async def test_upstream_agenticity_always_closes_client(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    client_closed = False

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def close(self) -> None:
            nonlocal client_closed
            client_closed = True

    class FakeAgent:
        def __init__(self, **_: object) -> None:
            if failure == "init":
                raise RuntimeError("init failed")
            self.logger = logging.Logger(f"fake-agenticity-cleanup-{failure}")
            self._context = SimpleNamespace(state=upstream.AgentStatesEnum.INITED)

        async def _reasoning_phase(self) -> None:
            pass

        def _save_agent_log(self) -> None:
            pass

        async def execute(self) -> str:
            if failure == "execute":
                raise RuntimeError("execute failed")
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

    monkeypatch.setattr(upstream, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(upstream, "SGRAgent", FakeAgent)

    expected = TimeoutError if failure == "timeout" else RuntimeError
    with pytest.raises(expected):
        await upstream.run_upstream_agenticity(
            base_url="http://unused.invalid/v1",
            api_key="fixture",
            model_name="fixture-model",
            prompt="fixture",
            world=IncidentWorld("port_drift"),
            timeout_seconds=0.01,
        )

    assert client_closed is True


async def test_upstream_agenticity_closes_http_client_when_openai_constructor_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http_client_closed = False

    class FakeHTTPClient:
        def __init__(self, **_: object) -> None:
            self.is_closed = False

        async def aclose(self) -> None:
            nonlocal http_client_closed
            self.is_closed = True
            http_client_closed = True

    def fail_openai_client(**_: object) -> None:
        raise RuntimeError("OpenAI client init failed")

    monkeypatch.setattr(upstream.httpx, "AsyncClient", FakeHTTPClient)
    monkeypatch.setattr(upstream, "AsyncOpenAI", fail_openai_client)

    with pytest.raises(RuntimeError, match="OpenAI client init failed"):
        await upstream.run_upstream_agenticity(
            base_url="http://unused.invalid/v1",
            api_key="fixture",
            model_name="fixture-model",
            prompt="fixture",
            world=IncidentWorld("port_drift"),
        )

    assert http_client_closed is True


async def test_upstream_agenticity_request_guard_allows_ten_and_blocks_the_eleventh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_reasoning_calls = 0
    blocked_error: str | None = None
    client_closed = False

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def close(self) -> None:
            nonlocal client_closed
            client_closed = True

    class FakeAgent:
        def __init__(self, **_: object) -> None:
            self.logger = logging.Logger("fake-agenticity-request-budget")
            self._context = SimpleNamespace(state=upstream.AgentStatesEnum.RESEARCHING, iteration=0)

        async def _reasoning_phase(self) -> None:
            nonlocal original_reasoning_calls
            original_reasoning_calls += 1

        def _save_agent_log(self) -> None:
            raise AssertionError("adapter must suppress raw disk logs")

        async def execute(self) -> None:
            nonlocal blocked_error
            for transition in range(1, 12):
                self._context.iteration = transition
                try:
                    await self._reasoning_phase()
                except RuntimeError as exc:
                    blocked_error = str(exc)
                    self.logger.error(blocked_error)
                    self._context.state = upstream.AgentStatesEnum.FAILED
                    break
            self._save_agent_log()
            return None

    monkeypatch.setattr(upstream, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(upstream, "SGRAgent", FakeAgent)

    result = await upstream.run_upstream_agenticity(
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        prompt="fixture",
        world=IncidentWorld("port_drift"),
    )

    assert original_reasoning_calls == 10
    assert result.requests == 10
    assert result.status == "failed"
    assert blocked_error == "model request budget exhausted: limit=10"
    assert result.error == blocked_error
    assert client_closed is True


async def test_upstream_agenticity_preserves_swallowed_request_infrastructure_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def close(self) -> None:
            pass

    class FakeAgent:
        def __init__(self, **_: object) -> None:
            self.logger = logging.Logger("fake-agenticity-infrastructure")
            self._context = SimpleNamespace(
                state=upstream.AgentStatesEnum.RESEARCHING,
                iteration=1,
                execution_result=None,
            )

        async def _reasoning_phase(self) -> None:
            raise ConnectionError("fixture chat endpoint down")

        def _save_agent_log(self) -> None:
            raise AssertionError("adapter must suppress raw disk logs")

        async def execute(self) -> None:
            try:
                await self._reasoning_phase()
            except Exception as exc:
                self.logger.error(str(exc))
                self._context.state = upstream.AgentStatesEnum.FAILED
            self._save_agent_log()
            return None

    monkeypatch.setattr(upstream, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(upstream, "SGRAgent", FakeAgent)

    result = await upstream.run_upstream_agenticity(
        base_url="http://unused.invalid/v1",
        api_key="fixture",
        model_name="fixture-model",
        prompt="fixture",
        world=IncidentWorld("port_drift"),
        infrastructure_exception_predicate=lambda exc: isinstance(exc, ConnectionError),
    )

    assert result.status == "failed"
    assert result.infrastructure_error is True
    assert result.error == "fixture chat endpoint down"
