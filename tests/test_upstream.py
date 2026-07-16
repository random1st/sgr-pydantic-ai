from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("sgr_agent_core")

from sgr_agent_core.agent_config import GlobalConfig
from sgr_agent_core.base_agent import BaseAgent

from pydantic_sgr import upstream
from pydantic_sgr.benchmark_world import BenchmarkWorld


class _FakeLLMConfig:
    def model_dump(self, **_: object) -> dict[str, object]:
        return {}


@pytest.mark.parametrize("behavior", ["return", "raise", "timeout"])
async def test_upstream_run_suppresses_instance_log_without_mutating_global_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    behavior: str,
) -> None:
    logs_dir = tmp_path / "raw-logs"
    logs_dir.mkdir()
    observed_logs_dirs: list[str | None] = []
    client_was_closed = False

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def close(self) -> None:
            nonlocal client_was_closed
            client_was_closed = True

    class FakeAgent:
        def __init__(self, **_: object) -> None:
            self.logger = logging.Logger(f"fake-upstream-{behavior}")
            self._context = SimpleNamespace(state=upstream.AgentStatesEnum.COMPLETED, iteration=1)
            self.id = "fixture-agent"
            self.config = SimpleNamespace(llm=_FakeLLMConfig())
            self.task_messages: list[object] = []
            self.toolkit: list[object] = []
            self.log: list[object] = []

        def _save_agent_log(self) -> None:
            BaseAgent._save_agent_log(self)

        async def execute(self) -> str:
            observed_logs_dirs.append(GlobalConfig().execution.logs_dir)
            self._save_agent_log()
            if behavior == "raise":
                raise RuntimeError("fixture failure")
            if behavior == "timeout":
                await asyncio.Event().wait()
            return "FINAL_EUR=1.00"

    monkeypatch.setattr(upstream, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(upstream, "SGRAgent", FakeAgent)

    global_config = GlobalConfig()
    original_logs_dir = global_config.execution.logs_dir
    global_config.execution.logs_dir = str(logs_dir)
    try:
        kwargs = {
            "base_url": "http://unused.invalid/v1",
            "api_key": "fixture",
            "model_name": "fixture-model",
            "prompt": "fixture prompt",
            "world": BenchmarkWorld(),
            "timeout_seconds": 0.01,
        }
        if behavior == "return":
            result = await upstream.run_upstream_sgr(**kwargs)
            assert result.answer == "FINAL_EUR=1.00"
        elif behavior == "raise":
            with pytest.raises(RuntimeError, match="fixture failure"):
                await upstream.run_upstream_sgr(**kwargs)
        else:
            with pytest.raises(TimeoutError):
                await upstream.run_upstream_sgr(**kwargs)

        assert observed_logs_dirs == [str(logs_dir)]
        assert global_config.execution.logs_dir == str(logs_dir)
        assert list(logs_dir.iterdir()) == []
        assert client_was_closed is True
    finally:
        global_config.execution.logs_dir = original_logs_dir


async def test_concurrent_upstream_runs_do_not_mutate_global_log_config_or_write_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    logs_dir = tmp_path / "raw-logs"
    logs_dir.mkdir()
    both_executing = asyncio.Event()
    started = 0
    observed_logs_dirs: list[str | None] = []
    closed_clients = 0

    class FakeClient:
        def __init__(self, **_: object) -> None:
            pass

        async def close(self) -> None:
            nonlocal closed_clients
            closed_clients += 1

    class FakeAgent:
        def __init__(self, **_: object) -> None:
            self.logger = logging.Logger("fake-concurrent-upstream")
            self._context = SimpleNamespace(state=upstream.AgentStatesEnum.COMPLETED, iteration=1)
            self.id = "fixture-agent"
            self.config = SimpleNamespace(llm=_FakeLLMConfig())
            self.task_messages: list[object] = []
            self.toolkit: list[object] = []
            self.log: list[object] = []

        def _save_agent_log(self) -> None:
            BaseAgent._save_agent_log(self)

        async def execute(self) -> str:
            nonlocal started
            observed_logs_dirs.append(GlobalConfig().execution.logs_dir)
            started += 1
            if started == 2:
                both_executing.set()
            await both_executing.wait()
            self._save_agent_log()
            return "FINAL_EUR=1.00"

    monkeypatch.setattr(upstream, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(upstream, "SGRAgent", FakeAgent)

    global_config = GlobalConfig()
    original_logs_dir = global_config.execution.logs_dir
    global_config.execution.logs_dir = str(logs_dir)
    try:
        common = {
            "base_url": "http://unused.invalid/v1",
            "api_key": "fixture",
            "model_name": "fixture-model",
            "prompt": "fixture prompt",
            "timeout_seconds": 1,
        }
        first, second = await asyncio.gather(
            upstream.run_upstream_sgr(world=BenchmarkWorld(), **common),
            upstream.run_upstream_sgr(world=BenchmarkWorld(), **common),
        )

        assert first.answer == second.answer == "FINAL_EUR=1.00"
        assert observed_logs_dirs == [str(logs_dir), str(logs_dir)]
        assert global_config.execution.logs_dir == str(logs_dir)
        assert list(logs_dir.iterdir()) == []
        assert closed_clients == 2
    finally:
        global_config.execution.logs_dir = original_logs_dir
