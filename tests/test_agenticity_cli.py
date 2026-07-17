from __future__ import annotations

import argparse

import pytest

from pydantic_sgr import agenticity_benchmark
from pydantic_sgr.agenticity_suite_v2 import AGENTICITY_CASES_V2


def test_default_help_describes_v2_and_suite_selector(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        agenticity_benchmark.main(["--help"])

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--suite-version {1,2}" in help_text
    assert "default, calibrated suite" in help_text
    assert AGENTICITY_CASES_V2[0].id in help_text
    assert "--repetitions" not in help_text


def test_explicit_v1_help_preserves_legacy_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        agenticity_benchmark.main(["--suite-version", "1", "--help"])

    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--suite-version {1,2}" in help_text
    assert "--repetitions" in help_text
    assert "--arms" in help_text


def test_default_dispatches_to_v2(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    captured: dict[str, argparse.Namespace] = {}

    async def fake_run(args: argparse.Namespace) -> dict[str, object]:
        captured["args"] = args
        return {"panels": {"selected": "v2"}}

    monkeypatch.setattr(agenticity_benchmark, "_package_version", lambda _: "0.7.1")
    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark_v2.run_benchmark_v2", fake_run)

    agenticity_benchmark.main(["--model", "fixture-model"])

    assert captured["args"].suite_version == "2"
    assert captured["args"].model == "fixture-model"
    assert '"selected": "v2"' in capsys.readouterr().out


def test_v1_without_upstream_dispatches_to_legacy_runner(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, argparse.Namespace] = {}

    async def fake_run(args: argparse.Namespace) -> dict[str, object]:
        captured["args"] = args
        return {"summary": {"selected": "v1"}}

    monkeypatch.setattr(agenticity_benchmark, "_package_version", lambda _: None)
    monkeypatch.setattr(agenticity_benchmark, "run_benchmark", fake_run)

    agenticity_benchmark.main(
        [
            "--suite-version",
            "1",
            "--model",
            "fixture-model",
            "--arms",
            "pydantic-sgr-text",
        ]
    )

    assert captured["args"].suite_version == "1"
    assert captured["args"].arms == ["pydantic-sgr-text"]
    assert '"selected": "v1"' in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["--model", "fixture-model"],
        ["--suite-version", "1", "--model", "fixture-model"],
    ],
)
def test_missing_upstream_dependency_fails_before_running(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def should_not_run(_: argparse.Namespace) -> dict[str, object]:
        pytest.fail("runner must not start without the required optional dependency")

    monkeypatch.setattr(agenticity_benchmark, "_package_version", lambda _: None)
    monkeypatch.setattr(agenticity_benchmark, "run_benchmark", should_not_run)
    monkeypatch.setattr("pydantic_sgr.agenticity_benchmark_v2.run_benchmark_v2", should_not_run)

    with pytest.raises(SystemExit) as exc_info:
        agenticity_benchmark.main(argv)

    assert exc_info.value.code == 2
    error_text = capsys.readouterr().err
    assert "requires upstream-sgr" in error_text
    assert "--extra upstream" in error_text
