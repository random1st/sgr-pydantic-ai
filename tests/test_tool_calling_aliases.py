from pydantic_sgr.agenticity_react import (
    run_agenticity_tool_agent,
    run_agenticity_tool_calling_agent,
)
from pydantic_sgr.react import ReActRun, ToolCallingRun, run_react, run_tool_calling


def test_legacy_react_names_are_compatibility_aliases_for_tool_calling() -> None:
    assert ReActRun is ToolCallingRun
    assert run_react is run_tool_calling
    assert run_agenticity_tool_agent is run_agenticity_tool_calling_agent
