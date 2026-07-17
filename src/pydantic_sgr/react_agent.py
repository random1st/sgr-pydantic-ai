"""Bounded public-reason/action loop built on the Pydantic SGR runtime."""

from __future__ import annotations

from pydantic import BaseModel

from .agent import PydanticSGRAgent
from .schema import NextStepSchema, build_react_step_schema


class PydanticReActAgent(PydanticSGRAgent):
    """Execute one validated public reason/action transition per model run.

    The model emits a concise, auditable ``reason`` and exactly one tool action
    or ``finish``. The host uses the same protocol fallback, trust boundary,
    budgets, observations, trace, and terminal result as ``PydanticSGRAgent``.
    """

    _transition_name = "ReActStep"
    _native_output_name = "react_next_step"
    _native_output_description = "Return exactly one bounded public reason/action transition."

    def _build_step_schema(self) -> NextStepSchema:
        return build_react_step_schema(self.tools)

    def _default_instructions(self) -> str:
        action_descriptions = [f"- {tool.name}: {tool.description}" for tool in self.tools]
        action_descriptions.append("- finish: return the final answer and stop")
        actions = "\n".join(action_descriptions)
        return (
            "You are a bounded reason/action controller. Produce one ReActStep per response.\n"
            "Keep `reason` to one concise, auditable rationale; do not emit private chain-of-thought.\n"
            "Select exactly one action. Never invent a tool observation.\n"
            "Use `finish` only when the answer is supported by available observations.\n"
            "The host enforces the hard transition and tool-call budgets.\n"
            f"Available actions:\n{actions}"
        )

    @staticmethod
    def _step_decision(step: BaseModel) -> str:
        return step.reason

    @staticmethod
    def _step_evidence(step: BaseModel) -> list[str]:
        del step
        return []

    def _step_remaining_steps(self, step: BaseModel, iteration: int) -> int:
        if step.action.kind == "finish":
            return 0
        return max(0, self.max_iterations - iteration)
