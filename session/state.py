"""
ReasoningState — shared context for policy, probability, and generator models.

WM includes:
  GOAL(...)              - current session goal (root session)
  SCOPE(id, GOAL(...))   - child session goals
  All admitted facts, rules, subgoals, creates etc.

Goals are written to WM at admission time by the kernel.
format_goal() still available for prompts that want to surface goal separately.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Any

from kernel.types import Goal


@dataclass
class ReasoningState:
    session_id: str
    question: str
    goal: Optional[Goal] = None
    wm_lines: list[str] = field(default_factory=list)
    remaining_budget: float = 0.0

    @classmethod
    def from_kernel(
        cls,
        kernel: Any,
        session_id: str,
        question: str,
        remaining_budget: float = 0.0,
    ) -> "ReasoningState":
        return cls(
            session_id=session_id,
            question=question,
            goal=kernel.goal,
            wm_lines=list(kernel.wm),
            remaining_budget=remaining_budget,
        )

    def format_wm(self) -> str:
        """Full WM — goals, scopes, facts, rules, subgoals, generates."""
        return "\n".join(self.wm_lines) if self.wm_lines else "(empty)"

    def format_goal(self) -> str:
        """Current session goal as a string, for prompts that need it separately."""
        if self.goal is None:
            return ""
        return repr(self.goal)