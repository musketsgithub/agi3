"""
ReasoningState — shared context for policy, probability, and generator models.

No import from kernel — takes kernel.wm and kernel.goal directly as primitives.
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

    @classmethod
    def from_kernel(cls, kernel: Any, session_id: str, question: str) -> "ReasoningState":
        return cls(
            session_id=session_id,
            question=question,
            goal=kernel.goal,
            wm_lines=list(kernel.wm),
        )

    def format_wm(self) -> str:
        lines = [l for l in self.wm_lines if not l.startswith("GENERATE(")]
        return "\n".join(lines) if lines else "(empty)"

    def format_goal(self) -> str:
        if self.goal is None:
            return ""
        return repr(self.goal)