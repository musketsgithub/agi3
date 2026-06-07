"""
Tests for session/state.py — ReasoningState.
"""
import pytest
from session.state import ReasoningState
from kernel.kernel import Kernel
from kernel.types import Goal, Triple, Const, Var


def make_kernel(session_id="root"):
    k = Kernel(session_id=session_id)
    return k


class TestReasoningState:

    def test_from_kernel_empty(self):
        k = make_kernel()
        state = ReasoningState.from_kernel(k, "root", "test question")
        assert state.session_id == "root"
        assert state.question == "test question"
        assert state.goal is None
        assert state.wm_lines == []

    def test_from_kernel_with_goal(self):
        k = make_kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("correct"))))
        state = ReasoningState.from_kernel(k, "root", "q")
        assert state.goal is not None
        assert "GOAL" in repr(state.goal)

    def test_from_kernel_wm_is_copy(self):
        k = make_kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        state = ReasoningState.from_kernel(k, "root", "q")
        original_len = len(state.wm_lines)
        # Mutating kernel WM after snapshot doesn't affect state
        k.wm.append("extra line")
        assert len(state.wm_lines) == original_len

    def test_format_wm_empty(self):
        state = ReasoningState(session_id="root", question="q")
        assert state.format_wm() == "(empty)"

    def test_format_wm_with_lines(self):
        state = ReasoningState(
            session_id="root",
            question="q",
            wm_lines=["GOAL(v, is, c)", "FACT(a, b, c)"],
        )
        wm = state.format_wm()
        assert "GOAL(v, is, c)" in wm
        assert "FACT(a, b, c)" in wm
        assert "\n" in wm

    def test_format_goal_none(self):
        state = ReasoningState(session_id="root", question="q")
        assert state.format_goal() == ""

    def test_format_goal_with_goal(self):
        k = make_kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("correct"))))
        state = ReasoningState.from_kernel(k, "root", "q")
        goal_str = state.format_goal()
        assert "v" in goal_str
        assert "correct" in goal_str

    def test_format_goal_negated(self):
        k = make_kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("harmful")), negated=True))
        state = ReasoningState.from_kernel(k, "root", "q")
        assert "GOAL_NEGATED" in state.format_goal()

    def test_format_goal_with_var(self):
        k = make_kernel()
        k.admit_goal(Goal(Triple(Var("X"), Const("is"), Const("answer"))))
        state = ReasoningState.from_kernel(k, "root", "q")
        assert "?X" in state.format_goal()

    def test_wm_includes_goal_line(self):
        k = make_kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        state = ReasoningState.from_kernel(k, "root", "q")
        assert any("GOAL" in line for line in state.wm_lines)

    def test_child_session_wm_includes_scope(self):
        k = make_kernel(session_id="s1")
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        state = ReasoningState.from_kernel(k, "s1", "q")
        assert any("SCOPE" in line for line in state.wm_lines)

    def test_wm_includes_facts(self):
        k = make_kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_fact(Triple(Const("a"), Const("b"), Const("c")), 0.9, 0.1)
        state = ReasoningState.from_kernel(k, "root", "q")
        assert any("FACT(a, b, c)" in line for line in state.wm_lines)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])