"""
Tests for ReasoningState.format_wm() — verifies WM output matches policy
syntax exactly and round-trips through the parser.
"""
import sys

import pytest
from kernel import Kernel, Goal, Triple, Const, Rule, ConstructType, parse_line
from kernel.types import Create, Subgoal, SubgoalType, Generate
from session.state import ReasoningState


def build_state(kernel: Kernel) -> ReasoningState:
    return ReasoningState.from_kernel(kernel, "test", "test question")


class TestFormatWMMatchesPolicyOutput:

    def test_fact_no_probability(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_fact(Triple(Const("metformin"), Const("is"), Const("renally_cleared")),
                     p=0.97, sigma2=0.02)
        wm = build_state(k).format_wm()
        assert "FACT(metformin, is, renally_cleared)" in wm
        assert "0.97" not in wm
        assert "P=" not in wm

    def test_given_no_probability(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_given(Triple(Const("patient"), Const("has"), Const("diabetes")))
        wm = build_state(k).format_wm()
        assert "GIVEN(patient, has, diabetes)" in wm
        assert "P=" not in wm

    def test_derived_fact_appears(self):
        """Kernel-derived facts appear in WM as plain FACT lines."""
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.0)
        k.admit_rule(Rule(
            premises=[Triple(Const("A"), Const("is"), Const("true"))],
            conclusion=Triple(Const("B"), Const("is"), Const("true")), p=1.0,
        ))
        wm = build_state(k).format_wm()
        assert "FACT(A, is, true)" in wm
        assert "FACT(B, is, true)" in wm
        assert "P=" not in wm

    def test_goal_included_as_goal_line(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("verdict"), Const("is"), Const("correct"))))
        wm = build_state(k).format_wm()
        assert "GOAL(verdict, is, correct)" in wm

    def test_subgoal_appears_in_wm(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_subgoal(Subgoal("s1", SubgoalType.VERIFY, "metformin_safe"))
        wm = build_state(k).format_wm()
        assert "SUBGOAL(s1, verify, metformin_safe)" in wm

    def test_create_appears_in_wm(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_create(Create("verdict"))
        wm = build_state(k).format_wm()
        assert "CREATE(verdict)" in wm

    def test_generate_excluded_from_wm(self):
        """GENERATE call is filtered from WM — models see only the derived content fact."""
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_create(Create("essay"))
        k.admit_generate(Generate("essay"), lambda id, state: "Some generated content.")
        wm = build_state(k).format_wm()
        assert "GENERATE(essay)" not in wm
        # Derived content fact IS visible
        assert "essay_content" in wm

    def test_no_is_a_from_create(self):
        """CREATE no longer adds is_a fact — should not appear in WM."""
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_create(Create("verdict"))
        wm = build_state(k).format_wm()
        assert "is_a" not in wm

    def test_wm_contains_goal(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        wm = build_state(k).format_wm()
        assert "GOAL(v, is, c)" in wm

    def test_no_steps_so_far_attribute(self):
        """steps_so_far and belief_entries have been removed."""
        state = build_state(Kernel())
        assert not hasattr(state, "steps_so_far")
        assert not hasattr(state, "belief_entries")


class TestFormatWMRoundTrip:
    """Every line of format_wm() must parse cleanly through parse_line()."""

    def _check(self, kernel: Kernel):
        wm = build_state(kernel).format_wm()
        if wm == "(empty)":
            return
        for line in wm.splitlines():
            line = line.strip()
            if not line:
                continue
            result = parse_line(line)
            assert result is not None, f"parse_line returned None for: {line!r}"
            tag, obj = result
            assert tag in ("GIVEN", "FACT", "NEGATED_FACT", "RULE", "PRIMITIVE",
                           "SUBGOAL", "CREATE", "GENERATE", "GOAL", "GOAL_NEGATED", "SCOPE"), \
                f"Unexpected tag {tag!r} for: {line!r}"

    def test_fact_round_trips(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_fact(Triple(Const("metformin"), Const("is"), Const("renally_cleared")),
                     p=0.97, sigma2=0.02)
        self._check(k)

    def test_given_round_trips(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_given(Triple(Const("patient"), Const("has"), Const("diabetes")))
        self._check(k)

    def test_derived_facts_round_trip(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("C"), Const("is"), Const("true"))))
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.0)
        k.admit_rule(Rule(
            premises=[Triple(Const("A"), Const("is"), Const("true"))],
            conclusion=Triple(Const("C"), Const("is"), Const("true")), p=1.0,
        ))
        self._check(k)

    def test_subgoal_round_trips(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_subgoal(Subgoal("s1", SubgoalType.VERIFY, "some_claim"))
        self._check(k)

    def test_create_round_trips(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_create(Create("verdict"))
        self._check(k)

    def test_parsed_triple_matches_original(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        original = Triple(Const("metformin"), Const("is"), Const("renally_cleared"))
        k.admit_fact(original, p=0.97, sigma2=0.02)
        wm = build_state(k).format_wm()
        line = [l for l in wm.splitlines() if "metformin" in l][0]
        tag, parsed = parse_line(line)
        assert tag == "FACT"
        assert parsed == original


if __name__ == "__main__":
    pytest.main([__file__, "-v"])