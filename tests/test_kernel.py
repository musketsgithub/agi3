"""
Tests for the symbolic kernel.
Run with: python -m pytest tests/test_kernel.py -v
"""
import sys

import pytest
from kernel import (
    Kernel, Var, Const, Triple, Rule, Primitive, PrimitiveOp,
    Goal, Create, Subgoal, SubgoalType, ConstructType, Fact,
    parse_line, ParseError,
)
from kernel.unification import unify_triples, match_all_premises, occurs_in


# ---------------------------------------------------------------------------
# Unification — occurs check
# ---------------------------------------------------------------------------

class TestOccursCheck:

    def test_occurs_check_prevents_self_binding(self):
        from kernel.unification import unify_terms
        x = Var("X")
        # ?X unifying with ?X is fine (same var)
        sub = unify_terms(x, x, {})
        assert sub == {}

    def test_no_infinite_loop_on_circular(self):
        # ?X -> ?X would loop — occurs check should catch it
        # In practice our terms are Var or Const so this is the Var->Var case
        from kernel.unification import unify_terms
        x = Var("X")
        y = Var("Y")
        sub = {x: y}
        # Unify ?Y with ?X under sub where ?X->?Y
        # apply_sub(?X) = ?Y, apply_sub(?Y) = ?Y, they're equal — fine
        result = unify_terms(x, y, sub)
        assert result is not None


# ---------------------------------------------------------------------------
# Unification — basic
# ---------------------------------------------------------------------------

class TestUnification:

    def test_ground_match(self):
        pattern = Triple(Const("metformin"), Const("is"), Const("renally_cleared"))
        ground  = Triple(Const("metformin"), Const("is"), Const("renally_cleared"))
        assert unify_triples(pattern, ground) == {}

    def test_ground_mismatch(self):
        pattern = Triple(Const("metformin"), Const("is"), Const("renally_cleared"))
        ground  = Triple(Const("aspirin"),   Const("is"), Const("renally_cleared"))
        assert unify_triples(pattern, ground) is None

    def test_variable_subject(self):
        pattern = Triple(Var("X"), Const("is"), Const("renally_cleared"))
        ground  = Triple(Const("metformin"), Const("is"), Const("renally_cleared"))
        sub = unify_triples(pattern, ground)
        assert sub == {Var("X"): Const("metformin")}

    def test_variable_object(self):
        pattern = Triple(Const("metformin"), Const("is"), Var("X"))
        ground  = Triple(Const("metformin"), Const("is"), Const("renally_cleared"))
        sub = unify_triples(pattern, ground)
        assert sub == {Var("X"): Const("renally_cleared")}

    def test_multiple_variables(self):
        pattern = Triple(Var("X"), Const("is"), Var("Y"))
        ground  = Triple(Const("metformin"), Const("is"), Const("renally_cleared"))
        sub = unify_triples(pattern, ground)
        assert sub == {Var("X"): Const("metformin"), Var("Y"): Const("renally_cleared")}

    def test_all_premises_conjunction(self):
        premises = [
            Triple(Var("X"), Const("is_a"), Const("NSAID")),
            Triple(Const("NSAIDs"), Const("irritate"), Const("stomach")),
        ]
        belief = [
            Triple(Const("ibuprofen"), Const("is_a"), Const("NSAID")),
            Triple(Const("NSAIDs"),    Const("irritate"), Const("stomach")),
        ]
        subs = match_all_premises(premises, belief)
        assert len(subs) == 1
        assert subs[0][Var("X")] == Const("ibuprofen")

    def test_all_premises_no_match(self):
        premises = [
            Triple(Var("X"), Const("is_a"), Const("NSAID")),
            Triple(Const("NSAIDs"), Const("irritate"), Const("stomach")),
        ]
        belief = [Triple(Const("ibuprofen"), Const("is_a"), Const("NSAID"))]
        assert match_all_premises(premises, belief) == []


# ---------------------------------------------------------------------------
# Kernel — goal enforcement
# ---------------------------------------------------------------------------

class TestGoalEnforcement:

    def test_goal_must_come_first(self):
        k = Kernel()
        t = Triple(Const("metformin"), Const("is"), Const("safe"))
        # No goal set — fact should be rejected
        result = k.admit_fact(t, p=0.9, sigma2=0.05)
        assert result is None
        assert any("no goal" in r.lower() for r in k.rejected)

    def test_goal_can_be_set(self):
        k = Kernel()
        goal = Goal(Triple(Const("verdict"), Const("is"), Const("correct")))
        ok = k.admit_goal(goal)
        assert ok
        assert k.goal == goal

    def test_goal_cannot_be_overwritten(self):
        k = Kernel()
        g1 = Goal(Triple(Const("verdict"), Const("is"), Const("correct")))
        g2 = Goal(Triple(Const("answer"), Const("is"), Const("complete")))
        k.admit_goal(g1)
        ok = k.admit_goal(g2)
        assert not ok
        assert k.goal == g1
        assert any("cannot overwrite" in r.lower() for r in k.rejected)

    def test_fact_admitted_after_goal(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("verdict"), Const("is"), Const("correct"))))
        t = Triple(Const("metformin"), Const("is"), Const("safe"))
        entry = k.admit_fact(t, p=0.9, sigma2=0.05)
        assert entry is not None


# ---------------------------------------------------------------------------
# Kernel — contradiction rejection
# ---------------------------------------------------------------------------

class TestContradictions:

    def test_same_triple_different_p_rejected(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        t = Triple(Const("metformin"), Const("is"), Const("safe"))
        k.admit_fact(t, p=0.9, sigma2=0.05)
        # Try to add same triple with different p
        result = k.admit_fact(t, p=0.5, sigma2=0.05)
        # Should return existing entry, not new one
        entry = k.lookup(t)
        assert abs(entry.p - 0.9) < 1e-9
        assert any("contradiction" in r.lower() for r in k.rejected)

    def test_same_triple_same_p_not_rejected(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        t = Triple(Const("metformin"), Const("is"), Const("safe"))
        k.admit_fact(t, p=0.9, sigma2=0.05)
        k.admit_fact(t, p=0.9, sigma2=0.05)  # exact duplicate — fine
        assert len(k.rejected) == 0


# ---------------------------------------------------------------------------
# Kernel — rule execution
# ---------------------------------------------------------------------------

class TestKernelRules:

    def setup_method(self):
        self.k = Kernel()
        self.k.admit_goal(Goal(Triple(Const("g"), Const("is"), Const("done"))))

    def test_simple_rule_fires(self):
        k = self.k
        k.admit_fact(Triple(Const("metformin"), Const("is"), Const("first_line_t2d")),
                     p=0.99, sigma2=0.01)
        rule = Rule(
            premises=[Triple(Const("metformin"), Const("is"), Const("first_line_t2d"))],
            conclusion=Triple(Const("metformin"), Const("is"), Const("indicated_for_t2d")),
            p=1.0,
        )
        k.admit_rule(rule)
        derived = k.lookup(Triple(Const("metformin"), Const("is"), Const("indicated_for_t2d")))
        assert derived is not None
        assert abs(derived.p - 0.99) < 1e-6

    def test_rule_fires_after_premise_added(self):
        k = self.k
        rule = Rule(
            premises=[Triple(Const("metformin"), Const("is"), Const("first_line_t2d"))],
            conclusion=Triple(Const("metformin"), Const("is"), Const("indicated_for_t2d")),
            p=1.0,
        )
        k.admit_rule(rule)
        assert k.lookup(Triple(Const("metformin"), Const("is"), Const("indicated_for_t2d"))) is None
        k.admit_fact(Triple(Const("metformin"), Const("is"), Const("first_line_t2d")),
                     p=0.99, sigma2=0.01)
        assert k.lookup(Triple(Const("metformin"), Const("is"), Const("indicated_for_t2d"))) is not None

    def test_chained_rules(self):
        k = self.k
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.0)
        k.admit_fact(Triple(Const("A"), Const("implies"), Const("B")), p=0.9, sigma2=0.0)
        k.admit_rule(Rule(
            premises=[Triple(Const("A"), Const("is"), Const("true")),
                      Triple(Const("A"), Const("implies"), Const("B"))],
            conclusion=Triple(Const("B"), Const("is"), Const("true")), p=1.0,
        ))
        k.admit_rule(Rule(
            premises=[Triple(Const("B"), Const("is"), Const("true"))],
            conclusion=Triple(Const("C"), Const("is"), Const("true")), p=1.0,
        ))
        c = k.lookup(Triple(Const("C"), Const("is"), Const("true")))
        assert c is not None
        assert abs(c.p - 0.81) < 1e-6

    def test_variable_rule_fires_for_all_matches(self):
        k = self.k
        for drug in ["ibuprofen", "aspirin", "naproxen"]:
            k.admit_fact(Triple(Const(drug), Const("is_a"), Const("NSAID")), p=0.99, sigma2=0.0)
        k.admit_fact(Triple(Const("NSAIDs"), Const("irritate"), Const("stomach")), p=0.95, sigma2=0.0)
        k.admit_rule(Rule(
            premises=[Triple(Var("X"), Const("is_a"), Const("NSAID")),
                      Triple(Const("NSAIDs"), Const("irritate"), Const("stomach"))],
            conclusion=Triple(Var("X"), Const("irritates"), Const("stomach")), p=1.0,
        ))
        for drug in ["ibuprofen", "aspirin", "naproxen"]:
            assert k.lookup(Triple(Const(drug), Const("irritates"), Const("stomach"))) is not None

    def test_negated_premise_blocks_rule(self):
        k = self.k
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.0)
        k.admit_fact(Triple(Const("B"), Const("is"), Const("blocked")), p=0.9, sigma2=0.0)
        k.admit_rule(Rule(
            premises=[Triple(Const("A"), Const("is"), Const("true"))],
            negated_premises=[Triple(Const("B"), Const("is"), Const("blocked"))],
            conclusion=Triple(Const("C"), Const("is"), Const("derived")), p=1.0,
        ))
        assert k.lookup(Triple(Const("C"), Const("is"), Const("derived"))) is None


# ---------------------------------------------------------------------------
# Kernel — goal satisfaction
# ---------------------------------------------------------------------------

class TestGoalSatisfaction:

    def test_constant_goal_satisfied(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("verdict"), Const("is"), Const("correct"))))
        k.admit_fact(Triple(Const("verdict"), Const("is"), Const("correct")), p=0.92, sigma2=0.02)
        result = k.check_goal()
        assert result.satisfied
        assert abs(result.matching_entry.p - 0.92) < 1e-6

    def test_constant_goal_not_satisfied(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("verdict"), Const("is"), Const("correct"))))
        assert not k.check_goal().satisfied

    def test_variable_goal(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Var("X"), Const("is"), Const("suitable"))))
        k.admit_fact(Triple(Const("amoxicillin"), Const("is"), Const("suitable")), p=0.90, sigma2=0.02)
        result = k.check_goal()
        assert result.satisfied
        assert result.binding[Var("X")] == Const("amoxicillin")

    def test_goal_satisfied_via_rule(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("metformin"), Const("is"), Const("indicated"))))
        k.admit_fact(Triple(Const("metformin"), Const("is"), Const("first_line_t2d")), p=0.99, sigma2=0.0)
        k.admit_rule(Rule(
            premises=[Triple(Const("metformin"), Const("is"), Const("first_line_t2d"))],
            conclusion=Triple(Const("metformin"), Const("is"), Const("indicated")), p=1.0,
        ))
        assert k.check_goal().satisfied


# ---------------------------------------------------------------------------
# Kernel — PRIMITIVE
# ---------------------------------------------------------------------------

class TestPrimitive:

    def setup_method(self):
        self.k = Kernel()
        self.k.admit_goal(Goal(Triple(Const("g"), Const("is"), Const("done"))))

    def test_subtract_uses_approximately_equals(self):
        k = self.k
        k.admit_primitive(Primitive(PrimitiveOp.SUBTRACT, Const("515"), Const("480")))
        # Subject is programmatically constructed: arg1_op_arg2
        entry = k.lookup(Triple(Const("515_subtract_480"), Const("approximately_equals"), Const("35.0")))
        assert entry is not None
        assert entry.p == 1.0

    def test_no_equals_predicate(self):
        k = self.k
        k.admit_primitive(Primitive(PrimitiveOp.SUBTRACT, Const("515"), Const("480")))
        assert k.lookup(Triple(Const("515_subtract_480"), Const("equals"), Const("35.0"))) is None

    def test_comparison_true(self):
        k = self.k
        k.admit_primitive(Primitive(PrimitiveOp.GT, Const("45"), Const("30")))
        assert k.lookup(Triple(Const("45_gt_30"), Const("approximately_equals"), Const("1.0"))) is not None

    def test_comparison_false(self):
        k = self.k
        k.admit_primitive(Primitive(PrimitiveOp.GT, Const("20"), Const("30")))
        assert k.lookup(Triple(Const("20_gt_30"), Const("approximately_equals"), Const("0.0"))) is not None

    def test_primitive_feeds_into_rule(self):
        k = self.k
        k.admit_primitive(Primitive(PrimitiveOp.GTE, Const("45"), Const("45")))
        k.admit_rule(Rule(
            premises=[Triple(Const("45_gte_45"), Const("approximately_equals"), Const("1.0"))],
            conclusion=Triple(Const("metformin"), Const("is"), Const("permitted")), p=1.0,
        ))
        assert k.lookup(Triple(Const("metformin"), Const("is"), Const("permitted"))) is not None

    def test_primitive_requires_goal(self):
        k = Kernel()
        result = k.admit_primitive(Primitive(PrimitiveOp.SUBTRACT, Const("10"), Const("5")))
        assert result is None

    def test_primitive_rejects_non_numeric(self):
        k = self.k
        result = k.admit_primitive(Primitive(PrimitiveOp.SUBTRACT, Const("foo"), Const("5")))
        assert result is None
        assert any("cannot resolve" in r.lower() for r in k.rejected)

    def test_primitive_rejects_division_by_zero(self):
        k = self.k
        result = k.admit_primitive(Primitive(PrimitiveOp.DIVIDE, Const("10"), Const("0")))
        assert result is None
        assert any("division by zero" in r.lower() for r in k.rejected)


# ---------------------------------------------------------------------------
# Kernel — CREATE and SUBGOAL posterior
# ---------------------------------------------------------------------------

class TestCreateAndSubgoal:

    def test_create_registers_object_only(self):
        """CREATE only registers the id — no fact added to belief state."""
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_create(Create("verdict"))
        assert "verdict" in k.created_objects
        # No is_a fact should exist
        assert k.lookup(Triple(Const("verdict"), Const("is_a"), Const("verification_result"))) is None

    def test_subgoal_has_no_probability(self):
        """Subgoal itself carries no p — only FACT(s1, will, work) does."""
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        sg = Subgoal("s1", SubgoalType.VERIFY, "metformin_safe")
        k.admit_subgoal(sg)
        assert k.lookup(Triple(Const("s1"), Const("is"), Const("anything"))) is None

    def test_no_update_subgoal_posterior(self):
        """update_subgoal_posterior no longer exists."""
        k = Kernel()
        assert not hasattr(k, "update_subgoal_posterior")

    def test_child_facts_land_in_global_wm(self):
        """After child session, its facts are directly in global WM."""
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        # Simulate child session adding a fact directly
        child_fact = Triple(Const("smoking"), Const("causes"), Const("lung_cancer"))
        k.admit_fact(child_fact, p=0.97, sigma2=0.02)
        assert k.lookup(child_fact) is not None


class TestAdmitGenerate:

    def _gen(self, id, state):
        return "This is the generated essay content."

    def test_generate_stores_text(self):
        from kernel.types import Generate
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_create(Create("essay"))
        k.admit_generate(Generate("essay"), self._gen)
        assert k.generated_artifacts["essay"] == "This is the generated essay content."

    def test_generate_derives_content_fact(self):
        from kernel.types import Generate
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_create(Create("essay"))
        k.admit_generate(Generate("essay"), self._gen)
        entry = k.lookup(Triple(Const("essay_content"), Const("is"),
                                Const("This is the generated essay content.")))
        assert entry is not None
        assert entry.p == 1.0

    def test_generate_requires_goal(self):
        from kernel.types import Generate
        k = Kernel()  # no goal
        k.admit_generate(Generate("essay"), self._gen)
        assert "essay" not in k.generated_artifacts
        assert any("no goal" in r.lower() for r in k.rejected)

    def test_generate_content_fact_triggers_forward_chaining(self):
        from kernel.types import Generate
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_create(Create("essay"))
        # Rule that fires on the content fact
        k.admit_rule(Rule(
            premises=[Triple(Const("essay_content"), Const("is"),
                             Const("This is the generated essay content."))],
            conclusion=Triple(Const("essay"), Const("is"), Const("complete")), p=1.0,
        ))
        k.admit_generate(Generate("essay"), self._gen)
        assert k.lookup(Triple(Const("essay"), Const("is"), Const("complete"))) is not None


class TestDerivationChain:

    def test_joint_probability_from_satisfying_entry(self):
        """
        joint_probability is read directly from the satisfying entry.
        p propagates via _fire_rule multiplication — no chain walk needed.
        Irrelevant facts do not contribute.
        """
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("C"), Const("is"), Const("true"))))
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.0)
        k.admit_rule(Rule(
            premises=[Triple(Const("A"), Const("is"), Const("true"))],
            conclusion=Triple(Const("C"), Const("is"), Const("true")), p=1.0,
        ))
        # Irrelevant fact — must not affect result
        k.admit_fact(Triple(Const("X"), Const("is"), Const("irrelevant")), p=0.1, sigma2=0.0)

        result = k.check_goal()
        assert result.satisfied
        # C.p = 1.0 * 0.9 = 0.9 (rule.p * premise.p)
        assert abs(result.joint_probability - 0.9) < 1e-6

    def test_multi_premise_probability_propagates(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("C"), Const("is"), Const("true"))))
        a = Triple(Const("A"), Const("is"), Const("true"))
        b = Triple(Const("B"), Const("is"), Const("true"))
        c = Triple(Const("C"), Const("is"), Const("true"))
        k.admit_fact(a, p=0.9, sigma2=0.0)
        k.admit_fact(b, p=0.8, sigma2=0.0)
        k.admit_rule(Rule(premises=[a, b], conclusion=c, p=1.0))
        result = k.check_goal()
        assert result.satisfied
        # C.p = 1.0 * 0.9 * 0.8 = 0.72
        assert abs(result.joint_probability - 0.72) < 1e-6

    def test_max_sigma_propagates(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("C"), Const("is"), Const("true"))))
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.1)
        k.admit_fact(Triple(Const("B"), Const("is"), Const("true")), p=0.8, sigma2=0.4)
        k.admit_rule(Rule(
            premises=[Triple(Const("A"), Const("is"), Const("true")),
                      Triple(Const("B"), Const("is"), Const("true"))],
            conclusion=Triple(Const("C"), Const("is"), Const("true")), p=1.0, sigma2=0.0,
        ))
        result = k.check_goal()
        assert result.satisfied
        # max sigma in chain = max(0.0_rule, 0.1_A, 0.4_B) = 0.4
        assert abs(result.max_sigma - 0.4) < 1e-6


class TestWorklist:

    def test_worklist_does_not_fire_irrelevant_rules(self):
        """New fact (A, is, true) should not trigger rule about (B, has, X)."""
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("g"), Const("is"), Const("done"))))

        fired = []
        # Add a rule about B
        rule_b = Rule(
            premises=[Triple(Const("B"), Const("has"), Const("feature"))],
            conclusion=Triple(Const("B"), Const("is"), Const("qualified")), p=1.0,
        )
        k.admit_rule(rule_b)

        # Add a fact about A — should not trigger rule_b
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.0)
        assert k.lookup(Triple(Const("B"), Const("is"), Const("qualified"))) is None

    def test_worklist_fires_chained_rules(self):
        """A -> B -> C should all fire from a single seed."""
        k = Kernel()
        k.admit_goal(Goal(Triple(Const("C"), Const("is"), Const("true"))))
        k.admit_rule(Rule(
            premises=[Triple(Const("A"), Const("is"), Const("true"))],
            conclusion=Triple(Const("B"), Const("is"), Const("true")), p=1.0,
        ))
        k.admit_rule(Rule(
            premises=[Triple(Const("B"), Const("is"), Const("true"))],
            conclusion=Triple(Const("C"), Const("is"), Const("true")), p=1.0,
        ))
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.0)
        assert k.lookup(Triple(Const("B"), Const("is"), Const("true"))) is not None
        assert k.lookup(Triple(Const("C"), Const("is"), Const("true"))) is not None


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

class TestParser:

    def test_parse_fact(self):
        result = parse_line("FACT(metformin, is, renally_cleared)")
        assert result == ("FACT", Triple(Const("metformin"), Const("is"), Const("renally_cleared")))

    def test_parse_given(self):
        result = parse_line("GIVEN(patient, has, diabetes)")
        assert result == ("GIVEN", Triple(Const("patient"), Const("has"), Const("diabetes")))

    def test_parse_negated_fact(self):
        result = parse_line("NEGATED_FACT(metformin, is, safe)")
        assert result == ("NEGATED_FACT", Triple(Const("metformin"), Const("is"), Const("safe")))

    def test_parse_goal(self):
        tag, obj = parse_line("GOAL(verdict, is, correct_and_calibrated)")
        assert tag == "GOAL"
        assert obj.triple == Triple(Const("verdict"), Const("is"), Const("correct_and_calibrated"))
        assert not obj.negated

    def test_parse_goal_negated(self):
        tag, obj = parse_line("GOAL_NEGATED(verdict, is, wrong)")
        assert tag == "GOAL_NEGATED"
        assert obj.negated

    def test_parse_goal_with_variable(self):
        tag, obj = parse_line("GOAL(?X, is, suitable)")
        assert tag == "GOAL"
        assert obj.triple.subject == Var("X")

    def test_parse_rule(self):
        tag, rule = parse_line(
            "RULE(FACT(metformin, is, first_line_t2d) -> FACT(metformin, is, indicated))"
        )
        assert tag == "RULE"
        assert len(rule.premises) == 1
        assert rule.conclusion == Triple(Const("metformin"), Const("is"), Const("indicated"))

    def test_parse_rule_multi_premise(self):
        tag, rule = parse_line(
            "RULE(FACT(A, is, true) AND FACT(B, is, true) -> FACT(C, is, true))"
        )
        assert tag == "RULE"
        assert len(rule.premises) == 2

    def test_parse_rule_with_negation(self):
        tag, rule = parse_line(
            "RULE(FACT(A, is, true) AND NOT FACT(B, is, blocked) -> FACT(C, is, derived))"
        )
        assert tag == "RULE"
        assert len(rule.premises) == 1
        assert len(rule.negated_premises) == 1

    def test_parse_primitive(self):
        tag, prim = parse_line("PRIMITIVE(SUBTRACT, 515, 480)")
        assert tag == "PRIMITIVE"
        assert prim.op == PrimitiveOp.SUBTRACT
        assert prim.arg1 == Const("515")
        assert prim.arg2 == Const("480")

    def test_parse_subgoal(self):
        tag, sg = parse_line("SUBGOAL(s1, verify, metformin_safe)")
        assert tag == "SUBGOAL"
        assert sg.id == "s1"
        assert sg.type == SubgoalType.VERIFY
        assert sg.target == "metformin_safe"

    def test_parse_create(self):
        tag, create = parse_line("CREATE(verdict)")
        assert tag == "CREATE"
        assert create.id == "verdict"

    def test_parse_generate(self):
        tag, gen = parse_line("GENERATE(verdict)")
        assert tag == "GENERATE"
        assert gen.id == "verdict"

    def test_strips_probability_annotations(self):
        result = parse_line("FACT(metformin, is, safe)  P=0.97")
        assert result == ("FACT", Triple(Const("metformin"), Const("is"), Const("safe")))

    def test_comment_returns_none(self):
        assert parse_line("# this is a comment") is None

    def test_blank_returns_none(self):
        assert parse_line("   ") is None

    def test_unknown_construct_raises(self):
        with pytest.raises(ParseError):
            parse_line("UNKNOWN(foo, bar, baz)")

    def test_variable_in_fact_still_parses(self):
        # Parser allows it; kernel rejects non-ground facts
        tag, triple = parse_line("FACT(?X, is, safe)")
        assert tag == "FACT"
        assert triple.subject == Var("X")


class TestSessionStats:

    def test_session_stats_single_session(self):
        k = Kernel(session_id="root")
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.1)
        k.admit_fact(Triple(Const("B"), Const("is"), Const("true")), p=0.8, sigma2=0.4)
        joint_p, max_sigma, n_steps = k.session_stats("root")
        assert abs(joint_p - 0.72) < 1e-6
        assert abs(max_sigma - 0.4) < 1e-6
        assert n_steps == 2

    def test_session_stats_includes_descendants(self):
        k = Kernel(session_id="root")
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.1)

        # Register and switch to child session
        k.register_session("s1", "root")
        k.session_id = "s1"
        k.admit_fact(Triple(Const("B"), Const("is"), Const("true")), p=0.8, sigma2=0.4)

        # root stats should include s1 facts
        joint_p, max_sigma, n_steps = k.session_stats("root")
        assert abs(joint_p - 0.72) < 1e-6
        assert abs(max_sigma - 0.4) < 1e-6
        assert n_steps == 2

    def test_session_stats_excludes_sibling(self):
        k = Kernel(session_id="root")
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))

        k.register_session("s1", "root")
        k.session_id = "s1"
        k.admit_fact(Triple(Const("A"), Const("is"), Const("true")), p=0.9, sigma2=0.1)

        k.register_session("s2", "root")
        k.session_id = "s2"
        k.admit_fact(Triple(Const("B"), Const("is"), Const("true")), p=0.5, sigma2=0.9)

        # s1 stats should NOT include s2
        joint_p, max_sigma, n_steps = k.session_stats("s1")
        assert abs(joint_p - 0.9) < 1e-6
        assert abs(max_sigma - 0.1) < 1e-6
        assert n_steps == 1

    def test_descendant_dfs(self):
        k = Kernel(session_id="root")
        k.register_session("s1", "root")
        k.register_session("s1_1", "s1")
        k.register_session("s1_2", "s1")
        k.register_session("s2", "root")
        ids = k._descendant_session_ids("s1")
        assert ids == {"s1", "s1_1", "s1_2"}
        ids_root = k._descendant_session_ids("root")
        assert ids_root == {"root", "s1", "s1_1", "s1_2", "s2"}


class TestLeave:

    def test_leave_adds_fact_to_wm(self):
        k = Kernel(session_id="s1")
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_leave()
        entry = k.lookup(Triple(Const("s1"), Const("did"), Const("leave")))
        assert entry is not None
        assert entry.p == 1.0

    def test_leave_appears_in_wm_log(self):
        k = Kernel(session_id="s1")
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_leave()
        assert any("s1" in line and "leave" in line for line in k.wm)

    def test_leave_requires_goal(self):
        k = Kernel(session_id="s1")
        k.admit_leave()
        assert k.lookup(Triple(Const("s1"), Const("did"), Const("leave"))) is None
        assert any("no goal" in r.lower() for r in k.rejected)

    def test_leave_disallowed_in_root(self):
        k = Kernel(session_id="root")
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        k.admit_leave()
        assert k.lookup(Triple(Const("root"), Const("did"), Const("leave"))) is None
        assert any("root" in r.lower() for r in k.rejected)

    def test_parse_leave(self):
        from kernel.parser import parse_line
        result = parse_line("LEAVE")
        assert result == ("LEAVE", None)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])