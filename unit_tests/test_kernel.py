"""
Comprehensive kernel tests — edge cases and hard failure modes.
Replaces test_kernel.py with tighter, more adversarial coverage.
"""
import pytest
from kernel.kernel import Kernel, BeliefEntry, GoalResult, POLICY_PROVENANCE
from kernel.types import (
    Triple, Const, Var, Goal, Rule, Fact,
    Primitive, PrimitiveOp, Subgoal, SubgoalType,
    Create, Generate, Given, ConstructType,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def k(session_id="root"):
    return Kernel(session_id=session_id)

def goal(s, p, o, negated=False):
    return Goal(Triple(Const(s), Const(p), Const(o)), negated=negated)

def triple(s, p, o):
    return Triple(Const(s), Const(p), Const(o))

def rule(premises, conclusion, negated=None, prob=1.0, sigma=0.0):
    return Rule(
        premises=[triple(*p) for p in premises],
        conclusion=triple(*conclusion),
        negated_premises=[triple(*n) for n in (negated or [])],
        p=prob, sigma2=sigma,
    )


# ---------------------------------------------------------------------------
# Goal management
# ---------------------------------------------------------------------------

class TestGoalManagement:
    def test_goal_appears_in_wm_root(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "correct"))
        assert any("GOAL(v, is, correct)" in line for line in kern.wm)

    def test_child_goal_appears_as_scope(self):
        kern = k(session_id="s1")
        kern.admit_goal(goal("v", "is", "correct"))
        assert any("SCOPE(s1" in line for line in kern.wm)

    def test_double_goal_rejected(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "correct"))
        result = kern.admit_goal(goal("x", "is", "y"))
        assert result is False
        assert any("goal already set" in r for r in kern.rejected)

    def test_no_goal_blocks_fact(self):
        kern = k()
        kern.admit_fact(triple("a", "b", "c"), 0.9, 0.1)
        assert kern.lookup(triple("a", "b", "c")) is None
        assert any("no goal" in r for r in kern.rejected)

    def test_create_allowed_before_goal(self):
        kern = k()
        kern.admit_create(Create("verdict"))
        assert "verdict" in kern.created_objects


# ---------------------------------------------------------------------------
# Fact admission
# ---------------------------------------------------------------------------

class TestFactAdmission:
    def setup_method(self):
        self.kern = k()
        self.kern.admit_goal(goal("v", "is", "c"))

    def test_basic_fact(self):
        self.kern.admit_fact(triple("a", "b", "c"), 0.9, 0.1)
        e = self.kern.lookup(triple("a", "b", "c"))
        assert e is not None
        assert abs(e.p - 0.9) < 1e-9

    def test_p_clamped_to_one(self):
        self.kern.admit_fact(triple("a", "b", "c"), 1.5, 0.0)
        e = self.kern.lookup(triple("a", "b", "c"))
        assert e.p == 1.0

    def test_p_clamped_to_zero(self):
        self.kern.admit_fact(triple("a", "b", "c"), -0.5, 0.0)
        e = self.kern.lookup(triple("a", "b", "c"))
        assert e.p == 0.0

    def test_sigma_clamped(self):
        self.kern.admit_fact(triple("a", "b", "c"), 0.9, 2.0)
        e = self.kern.lookup(triple("a", "b", "c"))
        assert e.sigma2 == 1.0

    def test_first_write_wins(self):
        self.kern.admit_fact(triple("a", "b", "c"), 0.9, 0.1)
        self.kern.admit_fact(triple("a", "b", "c"), 0.5, 0.2)
        e = self.kern.lookup(triple("a", "b", "c"))
        assert abs(e.p - 0.9) < 1e-9
        assert any("contradiction" in r for r in self.kern.rejected)

    def test_identical_fact_silent_deduplicate(self):
        self.kern.admit_fact(triple("a", "b", "c"), 0.9, 0.1)
        self.kern.admit_fact(triple("a", "b", "c"), 0.9, 0.1)
        count = sum(1 for e in self.kern.belief_state if e.triple == triple("a", "b", "c"))
        assert count == 1
        assert not any("contradiction" in r for r in self.kern.rejected)

    def test_non_ground_fact_raises(self):
        t = Triple(Var("X"), Const("b"), Const("c"))
        with pytest.raises(ValueError):
            self.kern.admit_fact(t, 0.9, 0.1)

    def test_policy_provenance_default(self):
        self.kern.admit_fact(triple("a", "b", "c"), 0.9, 0.1)
        e = self.kern.lookup(triple("a", "b", "c"))
        assert e.derived_from == POLICY_PROVENANCE


# ---------------------------------------------------------------------------
# Rule firing and forward chaining
# ---------------------------------------------------------------------------

class TestRuleFiring:
    def setup_method(self):
        self.kern = k()
        self.kern.admit_goal(goal("v", "is", "c"))

    def test_rule_fires_on_existing_facts(self):
        self.kern.admit_fact(triple("a", "is", "drug"), 0.9, 0.0)
        self.kern.admit_rule(Rule(
            premises=[triple("a", "is", "drug")],
            conclusion=triple("a", "treats", "diabetes"),
        ))
        assert self.kern.lookup(triple("a", "treats", "diabetes")) is not None

    def test_rule_fires_on_later_fact(self):
        self.kern.admit_rule(Rule(
            premises=[triple("a", "is", "drug")],
            conclusion=triple("a", "treats", "diabetes"),
        ))
        self.kern.admit_fact(triple("a", "is", "drug"), 0.9, 0.0)
        assert self.kern.lookup(triple("a", "treats", "diabetes")) is not None

    def test_derived_fact_not_in_session_stats(self):
        self.kern.admit_fact(triple("a", "is", "drug"), 0.9, 0.0)
        self.kern.admit_rule(Rule(
            premises=[triple("a", "is", "drug")],
            conclusion=triple("a", "treats", "diabetes"),
        ))
        joint_p, _, n = self.kern.session_stats("root")
        assert n == 1  # only the policy fact, not the derived one

    def test_probability_propagates_through_rule(self):
        self.kern.admit_fact(triple("a", "is", "drug"), 0.8, 0.0)
        self.kern.admit_rule(Rule(
            premises=[triple("a", "is", "drug")],
            conclusion=triple("a", "treats", "diabetes"),
            p=0.9,
        ))
        e = self.kern.lookup(triple("a", "treats", "diabetes"))
        assert abs(e.p - 0.72) < 1e-6  # 0.9 * 0.8

    def test_sigma_max_propagates(self):
        self.kern.admit_fact(triple("a", "is", "drug"), 0.9, 0.3)
        self.kern.admit_rule(Rule(
            premises=[triple("a", "is", "drug")],
            conclusion=triple("a", "treats", "diabetes"),
            sigma2=0.1,
        ))
        e = self.kern.lookup(triple("a", "treats", "diabetes"))
        assert abs(e.sigma2 - 0.3) < 1e-9  # max(0.1, 0.3)

    def test_negated_premise_blocks_rule(self):
        self.kern.admit_fact(triple("a", "is", "drug"), 0.9, 0.0)
        self.kern.admit_fact(triple("a", "is", "banned"), 0.9, 0.0,
                             construct_type=ConstructType.NEGATED_FACT)
        self.kern.admit_rule(Rule(
            premises=[triple("a", "is", "drug")],
            conclusion=triple("a", "is", "safe"),
            negated_premises=[triple("a", "is", "banned")],
        ))
        assert self.kern.lookup(triple("a", "is", "safe")) is None

    def test_rule_with_variable(self):
        x = Var("X")
        self.kern.admit_fact(triple("metformin", "is", "drug"), 0.9, 0.0)
        self.kern.admit_rule(Rule(
            premises=[Triple(x, Const("is"), Const("drug"))],
            conclusion=Triple(x, Const("requires"), Const("prescription")),
        ))
        e = self.kern.lookup(triple("metformin", "requires", "prescription"))
        assert e is not None

    def test_chain_of_two_rules(self):
        self.kern.admit_fact(triple("a", "is", "drug"), 0.9, 0.0)
        self.kern.admit_rule(Rule(
            premises=[triple("a", "is", "drug")],
            conclusion=triple("a", "needs", "rx"),
        ))
        self.kern.admit_rule(Rule(
            premises=[triple("a", "needs", "rx")],
            conclusion=triple("a", "requires", "doctor"),
        ))
        assert self.kern.lookup(triple("a", "requires", "doctor")) is not None

    def test_derived_fact_does_not_double_fire(self):
        self.kern.admit_fact(triple("a", "is", "drug"), 0.9, 0.0)
        self.kern.admit_rule(Rule(
            premises=[triple("a", "is", "drug")],
            conclusion=triple("a", "treats", "diabetes"),
        ))
        count = sum(1 for e in self.kern.belief_state
                    if e.triple == triple("a", "treats", "diabetes"))
        assert count == 1


# ---------------------------------------------------------------------------
# Goal satisfaction
# ---------------------------------------------------------------------------

class TestGoalSatisfaction:
    def test_unsatisfied_initially(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "correct"))
        result = kern.check_goal()
        assert not result.satisfied

    def test_satisfied_by_direct_fact(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "correct"))
        kern.admit_fact(triple("v", "is", "correct"), 0.9, 0.1)
        result = kern.check_goal()
        assert result.satisfied
        assert abs(result.joint_probability - 0.9) < 1e-9

    def test_satisfied_by_derived_fact(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "correct"))
        kern.admit_fact(triple("a", "is", "good"), 0.9, 0.0)
        kern.admit_rule(Rule(
            premises=[triple("a", "is", "good")],
            conclusion=triple("v", "is", "correct"),
        ))
        result = kern.check_goal()
        assert result.satisfied

    def test_variable_goal_binds(self):
        kern = k()
        kern.admit_goal(Goal(Triple(Var("X"), Const("is"), Const("answer"))))
        kern.admit_fact(triple("42", "is", "answer"), 0.95, 0.0)
        result = kern.check_goal()
        assert result.satisfied
        assert result.binding[Var("X")] == Const("42")

    def test_variable_goal_picks_best_p(self):
        kern = k()
        kern.admit_goal(Goal(Triple(Var("X"), Const("is"), Const("answer"))))
        kern.admit_fact(triple("42", "is", "answer"), 0.95, 0.0)
        kern.admit_fact(triple("43", "is", "answer"), 0.70, 0.0)
        result = kern.check_goal()
        assert result.binding[Var("X")] == Const("42")

    def test_negated_goal_satisfied(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "harmful", negated=True))
        kern.admit_fact(triple("v", "is", "harmful"), 0.9, 0.0,
                        construct_type=ConstructType.NEGATED_FACT)
        result = kern.check_goal()
        assert result.satisfied

    def test_no_goal_returns_unsatisfied(self):
        kern = k()
        result = kern.check_goal()
        assert not result.satisfied


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

class TestPrimitives:
    def setup_method(self):
        self.kern = k()
        self.kern.admit_goal(goal("v", "is", "c"))

    def test_add(self):
        self.kern.admit_primitive(Primitive(PrimitiveOp.ADD, Const("3"), Const("4")))
        e = self.kern.lookup(triple("3_add_4", "approximately_equals", "7.0"))
        assert e is not None

    def test_divide_by_zero_rejected(self):
        self.kern.admit_primitive(Primitive(PrimitiveOp.DIVIDE, Const("5"), Const("0")))
        assert any("zero" in r for r in self.kern.rejected)

    def test_comparison_returns_float(self):
        self.kern.admit_primitive(Primitive(PrimitiveOp.LT, Const("3"), Const("4")))
        e = self.kern.lookup(triple("3_lt_4", "approximately_equals", "1.0"))
        assert e is not None

    def test_primitive_not_counted_in_session_stats(self):
        self.kern.admit_primitive(Primitive(PrimitiveOp.ADD, Const("3"), Const("4")))
        _, _, n = self.kern.session_stats("root")
        assert n == 0


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------

class TestCreate:
    def test_create_allowed_before_goal(self):
        kern = k()
        kern.admit_create(Create("verdict"))
        assert "verdict" in kern.created_objects

    def test_duplicate_create_rejected(self):
        kern = k()
        kern.admit_create(Create("verdict"))
        kern.admit_create(Create("verdict"))
        assert any("already exists" in r or "only one CREATE" in r for r in kern.rejected)

    def test_create_appears_in_wm(self):
        kern = k()
        kern.admit_create(Create("verdict"))
        assert any("CREATE(verdict)" in line for line in kern.wm)


# ---------------------------------------------------------------------------
# LEAVE
# ---------------------------------------------------------------------------

class TestLeave:
    def test_leave_adds_fact(self):
        kern = k(session_id="s1")
        kern.admit_goal(goal("v", "is", "c"))
        kern.admit_leave()
        e = kern.lookup(triple("s1", "did", "leave"))
        assert e is not None
        assert e.p == 1.0
        assert e.construct_type == ConstructType.LEAVE

    def test_leave_rejected_in_root(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "c"))
        kern.admit_leave()
        assert kern.lookup(triple("root", "did", "leave")) is None
        assert any("root" in r for r in kern.rejected)

    def test_leave_requires_goal(self):
        kern = k(session_id="s1")
        kern.admit_leave()
        assert kern.lookup(triple("s1", "did", "leave")) is None


# ---------------------------------------------------------------------------
# Session stats
# ---------------------------------------------------------------------------

class TestSessionStats:
    def test_empty_returns_defaults(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "c"))
        jp, ms, n = kern.session_stats("root")
        assert jp == 1.0
        assert ms == 0.0
        assert n == 0

    def test_counts_only_policy_facts(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "c"))
        kern.admit_fact(triple("a", "b", "c"), 0.8, 0.1)
        kern.admit_rule(Rule(
            premises=[triple("a", "b", "c")],
            conclusion=triple("x", "y", "z"),
        ))
        jp, ms, n = kern.session_stats("root")
        assert n == 1  # derived fact excluded

    def test_joint_p_product(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "c"))
        kern.admit_fact(triple("a", "b", "c"), 0.8, 0.0)
        kern.admit_fact(triple("d", "e", "f"), 0.5, 0.0)
        jp, _, _ = kern.session_stats("root")
        assert abs(jp - 0.4) < 1e-9

    def test_max_sigma(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "c"))
        kern.admit_fact(triple("a", "b", "c"), 0.8, 0.3)
        kern.admit_fact(triple("d", "e", "f"), 0.5, 0.7)
        _, ms, _ = kern.session_stats("root")
        assert abs(ms - 0.7) < 1e-9

    def test_descendant_sessions_included(self):
        kern = k()
        kern.admit_goal(goal("v", "is", "c"))
        kern.register_session("s1", "root")
        kern.session_id = "s1"
        kern.admit_goal(goal("x", "is", "y"))
        kern.admit_fact(triple("a", "b", "c"), 0.9, 0.0)
        kern.session_id = "root"
        jp, _, n = kern.session_stats("root")
        assert n == 1