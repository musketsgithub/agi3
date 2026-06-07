"""
Comprehensive tests for kernel/types.py and kernel/unification.py.
Focus: edge cases, failure modes, tricky unification patterns.
"""
import pytest
from kernel.types import (
    Var, Const, Triple, Term,
    Fact, Rule, Primitive, PrimitiveOp,
    Subgoal, SubgoalType, Create, Generate, Goal,
    ConstructType, Given,
)
from kernel.unification import (
    unify_terms, unify_triples, apply_sub, apply_sub_triple,
    match_pattern_against_belief, match_all_premises, occurs_in,
)


# ---------------------------------------------------------------------------
# Types tests
# ---------------------------------------------------------------------------

class TestVar:
    def test_repr(self):
        assert repr(Var("X")) == "?X"

    def test_empty_name_raises(self):
        with pytest.raises(ValueError):
            Var("")

    def test_frozen(self):
        v = Var("X")
        with pytest.raises(Exception):
            v.name = "Y"

    def test_hashable(self):
        s = {Var("X"), Var("Y"), Var("X")}
        assert len(s) == 2

    def test_equality(self):
        assert Var("X") == Var("X")
        assert Var("X") != Var("Y")


class TestConst:
    def test_repr(self):
        assert repr(Const("metformin")) == "metformin"

    def test_empty_value_raises(self):
        with pytest.raises(ValueError):
            Const("")

    def test_frozen(self):
        c = Const("a")
        with pytest.raises(Exception):
            c.value = "b"

    def test_hashable(self):
        s = {Const("a"), Const("b"), Const("a")}
        assert len(s) == 2

    def test_whitespace_value_allowed(self):
        # whitespace is not empty — allowed
        c = Const(" ")
        assert c.value == " "


class TestTriple:
    def test_is_ground_all_const(self):
        t = Triple(Const("a"), Const("b"), Const("c"))
        assert t.is_ground()

    def test_is_ground_with_var(self):
        t = Triple(Var("X"), Const("b"), Const("c"))
        assert not t.is_ground()

    def test_is_ground_var_in_predicate(self):
        t = Triple(Const("a"), Var("P"), Const("c"))
        assert not t.is_ground()

    def test_is_ground_var_in_obj(self):
        t = Triple(Const("a"), Const("b"), Var("Z"))
        assert not t.is_ground()

    def test_frozen(self):
        t = Triple(Const("a"), Const("b"), Const("c"))
        with pytest.raises(Exception):
            t.subject = Const("x")

    def test_hashable(self):
        t1 = Triple(Const("a"), Const("b"), Const("c"))
        t2 = Triple(Const("a"), Const("b"), Const("c"))
        assert t1 == t2
        assert hash(t1) == hash(t2)

    def test_repr(self):
        t = Triple(Const("a"), Const("b"), Const("c"))
        assert repr(t) == "(a, b, c)"


class TestRule:
    def test_repr_no_negation(self):
        r = Rule(
            premises=[Triple(Const("a"), Const("b"), Const("c"))],
            conclusion=Triple(Const("x"), Const("y"), Const("z")),
        )
        assert "RULE(" in repr(r)
        assert "->" in repr(r)

    def test_repr_with_negation(self):
        r = Rule(
            premises=[Triple(Const("a"), Const("b"), Const("c"))],
            conclusion=Triple(Const("x"), Const("y"), Const("z")),
            negated_premises=[Triple(Const("d"), Const("e"), Const("f"))],
        )
        assert "NOT" in repr(r)

    def test_multiple_negated_premises_repr(self):
        r = Rule(
            premises=[Triple(Const("a"), Const("b"), Const("c"))],
            conclusion=Triple(Const("x"), Const("y"), Const("z")),
            negated_premises=[
                Triple(Const("d"), Const("e"), Const("f")),
                Triple(Const("g"), Const("h"), Const("i")),
            ],
        )
        # Both negated premises should appear
        r_str = repr(r)
        assert "d" in r_str
        assert "g" in r_str


class TestSubgoal:
    def test_no_result_success_field(self):
        s = Subgoal(id="s1", type=SubgoalType.VERIFY, target="test")
        assert not hasattr(s, "result_success")

    def test_repr(self):
        s = Subgoal(id="s1", type=SubgoalType.VERIFY, target="test")
        assert repr(s) == "SUBGOAL(s1, verify, test)"


class TestConstructType:
    def test_leave_exists(self):
        assert ConstructType.LEAVE is not None
        assert ConstructType.LEAVE.value == "LEAVE"

    def test_all_expected_types(self):
        expected = {"GIVEN", "FACT", "NEGATED_FACT", "RULE", "PRIMITIVE",
                    "GOAL", "GOAL_NEGATED", "SUBGOAL", "CREATE", "GENERATE", "LEAVE"}
        actual = {ct.value for ct in ConstructType}
        assert expected == actual


# ---------------------------------------------------------------------------
# Unification tests
# ---------------------------------------------------------------------------

class TestApplySub:
    def test_const_unchanged(self):
        c = Const("a")
        assert apply_sub(c, {}) == c

    def test_var_no_binding(self):
        v = Var("X")
        assert apply_sub(v, {}) == v

    def test_var_with_binding(self):
        v = Var("X")
        c = Const("a")
        assert apply_sub(v, {v: c}) == c

    def test_chain_following(self):
        x, y = Var("X"), Var("Y")
        c = Const("a")
        sub = {x: y, y: c}
        assert apply_sub(x, sub) == c

    def test_triple_chain_following(self):
        x, y, z = Var("X"), Var("Y"), Var("Z")
        c = Const("final")
        sub = {x: y, y: z, z: c}
        assert apply_sub(x, sub) == c


class TestOccursIn:
    def test_var_in_itself(self):
        x = Var("X")
        assert occurs_in(x, x, {})

    def test_var_not_in_const(self):
        x = Var("X")
        c = Const("a")
        assert not occurs_in(x, c, {})

    def test_var_not_in_different_var(self):
        x, y = Var("X"), Var("Y")
        assert not occurs_in(x, y, {})

    def test_var_in_term_via_sub(self):
        x, y = Var("X"), Var("Y")
        sub = {y: x}
        assert occurs_in(x, y, sub)


class TestUnifyTerms:
    def test_const_const_equal(self):
        c = Const("a")
        result = unify_terms(c, c, {})
        assert result == {}

    def test_const_const_different(self):
        assert unify_terms(Const("a"), Const("b"), {}) is None

    def test_var_const(self):
        x = Var("X")
        c = Const("a")
        result = unify_terms(x, c, {})
        assert result == {x: c}

    def test_const_var(self):
        x = Var("X")
        c = Const("a")
        result = unify_terms(c, x, {})
        assert result == {x: c}

    def test_var_var_same(self):
        x = Var("X")
        result = unify_terms(x, x, {})
        assert result == {}

    def test_var_var_different(self):
        x, y = Var("X"), Var("Y")
        result = unify_terms(x, y, {})
        assert result is not None
        assert Var("X") in result or Var("Y") in result

    def test_occurs_check_prevents_binding(self):
        # ?X cannot unify with itself via indirect route
        x = Var("X")
        result = unify_terms(x, x, {})
        assert result == {}  # equal, no new binding needed

    def test_existing_sub_respected(self):
        x = Var("X")
        c1, c2 = Const("a"), Const("b")
        sub = {x: c1}
        # X is already bound to "a", cannot also bind to "b"
        result = unify_terms(x, c2, sub)
        assert result is None

    def test_existing_sub_compatible(self):
        x = Var("X")
        c = Const("a")
        sub = {x: c}
        result = unify_terms(x, c, sub)
        assert result is not None


class TestUnifyTriples:
    def test_ground_ground_equal(self):
        t = Triple(Const("a"), Const("b"), Const("c"))
        result = unify_triples(t, t)
        assert result == {}

    def test_ground_ground_different(self):
        t1 = Triple(Const("a"), Const("b"), Const("c"))
        t2 = Triple(Const("x"), Const("b"), Const("c"))
        assert unify_triples(t1, t2) is None

    def test_var_in_subject(self):
        x = Var("X")
        pattern = Triple(x, Const("b"), Const("c"))
        ground = Triple(Const("a"), Const("b"), Const("c"))
        result = unify_triples(pattern, ground)
        assert result == {x: Const("a")}

    def test_var_in_all_positions(self):
        x, y, z = Var("X"), Var("Y"), Var("Z")
        pattern = Triple(x, y, z)
        ground = Triple(Const("a"), Const("b"), Const("c"))
        result = unify_triples(pattern, ground)
        assert result == {x: Const("a"), y: Const("b"), z: Const("c")}

    def test_same_var_in_two_positions_consistent(self):
        x = Var("X")
        pattern = Triple(x, Const("b"), x)
        ground = Triple(Const("a"), Const("b"), Const("a"))
        result = unify_triples(pattern, ground)
        assert result is not None
        assert result[x] == Const("a")

    def test_same_var_in_two_positions_inconsistent(self):
        x = Var("X")
        pattern = Triple(x, Const("b"), x)
        ground = Triple(Const("a"), Const("b"), Const("z"))
        result = unify_triples(pattern, ground)
        assert result is None

    def test_fails_on_predicate_mismatch(self):
        pattern = Triple(Const("a"), Const("b"), Const("c"))
        ground = Triple(Const("a"), Const("WRONG"), Const("c"))
        assert unify_triples(pattern, ground) is None

    def test_with_existing_sub(self):
        x = Var("X")
        sub = {x: Const("a")}
        pattern = Triple(x, Const("b"), Const("c"))
        ground = Triple(Const("a"), Const("b"), Const("c"))
        result = unify_triples(pattern, ground, sub)
        assert result is not None

    def test_with_conflicting_existing_sub(self):
        x = Var("X")
        sub = {x: Const("WRONG")}
        pattern = Triple(x, Const("b"), Const("c"))
        ground = Triple(Const("a"), Const("b"), Const("c"))
        result = unify_triples(pattern, ground, sub)
        assert result is None


class TestMatchAllPremises:
    def test_empty_premises_returns_one_empty_sub(self):
        # Vacuously true — zero premises always match
        result = match_all_premises([], [])
        assert result == [{}]

    def test_single_premise_single_match(self):
        x = Var("X")
        pattern = Triple(x, Const("is"), Const("drug"))
        facts = [Triple(Const("metformin"), Const("is"), Const("drug"))]
        result = match_all_premises([pattern], facts)
        assert len(result) == 1
        assert result[0][x] == Const("metformin")

    def test_single_premise_multiple_matches(self):
        x = Var("X")
        pattern = Triple(x, Const("is"), Const("drug"))
        facts = [
            Triple(Const("metformin"), Const("is"), Const("drug")),
            Triple(Const("insulin"), Const("is"), Const("drug")),
        ]
        result = match_all_premises([pattern], facts)
        assert len(result) == 2

    def test_two_premises_shared_variable(self):
        x = Var("X")
        p1 = Triple(x, Const("is"), Const("drug"))
        p2 = Triple(x, Const("treats"), Const("diabetes"))
        facts = [
            Triple(Const("metformin"), Const("is"), Const("drug")),
            Triple(Const("metformin"), Const("treats"), Const("diabetes")),
            Triple(Const("insulin"), Const("is"), Const("drug")),
            Triple(Const("insulin"), Const("treats"), Const("diabetes")),
        ]
        result = match_all_premises([p1, p2], facts)
        assert len(result) == 2
        bound_values = {r[x].value for r in result}
        assert bound_values == {"metformin", "insulin"}

    def test_two_premises_no_match(self):
        x = Var("X")
        p1 = Triple(x, Const("is"), Const("drug"))
        p2 = Triple(x, Const("treats"), Const("cancer"))
        facts = [
            Triple(Const("metformin"), Const("is"), Const("drug")),
            Triple(Const("metformin"), Const("treats"), Const("diabetes")),
        ]
        result = match_all_premises([p1, p2], facts)
        assert result == []

    def test_shared_var_must_be_consistent(self):
        x = Var("X")
        p1 = Triple(x, Const("is"), Const("drug"))
        p2 = Triple(x, Const("is"), Const("vitamin"))
        facts = [
            Triple(Const("metformin"), Const("is"), Const("drug")),
            Triple(Const("vitc"), Const("is"), Const("vitamin")),
        ]
        # No single binding for X satisfies both
        result = match_all_premises([p1, p2], facts)
        assert result == []

    def test_no_facts_no_match(self):
        x = Var("X")
        pattern = Triple(x, Const("is"), Const("drug"))
        result = match_all_premises([pattern], [])
        assert result == []

    def test_ground_premise_matches_exactly(self):
        p = Triple(Const("a"), Const("b"), Const("c"))
        facts = [
            Triple(Const("a"), Const("b"), Const("c")),
            Triple(Const("x"), Const("y"), Const("z")),
        ]
        result = match_all_premises([p], facts)
        assert len(result) == 1
        assert result[0] == {}

    def test_three_premises_chain(self):
        x, y = Var("X"), Var("Y")
        p1 = Triple(x, Const("is_a"), Const("patient"))
        p2 = Triple(x, Const("has"), y)
        p3 = Triple(y, Const("is_a"), Const("condition"))
        facts = [
            Triple(Const("john"), Const("is_a"), Const("patient")),
            Triple(Const("john"), Const("has"), Const("diabetes")),
            Triple(Const("diabetes"), Const("is_a"), Const("condition")),
        ]
        result = match_all_premises([p1, p2, p3], facts)
        assert len(result) == 1
        assert result[0][x] == Const("john")
        assert result[0][y] == Const("diabetes")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])