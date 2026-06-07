"""
Comprehensive tests for kernel/parser.py.
Focus: edge cases, malformed input, tricky parse scenarios.
"""
import pytest
from kernel.parser import (
    parse_line, parse_term, parse_triple_args, parse_rule,
    _split_and, _extract_inner, _strip_annotations, ParseError,
)
from kernel.types import (
    Var, Const, Triple, Rule, Primitive, PrimitiveOp,
    Subgoal, SubgoalType, Create, Generate, Goal,
)


# ---------------------------------------------------------------------------
# parse_term
# ---------------------------------------------------------------------------

class TestParseTerm:
    def test_const(self):
        assert parse_term("metformin") == Const("metformin")

    def test_var(self):
        assert parse_term("?X") == Var("X")

    def test_var_multi_char(self):
        assert parse_term("?Drug") == Var("Drug")

    def test_empty_var_raises(self):
        with pytest.raises(ParseError):
            parse_term("?")

    def test_empty_const_raises(self):
        with pytest.raises(ParseError):
            parse_term("")

    def test_whitespace_stripped(self):
        assert parse_term("  metformin  ") == Const("metformin")


# ---------------------------------------------------------------------------
# parse_triple_args
# ---------------------------------------------------------------------------

class TestParseTripleArgs:
    def test_basic(self):
        t = parse_triple_args("a, b, c")
        assert t == Triple(Const("a"), Const("b"), Const("c"))

    def test_with_vars(self):
        t = parse_triple_args("?X, is, drug")
        assert t.subject == Var("X")
        assert t.predicate == Const("is")
        assert t.obj == Const("drug")

    def test_object_with_underscores(self):
        t = parse_triple_args("a, is, stage_3_ckd")
        assert t.obj == Const("stage_3_ckd")

    def test_too_few_parts_raises(self):
        with pytest.raises(ParseError):
            parse_triple_args("a, b")

    def test_object_with_internal_comma_preserved(self):
        # split(",", 2) means object gets everything after second comma
        t = parse_triple_args("a, b, c,d")
        assert t.obj == Const("c,d")


# ---------------------------------------------------------------------------
# _split_and
# ---------------------------------------------------------------------------

class TestSplitAnd:
    def test_single(self):
        assert _split_and("FACT(a, b, c)") == ["FACT(a, b, c)"]

    def test_two_parts(self):
        result = _split_and("FACT(a, b, c) AND FACT(d, e, f)")
        assert len(result) == 2

    def test_nested_parens_not_split(self):
        # AND inside parens should not split
        result = _split_and("FACT(a AND b, c, d)")
        assert len(result) == 1

    def test_three_parts(self):
        result = _split_and("FACT(a, b, c) AND FACT(d, e, f) AND FACT(g, h, i)")
        assert len(result) == 3


# ---------------------------------------------------------------------------
# _strip_annotations
# ---------------------------------------------------------------------------

class TestStripAnnotations:
    def test_strips_p(self):
        result = _strip_annotations("FACT(a, b, c) P=0.97")
        assert "P=" not in result
        assert "FACT(a, b, c)" in result

    def test_strips_sigma(self):
        result = _strip_annotations("FACT(a, b, c) σ=0.02")
        assert "σ" not in result

    def test_strips_sigma2(self):
        result = _strip_annotations("FACT(a, b, c) σ2=0.02")
        assert "σ2" not in result

    def test_no_annotation_unchanged(self):
        result = _strip_annotations("FACT(a, b, c)")
        assert result == "FACT(a, b, c)"


# ---------------------------------------------------------------------------
# _extract_inner
# ---------------------------------------------------------------------------

class TestExtractInner:
    def test_simple(self):
        assert _extract_inner("FACT(a, b, c)") == "a, b, c"

    def test_nested(self):
        result = _extract_inner("RULE(FACT(a, b, c) -> FACT(d, e, f))")
        assert "FACT(a, b, c)" in result

    def test_no_paren_raises(self):
        with pytest.raises(ParseError):
            _extract_inner("NOPAREN")


# ---------------------------------------------------------------------------
# parse_line — main dispatch
# ---------------------------------------------------------------------------

class TestParseLine:
    def test_none_for_blank(self):
        assert parse_line("") is None
        assert parse_line("   ") is None

    def test_none_for_comment(self):
        assert parse_line("# this is a comment") is None

    def test_fact(self):
        tag, obj = parse_line("FACT(metformin, is, drug)")
        assert tag == "FACT"
        assert obj == Triple(Const("metformin"), Const("is"), Const("drug"))

    def test_fact_case_insensitive(self):
        tag, obj = parse_line("fact(metformin, is, drug)")
        assert tag == "FACT"

    def test_given(self):
        tag, obj = parse_line("GIVEN(patient, has, diabetes)")
        assert tag == "GIVEN"

    def test_negated_fact(self):
        tag, obj = parse_line("NEGATED_FACT(drug, is, safe)")
        assert tag == "NEGATED_FACT"

    def test_goal(self):
        tag, obj = parse_line("GOAL(verdict, is, correct)")
        assert tag == "GOAL"
        assert isinstance(obj, Goal)
        assert not obj.negated

    def test_goal_negated(self):
        tag, obj = parse_line("GOAL_NEGATED(drug, is, harmful)")
        assert tag == "GOAL_NEGATED"
        assert obj.negated

    def test_goal_negated_before_goal(self):
        # GOAL_NEGATED must be matched before GOAL since GOAL is a prefix
        tag, _ = parse_line("GOAL_NEGATED(a, b, c)")
        assert tag == "GOAL_NEGATED"

    def test_rule_simple(self):
        tag, obj = parse_line("RULE(FACT(a, is, drug) -> FACT(a, needs, rx))")
        assert tag == "RULE"
        assert isinstance(obj, Rule)
        assert len(obj.premises) == 1

    def test_rule_two_premises(self):
        tag, obj = parse_line(
            "RULE(FACT(a, is, drug) AND FACT(a, for, diabetes) -> FACT(a, is, firstline))"
        )
        assert len(obj.premises) == 2

    def test_rule_with_negation(self):
        tag, obj = parse_line(
            "RULE(FACT(a, is, drug) AND NOT FACT(a, is, banned) -> FACT(a, is, safe))"
        )
        assert len(obj.negated_premises) == 1

    def test_rule_with_variable(self):
        tag, obj = parse_line("RULE(FACT(?X, is, drug) -> FACT(?X, needs, rx))")
        assert obj.premises[0].subject == Var("X")
        assert obj.conclusion.subject == Var("X")

    def test_primitive(self):
        tag, obj = parse_line("PRIMITIVE(ADD, 3, 4)")
        assert tag == "PRIMITIVE"
        assert isinstance(obj, Primitive)
        assert obj.op == PrimitiveOp.ADD

    def test_primitive_unknown_op_raises(self):
        with pytest.raises(ParseError):
            parse_line("PRIMITIVE(BADOP, 3, 4)")

    def test_subgoal(self):
        tag, obj = parse_line("SUBGOAL(s1, verify, smoking causes cancer)")
        assert tag == "SUBGOAL"
        assert obj.id == "s1"
        assert obj.type == SubgoalType.VERIFY
        assert obj.target == "smoking causes cancer"

    def test_subgoal_unknown_type_raises(self):
        with pytest.raises(ParseError):
            parse_line("SUBGOAL(s1, badtype, something)")

    def test_create(self):
        tag, obj = parse_line("CREATE(verdict)")
        assert tag == "CREATE"
        assert isinstance(obj, Create)
        assert obj.id == "verdict"

    def test_generate(self):
        tag, obj = parse_line("GENERATE(verdict)")
        assert tag == "GENERATE"
        assert isinstance(obj, Generate)

    def test_leave(self):
        tag, obj = parse_line("LEAVE")
        assert tag == "LEAVE"
        assert obj is None

    def test_commit(self):
        tag, obj = parse_line("COMMIT")
        assert tag == "COMMIT"
        assert obj is None

    def test_scope(self):
        tag, obj = parse_line("SCOPE(s1, GOAL(v, is, c))")
        assert tag == "SCOPE"

    def test_unknown_raises(self):
        with pytest.raises(ParseError):
            parse_line("BADCONSTRUCT(a, b, c)")

    def test_annotation_stripped(self):
        tag, obj = parse_line("FACT(a, b, c) P=0.97 σ=0.02")
        assert tag == "FACT"
        assert obj == Triple(Const("a"), Const("b"), Const("c"))

    def test_score_raises(self):
        # SCORE was removed
        with pytest.raises(ParseError):
            parse_line("SCORE")

    def test_goal_with_var(self):
        tag, obj = parse_line("GOAL(?X, is, answer)")
        assert tag == "GOAL"
        assert obj.triple.subject == Var("X")

    def test_rule_missing_arrow_raises(self):
        with pytest.raises(ParseError):
            parse_line("RULE(FACT(a, b, c) FACT(d, e, f))")

    def test_fact_missing_args_raises(self):
        with pytest.raises(ParseError):
            parse_line("FACT(a, b)")


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])