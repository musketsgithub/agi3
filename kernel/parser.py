"""
Parser for the PNSR formal language.

Converts a single line of LLM output into a typed (tag, object) tuple.
Returns tuple[str, Any] where the tag is the construct name.

Comments (#) and blank lines return None.
Probability annotations (P=0.97) are stripped — scoring is done separately.
"""
from __future__ import annotations
import re
from typing import Optional, Any

from .types import (
    Var, Const, Triple, Term,
    Fact, Rule, Primitive, PrimitiveOp,
    Subgoal, SubgoalType, Create, Generate, Goal,
    ConstructType, ParsedStep,
)


class ParseError(Exception):
    pass


# ---------------------------------------------------------------------------
# Term and triple parsing
# ---------------------------------------------------------------------------

def parse_term(s: str) -> Term:
    s = s.strip()
    if s.startswith("?"):
        name = s[1:]
        if not name:
            raise ParseError(f"Empty variable name in: {s!r}")
        return Var(name)
    if not s:
        raise ParseError("Empty constant term")
    return Const(s)


def parse_triple_args(args_str: str) -> Triple:
    parts = [p.strip() for p in args_str.split(",", 2)]
    if len(parts) != 3:
        raise ParseError(f"Expected 3 parts in triple, got {len(parts)}: {args_str!r}")
    return Triple(parse_term(parts[0]), parse_term(parts[1]), parse_term(parts[2]))


# ---------------------------------------------------------------------------
# Rule parsing
# ---------------------------------------------------------------------------

def _split_and(s: str) -> list[str]:
    """Split on ' AND ' without splitting inside parentheses."""
    parts = []
    depth = 0
    current = []
    i = 0
    while i < len(s):
        if s[i] == '(':
            depth += 1
            current.append(s[i])
        elif s[i] == ')':
            depth -= 1
            current.append(s[i])
        elif depth == 0 and s[i:i+5].upper() == ' AND ':
            parts.append(''.join(current).strip())
            current = []
            i += 4
        else:
            current.append(s[i])
        i += 1
    if current:
        parts.append(''.join(current).strip())
    return parts


def _extract_triple_from_fact(s: str) -> Triple:
    s = s.strip()
    m = re.match(r'^(?:FACT|NEGATED_FACT|GIVEN)\s*\((.+)\)$', s, re.IGNORECASE)
    if not m:
        raise ParseError(f"Expected FACT(...) or similar, got: {s!r}")
    return parse_triple_args(m.group(1))


def parse_rule(inner: str) -> Rule:
    if "->" not in inner:
        raise ParseError(f"RULE missing '->': {inner!r}")

    lhs, rhs = inner.split("->", 1)
    lhs = lhs.strip()
    rhs = rhs.strip()

    conclusion = _extract_triple_from_fact(rhs)

    premises = []
    negated_premises = []

    for part in _split_and(lhs):
        part = part.strip()
        if part.upper().startswith("NOT "):
            negated_premises.append(_extract_triple_from_fact(part[4:].strip()))
        else:
            premises.append(_extract_triple_from_fact(part))

    return Rule(premises=premises, conclusion=conclusion,
                negated_premises=negated_premises, p=1.0)


# ---------------------------------------------------------------------------
# Primitive parsing
# ---------------------------------------------------------------------------

def _parse_primitive(inner: str) -> Primitive:
    """
    Parse: OP, arg1, arg2
    """
    parts = [p.strip() for p in inner.split(",")]
    if len(parts) != 3:
        raise ParseError(f"PRIMITIVE expects 3 args (OP, arg1, arg2), "
                         f"got {len(parts)}: {inner!r}")
    try:
        op = PrimitiveOp[parts[0].upper()]
    except KeyError:
        raise ParseError(f"Unknown PRIMITIVE op: {parts[0]!r}")
    arg1 = parse_term(parts[1])
    arg2 = parse_term(parts[2])
    return Primitive(op, arg1, arg2)


# ---------------------------------------------------------------------------
# Subgoal / Create helpers
# ---------------------------------------------------------------------------

def _parse_subgoal(inner: str) -> Subgoal:
    parts = [p.strip() for p in inner.split(",", 2)]
    if len(parts) != 3:
        raise ParseError(f"SUBGOAL expects 3 args: {inner!r}")
    try:
        sg_type = SubgoalType(parts[1].lower())
    except ValueError:
        raise ParseError(f"Unknown SUBGOAL type: {parts[1]!r}")
    return Subgoal(parts[0], sg_type, parts[2])


def _parse_create(inner: str) -> Create:
    return Create(inner.strip())


# ---------------------------------------------------------------------------
# Main parser
# ---------------------------------------------------------------------------

def _extract_inner(line: str) -> str:
    """Extract content inside the outermost parentheses."""
    try:
        start = line.index("(") + 1
    except ValueError:
        raise ParseError(f"No opening parenthesis found in: {line!r}")
    depth = 1
    i = start
    while i < len(line) and depth > 0:
        if line[i] == "(":
            depth += 1
        elif line[i] == ")":
            depth -= 1
        i += 1
    return line[start:i-1]


def _strip_annotations(line: str) -> str:
    """Remove P=0.97, σ=0.02, ← comments from line."""
    line = re.sub(r'\s+P=[\d.]+', '', line)
    line = re.sub(r'\s+σ[²2]?=[\d.]+', '', line)
    line = re.sub(r'\s+←.*$', '', line)
    return line.strip()


def parse_line(line: str) -> Optional[ParsedStep]:
    """
    Parse a single line of formal language.
    Returns (tag, object) tuple or None for blanks/comments.
    Raises ParseError on malformed input.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None

    line = _strip_annotations(line)
    if not line:
        return None

    upper = line.upper()

    if upper.startswith("GIVEN("):
        return ("GIVEN", parse_triple_args(_extract_inner(line)))

    elif upper.startswith("NEGATED_FACT("):
        return ("NEGATED_FACT", parse_triple_args(_extract_inner(line)))

    elif upper.startswith("FACT("):
        return ("FACT", parse_triple_args(_extract_inner(line)))

    elif upper.startswith("RULE("):
        return ("RULE", parse_rule(_extract_inner(line)))

    elif upper.startswith("PRIMITIVE("):
        return ("PRIMITIVE", _parse_primitive(_extract_inner(line)))

    elif upper.startswith("GOAL_NEGATED("):
        return ("GOAL_NEGATED", Goal(parse_triple_args(_extract_inner(line)), negated=True))

    elif upper.startswith("GOAL("):
        return ("GOAL", Goal(parse_triple_args(_extract_inner(line)), negated=False))

    elif upper.startswith("SUBGOAL("):
        return ("SUBGOAL", _parse_subgoal(_extract_inner(line)))

    elif upper.startswith("CREATE("):
        return ("CREATE", _parse_create(_extract_inner(line)))

    elif upper.startswith("GENERATE("):
        return ("GENERATE", Generate(_extract_inner(line).strip()))

    elif upper.startswith("SCOPE("):
        # SCOPE(id, GOAL(...)) — child session goal, informational only
        return ("SCOPE", _extract_inner(line))

    elif upper == "LEAVE":
        return ("LEAVE", None)

    elif upper == "COMMIT":
        return ("COMMIT", None)

    else:
        raise ParseError(f"Unknown construct: {line!r}")