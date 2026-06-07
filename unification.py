"""
First-order unification for PNSR triples.

Implements Robinson unification over Triple patterns.
Variables (?X, ?Y, ?Z) unify with any Const term.
Constants only unify with identical constants.

Includes occurs check: if ?X -> t and ?X appears in t, unification fails
to prevent infinite loops.
"""
from __future__ import annotations
from typing import Optional
from .types import Term, Var, Const, Triple


Substitution = dict[Var, Term]


def occurs_in(var: Var, term: Term, sub: Substitution) -> bool:
    """Occurs check: does var appear in term under substitution?"""
    term = apply_sub(term, sub)
    if isinstance(term, Var):
        return term == var
    # Const — var cannot appear inside a constant
    return False


def apply_sub(term: Term, sub: Substitution) -> Term:
    """Apply a substitution to a term, following chains."""
    if isinstance(term, Var):
        if term in sub:
            return apply_sub(sub[term], sub)
        return term
    return term  # Const — no substitution


def apply_sub_triple(triple: Triple, sub: Substitution) -> Triple:
    return Triple(
        apply_sub(triple.subject, sub),
        apply_sub(triple.predicate, sub),
        apply_sub(triple.obj, sub),
    )


def unify_terms(t1: Term, t2: Term, sub: Substitution) -> Optional[Substitution]:
    """
    Unify two terms under existing substitution.
    Includes occurs check to prevent infinite loops.
    Returns extended substitution or None on failure.
    """
    t1 = apply_sub(t1, sub)
    t2 = apply_sub(t2, sub)

    if t1 == t2:
        return sub

    if isinstance(t1, Var):
        if occurs_in(t1, t2, sub):
            return None  # occurs check failed
        return {**sub, t1: t2}

    if isinstance(t2, Var):
        if occurs_in(t2, t1, sub):
            return None  # occurs check failed
        return {**sub, t2: t1}

    # Both constants but not equal
    return None


def unify_triples(
    pattern: Triple,
    ground: Triple,
    sub: Optional[Substitution] = None,
) -> Optional[Substitution]:
    """
    Unify a pattern triple (may contain Vars) against a ground triple.
    Returns substitution binding pattern vars to ground terms, or None.
    """
    if sub is None:
        sub = {}

    sub = unify_terms(pattern.subject, ground.subject, sub)
    if sub is None:
        return None

    sub = unify_terms(pattern.predicate, ground.predicate, sub)
    if sub is None:
        return None

    sub = unify_terms(pattern.obj, ground.obj, sub)
    return sub


def match_pattern_against_belief(
    pattern: Triple,
    belief_state: list[Triple],
    sub: Optional[Substitution] = None,
) -> list[Substitution]:
    """
    Find all ways to unify pattern against facts in the belief state.
    Returns list of substitutions (one per matching fact).
    """
    if sub is None:
        sub = {}
    results = []
    for fact in belief_state:
        result = unify_triples(pattern, fact, dict(sub))
        if result is not None:
            results.append(result)
    return results


def match_all_premises(
    premises: list[Triple],
    belief_state: list[Triple],
) -> list[Substitution]:
    """
    Find all substitutions that simultaneously satisfy all premises.
    Uses recursive backtracking over the premise list.
    """
    def recurse(remaining: list[Triple], current_sub: Substitution) -> list[Substitution]:
        if not remaining:
            return [current_sub]

        head, *tail = remaining
        head_applied = apply_sub_triple(head, current_sub)
        matches = match_pattern_against_belief(head_applied, belief_state, current_sub)

        results = []
        for sub in matches:
            results.extend(recurse(tail, sub))
        return results

    return recurse(premises, {})