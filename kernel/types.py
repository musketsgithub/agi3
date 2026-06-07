"""
Core types for the PNSR formal language.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Union, Any
from enum import Enum


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Var:
    """Logical variable — ?X, ?Y, ?Z"""
    name: str

    def __post_init__(self):
        if not self.name:
            raise ValueError("Var name cannot be empty")

    def __repr__(self):
        return f"?{self.name}"


@dataclass(frozen=True)
class Const:
    """Constant term — an atom like 'metformin' or 'stage_3_ckd'"""
    value: str

    def __post_init__(self):
        if not self.value:
            raise ValueError("Const value cannot be empty")

    def __repr__(self):
        return self.value


Term = Union[Var, Const]


# ---------------------------------------------------------------------------
# Triples
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Triple:
    """
    subject, predicate, object — the atomic unit of the belief state.
    Any of the three positions may be a Var for pattern matching.
    """
    subject: Term
    predicate: Term
    obj: Term

    def __repr__(self):
        return f"({self.subject}, {self.predicate}, {self.obj})"

    def is_ground(self) -> bool:
        return (isinstance(self.subject, Const) and
                isinstance(self.predicate, Const) and
                isinstance(self.obj, Const))


# ---------------------------------------------------------------------------
# Constructs
# ---------------------------------------------------------------------------

class ConstructType(Enum):
    GIVEN        = "GIVEN"
    FACT         = "FACT"
    NEGATED_FACT = "NEGATED_FACT"
    RULE         = "RULE"
    PRIMITIVE    = "PRIMITIVE"
    GOAL         = "GOAL"
    GOAL_NEGATED = "GOAL_NEGATED"
    SUBGOAL      = "SUBGOAL"
    CREATE       = "CREATE"
    GENERATE     = "GENERATE"
    LEAVE        = "LEAVE"


@dataclass
class Fact:
    """A scored triple — world knowledge or given context."""
    triple: Triple
    p: float = 1.0
    sigma2: float = 0.0
    construct_type: ConstructType = ConstructType.FACT

    def __repr__(self):
        return f"{self.construct_type.value}{self.triple}  P={self.p:.3f}  σ={self.sigma2:.3f}"


@dataclass
class Rule:
    """
    RULE(premise1 AND premise2 AND ... -> conclusion)
    premises: list of Triples (may contain Vars)
    conclusion: Triple (may contain Vars)
    negated_premises: list of Triples that must NOT be in belief state
    p: probability of the rule itself (scored if retrieved as world knowledge)
    sigma2: uncertainty in [0, 1]
    """
    premises: list[Triple]
    conclusion: Triple
    negated_premises: list[Triple] = field(default_factory=list)
    p: float = 1.0
    sigma2: float = 0.0

    @staticmethod
    def _fmt_triple(t) -> str:
        return f"FACT({t.subject}, {t.predicate}, {t.obj})"

    def __repr__(self):
        prems = " AND ".join(self._fmt_triple(p) for p in self.premises)
        if self.negated_premises:
            neg = " AND NOT ".join(self._fmt_triple(p) for p in self.negated_premises)
            prems = f"{prems} AND NOT {neg}"
        return f"RULE({prems} -> {self._fmt_triple(self.conclusion)})"


class PrimitiveOp(Enum):
    ADD      = "ADD"
    SUBTRACT = "SUBTRACT"
    MULTIPLY = "MULTIPLY"
    DIVIDE   = "DIVIDE"
    MOD      = "MOD"
    EQ       = "EQ"
    LT       = "LT"
    GT       = "GT"
    LTE      = "LTE"
    GTE      = "GTE"


@dataclass
class Primitive:
    """
    PRIMITIVE(OP, arg1, arg2)
    The kernel evaluates OP(arg1, arg2) and adds
    FACT(arg1_op_arg2, approximately_equals, result) to the belief state at P=1.0.
    Subject is programmatically constructed — no result name needed.
    """
    op: PrimitiveOp
    arg1: Term
    arg2: Term

    def __repr__(self):
        return f"PRIMITIVE({self.op.value}, {self.arg1}, {self.arg2})"


class SubgoalType(Enum):
    VERIFY  = "verify"
    PROPOSE = "propose"
    DO      = "do"


@dataclass
class Subgoal:
    """
    Subgoals have no probability themselves.
    Probability lives in FACT(id, will, work) and the connecting RULE.
    """
    id: str
    type: SubgoalType
    target: str
    content_triple: Optional[Triple] = None

    def __repr__(self):
        return f"SUBGOAL({self.id}, {self.type.value}, {self.target})"


@dataclass
class Create:
    id: str

    def __repr__(self):
        return f"CREATE({self.id})"


@dataclass
class Given:
    triple: Triple

    def __repr__(self):
        return f"GIVEN({self.triple.subject}, {self.triple.predicate}, {self.triple.obj})"


@dataclass
class Generate:
    id: str

    def __repr__(self):
        return f"GENERATE({self.id})"


@dataclass
class Goal:
    triple: Triple
    negated: bool = False

    def __repr__(self):
        tag = "GOAL_NEGATED" if self.negated else "GOAL"
        return f"{tag}{self.triple}"


# ParsedStep is a tuple of (construct_type_str, object)
ParsedStep = tuple[str, Any]

# Convenience union for kernel-internal use
Step = Union[Fact, Rule, Primitive, Subgoal, Create, Generate, Goal]