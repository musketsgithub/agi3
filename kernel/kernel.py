"""
Symbolic Kernel — the ground truth executor.

Two logs:
  wm    — clean formal language lines, no probabilities. What models see.
  trace — full audit log with probabilities, derivations, rejections.

Key invariants:
- Every fact must be ground before admission
- Contradicting facts (same triple, different P) are rejected — first write wins
- Goals are session-scoped: each session has exactly one goal
- A goal must exist before any other step is admitted
- PRIMITIVE subject is programmatically constructed as arg1_op_arg2
- Forward chaining uses a worklist algorithm
- Joint probability tracks only the derivation chain leading to goal satisfaction
"""
from __future__ import annotations
import math
from typing import Optional
from dataclasses import dataclass, field

from .types import (
    Triple, Const, Var, Term,
    Fact, Rule, Primitive, PrimitiveOp,
    Subgoal, SubgoalType, Create, Given, Generate, Goal,
    ConstructType,
)
from .unification import (
    match_all_premises, apply_sub_triple,
    match_pattern_against_belief, unify_triples, Substitution,
)

# Provenance string for policy-proposed facts — used in session_stats filter
POLICY_PROVENANCE = "policy"


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

POLICY_PROVENANCE = "policy"  # derived_from value for policy-proposed facts


# ---------------------------------------------------------------------------
# Belief state entry
# ---------------------------------------------------------------------------

@dataclass
class BeliefEntry:
    triple: Triple
    p: float
    sigma2: float
    construct_type: ConstructType
    session_id: str = "root"
    derived_from: Optional[str] = None

    def wm_repr(self) -> str:
        """Clean formal language line — no probabilities."""
        return (f"{self.construct_type.value}({self.triple.subject}, "
                f"{self.triple.predicate}, {self.triple.obj})")

    def trace_repr(self) -> str:
        """Full audit line with probability."""
        return (f"{self.construct_type.value}({self.triple.subject}, "
                f"{self.triple.predicate}, {self.triple.obj})"
                f"  P={self.p:.3f}  σ={self.sigma2:.3f}")

    def __repr__(self):
        return self.trace_repr()


# ---------------------------------------------------------------------------
# Goal satisfaction result
# ---------------------------------------------------------------------------

@dataclass
class GoalResult:
    satisfied: bool
    matching_entry: Optional[BeliefEntry] = None
    binding: Optional[Substitution] = None
    joint_probability: float = 0.0
    max_sigma: float = 0.0

    def __repr__(self):
        if not self.satisfied:
            return "GoalResult(unsatisfied)"
        return (f"GoalResult(satisfied, P={self.matching_entry.p:.3f}, "
                f"joint={self.joint_probability:.4f}, "
                f"max_sigma={self.max_sigma:.4f})")


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------

class Kernel:
    """
    The symbolic kernel. Global belief state is shared across all subgoal sessions.
    """

    def __init__(self, session_id: str = "root"):
        self.session_id = session_id
        self.belief_state: list[BeliefEntry] = []
        self.rules: list[Rule] = []
        self.created_objects: set[str] = set()
        self.subgoals: dict[str, Subgoal] = {}
        self.goal: Optional[Goal] = None
        self.wm: list[str] = []        # clean lines — what models see
        self.trace: list[str] = []     # full audit log with probabilities
        self.rejected: list[str] = []
        self.generated_artifacts: dict[str, str] = {}
        self.session_children: dict[str, list[str]] = {session_id: []}
        self.session_goals: dict[str, str] = {}  # session_id -> repr(goal)

    def _wm(self, line: str):
        self.wm.append(line)

    def _trace(self, line: str):
        self.trace.append(line)

    def _both(self, wm_line: str, trace_line: str):
        self.wm.append(wm_line)
        self.trace.append(trace_line)

    # -----------------------------------------------------------------------
    # Belief state access
    # -----------------------------------------------------------------------

    def get_ground_triples(self) -> list[Triple]:
        return [e.triple for e in self.belief_state]

    def lookup(self, triple: Triple) -> Optional[BeliefEntry]:
        for entry in self.belief_state:
            if entry.triple == triple:
                return entry
        return None

    def _add_to_belief_state(self, entry: BeliefEntry) -> bool:
        existing = self.lookup(entry.triple)
        if existing is not None:
            if abs(existing.p - entry.p) > 1e-9 or abs(existing.sigma2 - entry.sigma2) > 1e-9:
                msg = (f"REJECTED contradiction: {entry.triple} "
                       f"existing P={existing.p:.3f} vs new P={entry.p:.3f}")
                self.rejected.append(msg)
                self._trace(msg)
            return False
        # Stamp session_id at admission time
        entry.session_id = self.session_id
        self.belief_state.append(entry)
        return True

    # -----------------------------------------------------------------------
    # Goal management
    # -----------------------------------------------------------------------

    def admit_goal(self, goal: Goal) -> bool:
        if self.goal is not None:
            msg = f"REJECTED: goal already set, cannot overwrite with {goal}"
            self.rejected.append(msg)
            self._trace(msg)
            return False
        self.goal = goal
        self.session_goals[self.session_id] = repr(goal)
        # Root session: GOAL(...), child sessions: SCOPE(id, GOAL(...))
        if self.session_id == "root":
            wm_line = repr(goal)
        else:
            wm_line = f"SCOPE({self.session_id}, {repr(goal)})"
        self._both(wm_line, repr(goal))
        return True

    def _require_goal(self, step_repr: str) -> bool:
        """
        Require goal before admitting most steps.
        CREATE is exempt — allowed before goal so policy can create
        an artifact and then reference it in the goal line.
        """
        if self.goal is None and not step_repr.startswith("CREATE("):
            msg = f"REJECTED (no goal set): {step_repr}"
            self.rejected.append(msg)
            self._trace(msg)
            return False
        return True

    # -----------------------------------------------------------------------
    # Admitting steps
    # -----------------------------------------------------------------------

    def admit_given(self, triple: Triple) -> Optional[BeliefEntry]:
        given = Given(triple)
        if not self._require_goal(repr(given)):
            return None
        entry = BeliefEntry(
            triple=triple, p=1.0, sigma2=0.0,
            construct_type=ConstructType.GIVEN,
            derived_from="user query",
        )
        if self._add_to_belief_state(entry):
            self._both(repr(given), repr(given))
            self._forward_chain_from(entry)
        return self.lookup(triple)

    def admit_fact(
        self,
        triple: Triple,
        p: float,
        sigma2: float,
        construct_type: ConstructType = ConstructType.FACT,
        provenance: str = POLICY_PROVENANCE,
    ) -> Optional[BeliefEntry]:
        if not self._require_goal(f"FACT{triple}"):
            return None
        if not triple.is_ground():
            raise ValueError(f"FACT must be ground, got {triple}")
        p = max(0.0, min(1.0, p))
        sigma2 = max(0.0, min(0.25, sigma2))
        entry = BeliefEntry(
            triple=triple, p=p, sigma2=sigma2,
            construct_type=construct_type,
            derived_from=provenance,
        )
        if self._add_to_belief_state(entry):
            self._both(entry.wm_repr(), entry.trace_repr())
            self._forward_chain_from(entry)
            return entry
        return self.lookup(triple)

    def admit_rule(self, rule: Rule) -> list[BeliefEntry]:
        if not self._require_goal(repr(rule)):
            return []
        rule.p = max(0.0, min(1.0, rule.p))
        rule.sigma2 = max(0.0, min(0.25, rule.sigma2))
        self.rules.append(rule)
        self._both(repr(rule), repr(rule))
        return self._fire_rule(rule)

    def admit_primitive(self, primitive: Primitive) -> Optional[BeliefEntry]:
        """
        Evaluate arithmetic. Subject is arg1_op_arg2.
        PRIMITIVE line goes to WM; derived FACT goes to both WM and trace.
        """
        if not self._require_goal(repr(primitive)):
            return None
        arg1_val = self._resolve_numeric(primitive.arg1)
        if arg1_val is None:
            msg = f"REJECTED PRIMITIVE: cannot resolve {primitive.arg1} to numeric"
            self.rejected.append(msg)
            self._trace(msg)
            return None
        arg2_val = self._resolve_numeric(primitive.arg2)
        if arg2_val is None:
            msg = f"REJECTED PRIMITIVE: cannot resolve {primitive.arg2} to numeric"
            self.rejected.append(msg)
            self._trace(msg)
            return None
        try:
            result_val = self._eval_op(primitive.op, arg1_val, arg2_val)
        except ZeroDivisionError:
            msg = "REJECTED PRIMITIVE: division by zero"
            self.rejected.append(msg)
            self._trace(msg)
            return None

        subject = f"{primitive.arg1}_{primitive.op.value.lower()}_{primitive.arg2}"
        triple = Triple(
            Const(subject),
            Const("approximately_equals"),
            Const(str(result_val)),
        )
        entry = BeliefEntry(
            triple=triple, p=1.0, sigma2=0.0,
            construct_type=ConstructType.FACT,
            derived_from=repr(primitive),
        )
        # PRIMITIVE operation goes to WM; derived FACT added below
        self._both(repr(primitive), repr(primitive))
        if self._add_to_belief_state(entry):
            self._both(entry.wm_repr(), entry.trace_repr())
            self._forward_chain_from(entry)
        return self.lookup(triple)

    def admit_create(self, create: Create) -> None:
        if self.goal is None and len(self.created_objects) >= 1:
            msg = "REJECTED: only one CREATE allowed before GOAL"
            self.rejected.append(msg)
            self._trace(msg)
            return
        if not self._require_goal(repr(create)):
            return
        if create.id in self.created_objects:
            msg = f"REJECTED: CREATE({create.id}) already exists"
            self.rejected.append(msg)
            self._trace(msg)
            return
        self.created_objects.add(create.id)
        self._both(repr(create), repr(create))

    def admit_subgoal(self, subgoal: Subgoal) -> None:
        if not self._require_goal(repr(subgoal)):
            return
        self.subgoals[subgoal.id] = subgoal
        self._both(repr(subgoal), repr(subgoal))

    def admit_leave(self) -> Optional[BeliefEntry]:
        """
        LEAVE — policy signals early exit from this session.
        Adds FACT(session_id, did, leave) to belief state so parent can see it.
        Not permitted in root session — no parent to return budget to.
        """
        if self.session_id == "root":
            msg = "REJECTED: cannot LEAVE root session"
            self.rejected.append(msg)
            self._trace(msg)
            return None
        if not self._require_goal("LEAVE"):
            return None
        triple = Triple(Const(self.session_id), Const("did"), Const("leave"))
        entry = BeliefEntry(
            triple=triple, p=1.0, sigma2=0.0,
            construct_type=ConstructType.LEAVE,
            derived_from="LEAVE",
        )
        if self._add_to_belief_state(entry):
            self._both(entry.wm_repr(), entry.trace_repr())
        return self.lookup(triple)

    def admit_generate(self, generate: Generate, generator_fn,
                       session_id: str = "session", question: str = "") -> Optional[BeliefEntry]:
        """
        GENERATE — kernel builds a ReasoningState snapshot and passes it to
        generator_fn, which uses format_wm() for consistent WM formatting.
        generator_fn signature: (id: str, state: ReasoningState) -> str
        """
        if not self._require_goal(repr(generate)):
            return None
        self._both(repr(generate), repr(generate))
        from session.state import ReasoningState
        state = ReasoningState.from_kernel(self, session_id, question)
        content = generator_fn(generate.id, state)
        self.generated_artifacts[generate.id] = content
        # Derive content fact
        subject = f"{generate.id}_content"
        triple = Triple(Const(subject), Const("is"), Const(content))
        entry = BeliefEntry(
            triple=triple, p=1.0, sigma2=0.0,
            construct_type=ConstructType.FACT,
            derived_from=f"GENERATE({generate.id})",
        )
        if self._add_to_belief_state(entry):
            self._both(entry.wm_repr(), entry.trace_repr())
            self._forward_chain_from(entry)
        return self.lookup(triple)

    # -----------------------------------------------------------------------
    # Worklist forward chaining
    # -----------------------------------------------------------------------

    def _fact_relevant_to_rule(self, triple: Triple, rule: Rule) -> bool:
        for prem in rule.premises:
            if unify_triples(prem, triple) is not None:
                return True
        return False

    def _forward_chain_from(self, seed: BeliefEntry) -> list[BeliefEntry]:
        worklist: list[BeliefEntry] = [seed]
        all_derived: list[BeliefEntry] = []
        while worklist:
            current = worklist.pop()
            for rule in self.rules:
                if not self._fact_relevant_to_rule(current.triple, rule):
                    continue
                for new_entry in self._fire_rule(rule):
                    all_derived.append(new_entry)
                    worklist.append(new_entry)
        return all_derived

    def _fire_rule(self, rule: Rule) -> list[BeliefEntry]:
        ground_triples = self.get_ground_triples()
        substitutions = match_all_premises(rule.premises, ground_triples)
        if not substitutions:
            return []

        derived = []
        for sub in substitutions:
            neg_satisfied = any(
                self.lookup(apply_sub_triple(neg, sub)) is not None
                for neg in rule.negated_premises
            )
            if neg_satisfied:
                continue

            conclusion = apply_sub_triple(rule.conclusion, sub)
            if not conclusion.is_ground():
                continue

            premise_entries = [
                self.lookup(apply_sub_triple(prem, sub))
                for prem in rule.premises
            ]
            premise_entries = [e for e in premise_entries if e]

            derived_p = rule.p
            for e in premise_entries:
                derived_p *= e.p

            # max propagates recursively — each premise's sigma2 already
            # reflects the max over its own derivation chain

            all_entries = [(rule.p, rule.sigma2)] + [(e.p, e.sigma2) for e in premise_entries]
            prod_p2 = math.prod(p ** 2 for p, _ in all_entries)
            prod_p2_plus_s2 = math.prod(p ** 2 + s2 for p, s2 in all_entries)
            derived_sigma2 = max(0.0, prod_p2_plus_s2 - prod_p2)

            new_entry = BeliefEntry(
                triple=conclusion,
                p=derived_p,
                sigma2=derived_sigma2,
                construct_type=ConstructType.FACT,
                derived_from=f"rule: {rule}",
            )
            if self._add_to_belief_state(new_entry):
                derived.append(new_entry)
                # WM: clean derived fact; trace: with probability + provenance
                self._wm(new_entry.wm_repr())
                self._trace(f"  ↳ {new_entry.trace_repr()}  via {repr(rule)}")
        return derived

    # -----------------------------------------------------------------------
    # Goal satisfaction
    # -----------------------------------------------------------------------

    def check_goal(self) -> GoalResult:
        if self.goal is None:
            return GoalResult(satisfied=False)

        goal = self.goal
        pattern = goal.triple
        ground_triples = self.get_ground_triples()

        if goal.negated:
            for entry in self.belief_state:
                if entry.construct_type == ConstructType.NEGATED_FACT:
                    subs = match_all_premises([pattern], [entry.triple])
                    if subs:
                        return GoalResult(
                            satisfied=True,
                            matching_entry=entry,
                            binding=subs[0],
                            joint_probability=entry.p,
                            max_sigma=entry.sigma2,
                        )
            return GoalResult(satisfied=False)

        matches = match_pattern_against_belief(pattern, ground_triples)
        if not matches:
            return GoalResult(satisfied=False)

        best_entry = None
        best_sub = None
        for sub in matches:
            ground_pattern = apply_sub_triple(pattern, sub)
            entry = self.lookup(ground_pattern)
            if entry and (best_entry is None or entry.p > best_entry.p):
                best_entry = entry
                best_sub = sub

        if best_entry is None:
            return GoalResult(satisfied=False)

        return GoalResult(
            satisfied=True,
            matching_entry=best_entry,
            binding=best_sub,
            joint_probability=best_entry.p,
            max_sigma=best_entry.sigma2,
        )

    def register_session(self, session_id: str, parent_id: str) -> None:
        """Register a new session as a child of parent_id."""
        if parent_id not in self.session_children:
            self.session_children[parent_id] = []
        self.session_children[parent_id].append(session_id)
        if session_id not in self.session_children:
            self.session_children[session_id] = []

    def _descendant_session_ids(self, session_id: str) -> set[str]:
        """DFS to collect session_id and all descendant session ids."""
        ids = {session_id}
        for child in self.session_children.get(session_id, []):
            ids |= self._descendant_session_ids(child)
        return ids

    def session_stats(self, session_id: str) -> tuple[float, float, int]:
        """
        Returns (joint_p, max_sigma, n_steps) for scored FACT entries in
        this session and all its descendants. Used as value function inputs.

        Only includes policy-proposed facts (derived_from == "policy") —
        derived facts already have their chain probability baked in via
        rule multiplication, so including them would double-count.
        """
        ids = self._descendant_session_ids(session_id)
        scored = [e for e in self.belief_state
                  if e.session_id in ids
                  and e.construct_type == ConstructType.FACT
                  and e.derived_from == POLICY_PROVENANCE]
        if not scored:
            return 1.0, 0.0, 0
        joint_p = math.prod(e.p for e in scored)

        prod_p2 = math.prod(e.p ** 2 for e in scored)
        prod_p2_plus_s2 = math.prod(e.p ** 2 + e.sigma2 for e in scored)
        path_sigma2 = max(0.0, prod_p2_plus_s2 - prod_p2)

        path_sigma = math.sqrt(path_sigma2)

        n_steps = len(scored)
        return joint_p, path_sigma, n_steps
    
    # -----------------------------------------------------------------------
    # Arithmetic helpers
    # -----------------------------------------------------------------------

    def _resolve_numeric(self, term: Term) -> Optional[float]:
        if isinstance(term, Var):
            return None
        try:
            return float(term.value)
        except ValueError:
            return None

    def _eval_op(self, op: PrimitiveOp, a: float, b: float) -> float:
        match op:
            case PrimitiveOp.ADD:      return a + b
            case PrimitiveOp.SUBTRACT: return a - b
            case PrimitiveOp.MULTIPLY: return a * b
            case PrimitiveOp.DIVIDE:
                if b == 0: raise ZeroDivisionError
                return a / b
            case PrimitiveOp.MOD:      return a % b
            case PrimitiveOp.EQ:       return float(a == b)
            case PrimitiveOp.LT:       return float(a < b)
            case PrimitiveOp.GT:       return float(a > b)
            case PrimitiveOp.LTE:      return float(a <= b)
            case PrimitiveOp.GTE:      return float(a >= b)

    # -----------------------------------------------------------------------
    # Debug
    # -----------------------------------------------------------------------

    def print_wm(self):
        print("\n=== WORKING MEMORY ===")
        for line in self.wm:
            print(f"  {line}")
        print("======================\n")

    def print_trace(self):
        print("\n=== TRACE ===")
        for line in self.trace:
            print(f"  {line}")
        if self.rejected:
            print("  --- REJECTED ---")
            for r in self.rejected:
                print(f"  {r}")
        print("=============\n")