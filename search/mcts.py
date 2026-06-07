"""
MCTS — Monte Carlo Tree Search for PNSR.

Flow:
1. MCTS runs from root until time budget exhausted
2. Policy can emit [COMMIT] on a goal-satisfying fact to pause search early
3. On COMMIT (or timeout): run pending subgoals as child MCTSs in order
4. Resume from current node with remaining budget
5. Steps 2-4 repeat until budget exhausted

Per-level: each session runs its own MCTS instance.
"""
from __future__ import annotations
import copy
import math
import time
import hashlib
from dataclasses import dataclass, field
from typing import Optional, Callable

from kernel import (
    Kernel, GoalResult,
    Triple, Rule, ConstructType,
    Subgoal, Generate,
    parse_line, ParseError,
)
from models import PNSRTrunk, PolicyHead, ValueHead, CostHead, ModelConfig
from session.state import ReasoningState


# ---------------------------------------------------------------------------
# Model skeletons — used when real models not provided
# ---------------------------------------------------------------------------

class PolicySkeleton:
    def propose(
        self, state: ReasoningState, k: int, remaining_budget: Optional[float] = None
    ) -> list[tuple[str, float, bool, Optional[float]]]:
        """
        Returns list of (candidate_line, token_probability, commit_flag, cost_estimate).
        cost_estimate is set only for SUBGOAL candidates (predicted total steps),
        None for all other candidates. Comes from cost head on same forward pass.
        """
        raise NotImplementedError


class ValueSkeleton:
    def evaluate(
        self,
        state: ReasoningState,
        joint_p: float,
        max_sigma: float,
        n_steps: int,
    ) -> float:
        raise NotImplementedError


class ProbabilitySkeleton:
    def score(
        self,
        state: ReasoningState,
        candidate,   # Triple or Rule
    ) -> tuple[float, float]:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _wm_hash(wm_lines: list[str]) -> str:
    return hashlib.md5("\n".join(wm_lines).encode()).hexdigest()


class ScoreCache:
    def __init__(self):
        self._cache: dict[tuple[str, str], tuple[float, float]] = {}

    def get(self, key: str, wm_hash: str) -> Optional[tuple[float, float]]:
        return self._cache.get((key, wm_hash))

    def set(self, key: str, wm_hash: str, score: tuple[float, float]):
        self._cache[(key, wm_hash)] = score


# ---------------------------------------------------------------------------
# MCTS Node
# ---------------------------------------------------------------------------

@dataclass
class MCTSNode:
    kernel_snapshot: dict  # plain dict copy of kernel.__dict__
    p_prior: float = 0.5
    q_value: float = 0.0
    n_visits: int = 0
    children: list["MCTSNode"] = field(default_factory=list)
    is_terminal: bool = False
    goal_result: Optional[GoalResult] = None
    pending_subgoals: list[Subgoal] = field(default_factory=list)
    subgoal_cost_estimates: list[float] = field(default_factory=list)  # parallel to pending_subgoals

    def ucb(self, parent_n: int, c: float = 1.4) -> float:
        if self.n_visits == 0:
            return float("inf")
        return (self.q_value +
                c * self.p_prior * math.sqrt(math.log(max(parent_n, 1)) / self.n_visits))

    def is_leaf(self) -> bool:
        return len(self.children) == 0


# ---------------------------------------------------------------------------
# MCTS Result
# ---------------------------------------------------------------------------

@dataclass
class MCTSResult:
    success: bool
    goal_result: Optional[GoalResult]
    best_kernel: Optional[dict]  # plain dict copy of kernel.__dict__
    best_joint_p: float = 0.0
    best_max_sigma: float = 1.0
    total_steps: int = 0
    time_elapsed: float = 0.0
    llm_calls_used: int = 0


# ---------------------------------------------------------------------------
# MCTS
# ---------------------------------------------------------------------------

class MCTS:
    """
    Per-level MCTS with time budget.

    COMMIT handling: when policy emits [COMMIT] on a goal-satisfying fact,
    search pauses, subgoals run, search resumes from current node.
    This repeats whenever COMMIT is emitted on a goal-satisfying fact.
    """

    def __init__(
        self,
        session_id: str,
        question: str,
        kernel: Kernel,
        policy,          # PolicySkeleton or PolicyHead
        value,           # ValueSkeleton or ValueHead
        probability,     # ProbabilitySkeleton
        max_llm_calls: int,
        k: int = 4,
        c: float = 1.4,
        budget_multiplier: float = 2.0,  # scales cost_estimate -> llm_calls
        child_mcts_factory: Optional[Callable] = None,
        on_generate: Optional[Callable] = None,
    ):
        self.session_id = session_id
        self.question = question
        self.kernel = kernel
        self.policy = policy
        self.value = value
        self.probability = probability
        self.max_llm_calls = max_llm_calls
        self.k = k
        self.c = c
        self.budget_multiplier = budget_multiplier
        self.child_mcts_factory = child_mcts_factory
        self.on_generate = on_generate
        self.cache = ScoreCache()

        self.root = MCTSNode(kernel_snapshot=copy.deepcopy(kernel.__dict__))
        self.best_result: Optional[MCTSResult] = None
        self.best_node: Optional[MCTSNode] = None
        self.current_node: MCTSNode = self.root
        self.total_steps = 0
        self.llm_calls_used = 0       # forward passes consumed
        self.commit_requested = False
        self.leave_requested = False

    def run(self) -> MCTSResult:
        start = time.time()

        resume_from = self.current_node
        while True:
            self._run_search(resume_from=resume_from)

            # Run subgoals if any pending on best node
            post_subgoal_node = None
            if self.best_node is not None and self.best_node.pending_subgoals:
                post_subgoal_node = self._run_subgoals(self.best_node)

            # Stop if budget exhausted, goal found, or LEAVE requested
            if self.llm_calls_used >= self.max_llm_calls:
                break
            if self.leave_requested:
                break
            if self.best_result is not None and not (
                self.best_node and self.best_node.pending_subgoals
            ):
                break

            # Resume from post-subgoal node if subgoals ran, else from current
            resume_from = post_subgoal_node if post_subgoal_node is not None else self.current_node
            self.commit_requested = False
        self.leave_requested = False

        elapsed = time.time() - start

        if self.best_result is None:
            import logging
            if self.kernel.goal is None:
                logging.warning(
                    "MCTS failed: no GOAL was proposed before budget exhausted. "
                    "This is a training failure — policy must always propose GOAL first."
                )
            else:
                logging.warning(
                    "MCTS failed: budget exhausted without satisfying goal."
                )
            return MCTSResult(
                success=False,
                goal_result=None,
                best_kernel=None,
                total_steps=self.total_steps,
                time_elapsed=elapsed,
                llm_calls_used=self.llm_calls_used,
            )

        if self.best_result.best_kernel is not None:
            self._restore_from_snapshot(self.best_result.best_kernel)
        self.best_result.total_steps = self.total_steps
        self.best_result.time_elapsed = elapsed
        self.best_result.llm_calls_used = self.llm_calls_used
        return self.best_result

    def _run_search(self, resume_from: Optional[MCTSNode] = None):
        """Run iterations until LLM call budget exhausted or COMMIT triggered."""
        start_node = resume_from
        while self.llm_calls_used < self.max_llm_calls:
            self._restore(start_node)
            node, path = self._select(start_node)
            value = self._expand_and_evaluate(node)
            self._backpropagate(path, value)
            self.current_node = node
            self.total_steps += 1
            if self.commit_requested or self.leave_requested:
                break
            if node.is_terminal:
                break

    def _select(self, node: MCTSNode, path: Optional[list[MCTSNode]] = None) -> tuple[MCTSNode, list[MCTSNode]]:
        """Walk tree selecting best child by UCB until leaf. Returns (leaf, path)."""
        if path is None:
            path = []
        path.append(node)
        self._restore(node)
        if node.is_leaf() or node.is_terminal:
            return node, path
        best = max(node.children, key=lambda c: c.ucb(node.n_visits, self.c))
        self._restore(best)
        return self._select(best, path)

    def _expand_and_evaluate(self, node: MCTSNode) -> float:
        """Expand leaf node, evaluate children, return best value."""
        self._restore(node)

        # Check terminal
        goal_result = self.kernel.check_goal()
        if goal_result.satisfied:
            node.is_terminal = True
            node.goal_result = goal_result
            self._update_best(node)
            return goal_result.joint_probability

        if not node.is_leaf():
            return node.q_value

        # Expand — policy returns (line, token_p, commit_flag)
        state = self._build_state()
        candidates = self.policy.propose(state, self.k)
        self.llm_calls_used += self.k  # k independent policy/value forward passes

        # Deduplicate
        seen = set()
        unique = []
        for raw, token_p, commit_flag, cost_est in candidates:
            if raw not in seen:
                seen.add(raw)
                unique.append((raw, token_p, commit_flag, cost_est))

        wm_h = _wm_hash(self.kernel.wm)
        best_value = 0.0
        # Snapshot parent state — all candidates must fork from same parent
        parent_snapshot = copy.deepcopy(self.kernel.__dict__)

        for raw, token_p, commit_flag, cost_est in unique:
            try:
                parsed = parse_line(raw)
            except ParseError:
                continue
            if parsed is None:
                continue

            tag, obj = parsed

            p_epistemic, sigma = self._score(tag, obj, state, wm_h)
            p_prior = token_p  # UCB prior — how good a move is this

            # Build child kernel — always fork from parent, not previous child
            self._restore_from_snapshot(parent_snapshot)
            child_kernel = Kernel.__new__(Kernel)
            child_kernel.__dict__ = copy.deepcopy(parent_snapshot)
            child_kernel.session_id = self.session_id

            child_subgoals = list(node.pending_subgoals)
            child_costs = list(node.subgoal_cost_estimates)
            if tag == "SUBGOAL":
                child_subgoals.append(obj)
                child_costs.append(cost_est if cost_est is not None else self.k * 10)

            self._admit(child_kernel, tag, obj, p_epistemic, sigma, state)

            # LEAVE — signal set after _admit handles kernel admission
            if tag == "LEAVE":
                self.leave_requested = True

            # Check if this step satisfies the goal AND has COMMIT flag
            if commit_flag:
                child_kernel.session_id = self.session_id
                goal_check = child_kernel.check_goal()
                if goal_check.satisfied:
                    self.commit_requested = True

            child = MCTSNode(
                kernel_snapshot=copy.deepcopy(child_kernel.__dict__),
                p_prior=p_prior,
                pending_subgoals=child_subgoals,
                subgoal_cost_estimates=child_costs,
            )

            self._restore(child)
            child_state = self._build_state()
            joint_p, max_sigma, n_steps = self.kernel.session_stats(self.session_id)
            v = self.value.evaluate(child_state, joint_p, max_sigma, n_steps)
            child.q_value = v
            child.n_visits = 0
            node.children.append(child)

            if v > best_value:
                best_value = v

        node.q_value = best_value
        return best_value

    def _backpropagate(self, path: list[MCTSNode], value: float):
        """Walk path from leaf to root updating Q values."""
        for node in reversed(path):
            node.q_value = (node.q_value * node.n_visits + value) / (node.n_visits + 1)
            node.n_visits += 1

    def _run_subgoals(self, node: MCTSNode) -> Optional[MCTSNode]:
        """
        Run pending subgoals as child MCTSs in order.
        Each child starts from the previous child's final kernel state.
        After all subgoals complete, creates a new MCTSNode and attaches
        it as a child of node. Returns the new node, or None if none ran.
        """
        if self.child_mcts_factory is None:
            return None
        self._restore(node)
        ran_any = False
        for subgoal, cost_est in zip(node.pending_subgoals, node.subgoal_cost_estimates):
            if self.llm_calls_used >= self.max_llm_calls:
                break
            child_calls = int(cost_est * self.budget_multiplier)
            child_calls = min(child_calls, self.max_llm_calls - self.llm_calls_used)
            child_result = self.child_mcts_factory(subgoal, self.kernel, child_calls)
            self.llm_calls_used += child_result.llm_calls_used
            ran_any = True

        if not ran_any:
            return None

        post_subgoal_node = MCTSNode(
            kernel_snapshot=copy.deepcopy(self.kernel.__dict__),
            p_prior=1.0,
        )
        node.children.append(post_subgoal_node)
        return post_subgoal_node

    def _score(self, tag: str, obj, state: ReasoningState, wm_h: str) -> tuple[float, float]:
        """Score with probability model. Structural steps get P=1.0, sigma=0.0."""
        if tag in ("GOAL", "GOAL_NEGATED", "GIVEN", "CREATE",
                   "SUBGOAL", "GENERATE", "PRIMITIVE", "LEAVE", "COMMIT", "SCOPE"):
            return 1.0, 0.0

        key = repr(obj)
        cached = self.cache.get(key, wm_h)
        if cached is not None:
            return cached

        if tag in ("FACT", "NEGATED_FACT", "RULE"):
            result = self.probability.score(state, obj)
            self.llm_calls_used += 1  # one probability model forward pass
        else:
            result = (0.9, 0.05)

        self.cache.set(key, wm_h, result)
        return result

    def _admit(self, kernel: Kernel, tag: str, obj, p: float, sigma: float,
               state: ReasoningState):
        if tag == "GOAL":
            kernel.admit_goal(obj)
        elif tag == "GOAL_NEGATED":
            kernel.admit_goal(obj)
        elif tag == "GIVEN":
            kernel.admit_given(obj.triple if hasattr(obj, "triple") else obj)
        elif tag == "FACT":
            kernel.admit_fact(obj, p, sigma)
        elif tag == "NEGATED_FACT":
            kernel.admit_fact(obj, p, sigma, construct_type=ConstructType.NEGATED_FACT)
        elif tag == "RULE":
            obj.p = p
            obj.sigma2 = sigma
            kernel.admit_rule(obj)
        elif tag == "PRIMITIVE":
            kernel.admit_primitive(obj)
        elif tag == "CREATE":
            kernel.admit_create(obj)
        elif tag == "SUBGOAL":
            kernel.admit_subgoal(obj)
        elif tag == "GENERATE":
            if self.on_generate:
                self.on_generate(obj, kernel, state)
        elif tag == "SCOPE":
            pass  # informational only — already in WM, never re-admitted
        elif tag == "LEAVE":
            kernel.admit_leave()

    def _restore(self, node: MCTSNode):
        self._restore_from_snapshot(node.kernel_snapshot)

    def _restore_from_snapshot(self, snapshot: dict):
        # snapshot is already a clean copy — just assign new deepcopy for isolation
        self.kernel.__dict__ = {k: copy.deepcopy(v) for k, v in snapshot.items()}

    def _build_state(self) -> ReasoningState:
        return ReasoningState.from_kernel(self.kernel, self.session_id, self.question)

    def _update_best(self, node: MCTSNode):
        if node.goal_result is None:
            return
        jp = node.goal_result.joint_probability
        ms = node.goal_result.max_sigma
        score = jp * (1 - ms)
        current_score = (0.0 if self.best_result is None else
                         self.best_result.best_joint_p * (1 - self.best_result.best_max_sigma))
        if score > current_score:
            self.best_result = MCTSResult(
                success=True,
                goal_result=node.goal_result,
                best_kernel=node.kernel_snapshot,  # already a plain dict copy
                best_joint_p=jp,
                best_max_sigma=ms,
            )
            self.best_node = node


# ---------------------------------------------------------------------------
# Child factory
# ---------------------------------------------------------------------------

def make_child_factory(
    policy,
    value,
    probability,
    k: int = 4,
    c: float = 1.4,
    budget_multiplier: float = 2.0,
    on_generate=None,
):
    """
    Returns a recursive child_mcts_factory for use with MCTS.
    The factory creates a child MCTS for each subgoal, passing itself
    as the child_mcts_factory so nesting works to arbitrary depth.
    """
    def factory(subgoal, kernel, max_llm_calls: int) -> MCTSResult:
        child = MCTS(
            session_id=subgoal.id,
            question=subgoal.target,
            kernel=kernel,
            policy=policy,
            value=value,
            probability=probability,
            max_llm_calls=max_llm_calls,
            k=k,
            c=c,
            budget_multiplier=budget_multiplier,
            child_mcts_factory=factory,  # recursive
            on_generate=on_generate,
        )
        return child.run()

    return factory


# ---------------------------------------------------------------------------
# Convenience entrypoint
# ---------------------------------------------------------------------------

def run_mcts(
    question: str,
    policy,
    value,
    probability,
    max_llm_calls: int = 100,
    k: int = 4,
    c: float = 1.4,
    budget_multiplier: float = 2.0,
    session_id: str = "root",
    on_generate: Optional[Callable] = None,
) -> MCTSResult:
    kernel = Kernel(session_id=session_id)
    factory = make_child_factory(
        policy=policy,
        value=value,
        probability=probability,
        k=k,
        c=c,
        budget_multiplier=budget_multiplier,
        on_generate=on_generate,
    )
    mcts = MCTS(
        session_id=session_id,
        question=question,
        kernel=kernel,
        policy=policy,
        value=value,
        probability=probability,
        max_llm_calls=max_llm_calls,
        k=k,
        c=c,
        budget_multiplier=budget_multiplier,
        child_mcts_factory=factory,
        on_generate=on_generate,
    )
    return mcts.run()