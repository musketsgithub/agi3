"""
MCTS Integration Test — scripted mock models.

Uses deterministic WM-keyed policy mocks so assertions are exact.
No real model weights needed — tests plumbing, not model quality.

ScriptedPolicy keys on WM content: each entry fires when its trigger
substring appears in the current WM. This handles MCTS re-visiting
nodes from different tree paths without exhausting a sequential queue.

What this covers:
  - Simple session: goal satisfied, result.success=True
  - Budget exhaustion: result.success=False
  - Trajectory logging: entries, log_probs, values, remaining_budget
  - llm_calls_used accounting (policy calls + probability scoring calls)
  - Kernel isolation: branches don't share state
  - Kernel restored to best result after run()
  - COMMIT: early exit when policy emits COMMIT on goal-satisfying step
  - LEAVE: kernel rejects LEAVE from root; child session LEAVE admitted
  - Subgoal: pending_subgoals populated, child factory called with correct budget
  - Probability scoring: structural steps skip model, FACT/RULE call model
  - Score cache: same FACT in same WM not scored twice
  - best_result: highest jp*(1-ms) wins across multiple terminal nodes
  - remaining_budget: decreases correctly and is threaded into policy/value

Run from pnsr/ directory:
  python test_scripts/test_mcts.py
"""
from __future__ import annotations
import math
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kernel import Kernel, parse_line
from kernel.types import Triple, Const, Goal, ConstructType
from kernel.kernel import BeliefEntry
from search.mcts import MCTS, MCTSResult, MCTSNode, GoalResult, make_child_factory
from session.state import ReasoningState


# ---------------------------------------------------------------------------
# Mock models
# ---------------------------------------------------------------------------

class ScriptedPolicy:
    """
    WM-keyed scripted policy. Each entry is a 5-tuple:
      (wm_trigger, line, token_p, commit_flag, cost_est)

    On each call, fires the first unused entry whose wm_trigger appears
    in the current WM. wm_trigger=None matches any WM state.
    Falls back to a harmless no-op FACT if no entry matches (kernel
    will reject duplicates, so this is safe).

    Captures (state, remaining_budget) on each call for inspection.
    """
    def __init__(self, script: list[tuple]):
        self.script = list(script)
        self.calls: list[tuple[ReasoningState, float]] = []
        self._used: set[int] = set()

    def propose(
        self,
        state: ReasoningState,
        k: int,
        remaining_budget: float = 0.0,
    ) -> list[tuple[str, float, bool, Optional[float]]]:
        self.calls.append((state, remaining_budget))
        wm = state.format_wm()

        for i, entry in enumerate(self.script):
            if i in self._used:
                continue
            trigger, line, token_p, commit_flag, cost_est = entry
            if trigger is None or trigger in wm:
                self._used.add(i)
                return [(line, token_p, commit_flag, cost_est, "", [])] * k

        # Fallback: harmless no-op — kernel rejects duplicate triples
        return [("FACT(noop, is, noop)", 0.1, False, None, "", [])] * k

    @property
    def n_calls(self):
        return len(self.calls)


class FixedValue:
    """Returns a fixed value estimate. Captures calls for inspection."""
    def __init__(self, value: float = 0.5):
        self.value = value
        self.calls: list[tuple[ReasoningState, float]] = []

    def evaluate(self, state, joint_p, max_sigma, n_steps, remaining_budget=0.0):
        self.calls.append((state, remaining_budget))
        return self.value


class CountingProbability:
    """Counts calls, always returns (0.8, 0.1)."""
    def __init__(self):
        self.n_calls = 0

    def score(self, state, candidate):
        self.n_calls += 1
        return (0.8, 0.1)


class ScriptedProbability:
    """Returns (p, sigma) from a script; falls back to (0.8, 0.1)."""
    def __init__(self, script: list[tuple[float, float]] = None):
        self.script = list(script) if script else []
        self.n_calls = 0

    def score(self, state, candidate):
        self.n_calls += 1
        if self.script:
            return self.script.pop(0)
        return (0.8, 0.1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_mcts(
    policy, value, probability,
    question="Is X safe?",
    max_llm_calls=20,
    k=1,
    session_id="root",
    child_factory=None,
    on_generate=None,
):
    kernel = Kernel(session_id=session_id)
    return MCTS(
        session_id=session_id,
        question=question,
        kernel=kernel,
        policy=policy,
        value=value,
        probability=probability,
        max_llm_calls=max_llm_calls,
        k=k,
        child_mcts_factory=child_factory,
        on_generate=on_generate,
    )


def assert_wm_contains(kernel, substring):
    assert any(substring in line for line in kernel.wm), (
        f"Expected '{substring}' in WM.\nWM:\n" + "\n".join(kernel.wm)
    )


def assert_wm_not_contains(kernel, substring):
    assert not any(substring in line for line in kernel.wm), (
        f"Expected '{substring}' NOT in WM.\nWM:\n" + "\n".join(kernel.wm)
    )


# ---------------------------------------------------------------------------
# Test 1: Simple successful session
# ---------------------------------------------------------------------------

def test_simple_success():
    print("\n=== Test 1: Simple successful session ===")

    policy = ScriptedPolicy([
        (None,   "GOAL(verdict, is, safe)", 0.9, False, None),
        ("GOAL", "FACT(verdict, is, safe)", 0.8, False, None),
    ])
    value = FixedValue(0.6)
    prob = CountingProbability()

    mcts = make_mcts(policy, value, prob, max_llm_calls=20, k=1)
    result = mcts.run()

    assert result.success, "Expected success but got failure"
    assert result.best_joint_p > 0, f"joint_p should be > 0, got {result.best_joint_p}"
    assert result.llm_calls_used > 0, "llm_calls_used should be > 0"
    assert_wm_contains(mcts.kernel, "GOAL(verdict, is, safe)")
    assert_wm_contains(mcts.kernel, "FACT(verdict, is, safe)")

    print(f"  success={result.success}, joint_p={result.best_joint_p:.3f}")
    print(f"  llm_calls_used={result.llm_calls_used}")
    print("  ✓ Simple successful session")


# ---------------------------------------------------------------------------
# Test 2: Budget exhaustion
# ---------------------------------------------------------------------------

def test_budget_exhaustion():
    print("\n=== Test 2: Budget exhaustion ===")

    policy = ScriptedPolicy([
        (None,           "GOAL(verdict, is, safe)",         0.5, False, None),
        ("GOAL",         "FACT(unrelated, is, thing)",      0.5, False, None),
        ("unrelated",    "FACT(another, is, thing)",        0.5, False, None),
        ("another",      "FACT(yet_another, is, thing)",    0.5, False, None),
        ("yet_another",  "FACT(more, is, stuff)",           0.5, False, None),
    ])
    value = FixedValue(0.3)
    prob = CountingProbability()

    mcts = make_mcts(policy, value, prob, max_llm_calls=6, k=1)
    result = mcts.run()

    assert not result.success, "Expected failure (budget exhausted) but got success"
    # _run_search checks budget before expansion, so one expansion can push
    # slightly over max. Allow max + k as hard ceiling.
    assert result.llm_calls_used <= 6 + 1, (
        f"Used {result.llm_calls_used} — exceeded max_llm_calls+k ceiling of 7"
    )

    print(f"  success={result.success}, llm_calls_used={result.llm_calls_used}")
    print("  ✓ Budget exhaustion handled correctly")


# ---------------------------------------------------------------------------
# Test 3: Trajectory logging
# ---------------------------------------------------------------------------

def test_trajectory_logging():
    print("\n=== Test 3: Trajectory logging ===")

    p1, p2 = 0.7, 0.6
    policy = ScriptedPolicy([
        (None,   "GOAL(verdict, is, safe)", p1, False, None),
        ("GOAL", "FACT(verdict, is, safe)", p2, False, None),
    ])
    value = FixedValue(0.55)
    prob = CountingProbability()

    mcts = make_mcts(policy, value, prob, max_llm_calls=20, k=1)
    mcts.run()

    traj = mcts.trajectory
    assert len(traj) >= 2, f"Expected >=2 trajectory entries, got {len(traj)}"

    assert abs(traj[0].log_prob - math.log(p1)) < 1e-5, (
        f"traj[0].log_prob={traj[0].log_prob:.4f}, expected {math.log(p1):.4f}"
    )
    assert traj[0].value == 0.55, f"traj[0].value={traj[0].value}, expected 0.55"
    assert traj[0].cost_log_prob == 0.0, "GOAL step should have cost_log_prob=0.0"

    assert abs(traj[1].log_prob - math.log(p2)) < 1e-5, (
        f"traj[1].log_prob={traj[1].log_prob:.4f}, expected {math.log(p2):.4f}"
    )

    assert traj[0].remaining_budget > traj[1].remaining_budget, (
        f"remaining_budget did not decrease: "
        f"{traj[0].remaining_budget} -> {traj[1].remaining_budget}"
    )

    for entry in traj:
        assert entry.session_id == "root", (
            f"trajectory session_id={entry.session_id}, expected 'root'"
        )

    print(f"  {len(traj)} entries, log_probs={[round(e.log_prob,3) for e in traj]}")
    print(f"  remaining_budgets={[e.remaining_budget for e in traj]}")
    print("  ✓ Trajectory logging correct")


# ---------------------------------------------------------------------------
# Test 4: llm_calls_used accounting
# ---------------------------------------------------------------------------

def test_llm_calls_accounting():
    print("\n=== Test 4: llm_calls_used accounting ===")

    # GOAL: 1 policy call, 0 prob calls (structural)
    # FACT: 1 policy call, 1 prob call
    # Total: 2 policy + 1 prob = 3 llm_calls
    policy = ScriptedPolicy([
        (None,   "GOAL(verdict, is, safe)", 0.9, False, None),
        ("GOAL", "FACT(verdict, is, safe)", 0.8, False, None),
    ])
    value = FixedValue(0.5)
    prob = CountingProbability()

    mcts = make_mcts(policy, value, prob, max_llm_calls=20, k=1)
    result = mcts.run()

    assert prob.n_calls == 1, (
        f"Expected 1 prob call (FACT only), got {prob.n_calls}"
    )
    assert policy.n_calls == 2, (
        f"Expected 2 policy calls (GOAL + FACT), got {policy.n_calls}"
    )
    assert result.llm_calls_used == 3, (
        f"llm_calls_used={result.llm_calls_used}, expected 3"
    )

    print(f"  policy_calls={policy.n_calls}, prob_calls={prob.n_calls}")
    print(f"  llm_calls_used={result.llm_calls_used} (expected 3)")
    print("  ✓ llm_calls_used accounting correct")


# ---------------------------------------------------------------------------
# Test 5: Kernel isolation between branches
# ---------------------------------------------------------------------------

def test_kernel_isolation():
    print("\n=== Test 5: Kernel isolation between branches ===")

    call_count = [0]

    class BranchingPolicy:
        def propose(self, state, k, remaining_budget=0.0):
            call_count[0] += 1
            if call_count[0] == 1:
                return [("GOAL(verdict, is, safe)", 0.9, False, None, "", [])] * k
            elif call_count[0] == 2:
                return [
                    ("FACT(branch_a, is, true)", 0.7, False, None, "", []),
                    ("FACT(branch_b, is, true)", 0.6, False, None, "", []),
                ]
            else:
                return [("FACT(final, is, done)", 0.5, False, None, "", [])] * k

    mcts = make_mcts(BranchingPolicy(), FixedValue(0.5), CountingProbability(),
                     max_llm_calls=15, k=2)
    mcts.run()

    final_wm = mcts.kernel.wm
    has_a = any("branch_a" in line for line in final_wm)
    has_b = any("branch_b" in line for line in final_wm)

    assert not (has_a and has_b), (
        f"Both branch_a and branch_b in final WM — kernel isolation broken.\n"
        f"WM:\n" + "\n".join(final_wm)
    )

    print(f"  branch_a={has_a}, branch_b={has_b} (only one allowed)")
    print("  ✓ Kernel isolation correct")


# ---------------------------------------------------------------------------
# Test 6: COMMIT triggers early exit
# ---------------------------------------------------------------------------

def test_commit_early_exit():
    print("\n=== Test 6: COMMIT triggers early exit ===")

    policy = ScriptedPolicy([
        (None,   "GOAL(verdict, is, safe)", 0.9, False, None),
        ("GOAL", "FACT(verdict, is, safe)", 0.8, True,  None),  # COMMIT
        # These should NOT fire if COMMIT works
        ("FACT(verdict", "FACT(extra, is, stuff)", 0.5, False, None),
        ("extra",        "FACT(more, is, stuff)",  0.5, False, None),
    ])
    value = FixedValue(0.5)
    prob = CountingProbability()

    mcts = make_mcts(policy, value, prob, max_llm_calls=50, k=1)
    result = mcts.run()

    assert result.success, "Expected success after COMMIT"
    assert policy.n_calls <= 2, (
        f"Policy called {policy.n_calls} times — COMMIT did not stop search early"
    )
    assert 2 not in policy._used and 3 not in policy._used, (
        "Extra script entries were consumed — COMMIT did not stop search"
    )

    print(f"  policy_calls={policy.n_calls}")
    print("  ✓ COMMIT triggered early exit correctly")


# ---------------------------------------------------------------------------
# Test 7: LEAVE from root is rejected
# ---------------------------------------------------------------------------

def test_leave_root_rejected():
    print("\n=== Test 7: LEAVE from root session rejected ===")

    policy = ScriptedPolicy([
        (None,   "GOAL(verdict, is, safe)", 0.9, False, None),
        ("GOAL", "LEAVE",                   0.5, False, None),
        # After LEAVE rejected, continue to satisfy goal
        ("GOAL", "FACT(verdict, is, safe)", 0.8, False, None),
    ])
    value = FixedValue(0.5)
    prob = CountingProbability()

    mcts = make_mcts(policy, value, prob, max_llm_calls=20, k=1)
    mcts.run()

    assert_wm_not_contains(mcts.kernel, "did, leave")
    print("  ✓ LEAVE from root correctly rejected by kernel")


# ---------------------------------------------------------------------------
# Test 8: LEAVE from child session admitted
# ---------------------------------------------------------------------------

def test_leave_child_admitted():
    print("\n=== Test 8: LEAVE from child session admitted ===")

    # We test LEAVE admission directly — spin up a child MCTS manually
    # and verify the kernel records FACT(child_id, did, leave).
    # This bypasses the subgoal execution path and tests kernel admission directly.
    leave_admitted = [False]

    child_kernel = Kernel(session_id="s1")
    child_policy = ScriptedPolicy([
        (None,   "GOAL(child_verdict, is, done)", 0.9, False, None),
        ("GOAL", "LEAVE",                         0.5, False, None),
    ])
    child_mcts = MCTS(
        session_id="s1",
        question="verify something",
        kernel=child_kernel,
        policy=child_policy,
        value=FixedValue(0.3),
        probability=CountingProbability(),
        max_llm_calls=10,
        k=1,
    )
    child_mcts.run()

    # LEAVE should have admitted FACT(s1, did, leave) to the kernel WM
    if any("did, leave" in line for line in child_kernel.wm):
        leave_admitted[0] = True

    assert leave_admitted[0], (
        "LEAVE was not admitted in child session WM.\n"
        "WM:\n" + "\n".join(child_kernel.wm)
    )
    # Verify the belief state also contains the leave fact
    leave_facts = [
        e for e in child_kernel.belief_state
        if str(e.triple.predicate) == "did"
        and str(e.triple.obj) == "leave"
    ]
    assert len(leave_facts) == 1, (
        f"Expected 1 leave fact in belief state, got {len(leave_facts)}"
    )
    # Verify LEAVE is rejected from root
    root_kernel = Kernel(session_id="root")
    root_policy = ScriptedPolicy([
        (None,   "GOAL(x, is, y)", 0.9, False, None),
        ("GOAL", "LEAVE",          0.5, False, None),
    ])
    root_mcts = MCTS(
        session_id="root", question="test", kernel=root_kernel,
        policy=root_policy, value=FixedValue(0.5),
        probability=CountingProbability(), max_llm_calls=10, k=1,
    )
    root_mcts.run()
    assert not any("did, leave" in line for line in root_kernel.wm), (
        "LEAVE should be rejected from root session but was admitted"
    )

    print("  ✓ LEAVE correctly admitted in child session")
    print("  ✓ LEAVE correctly rejected from root session")


# ---------------------------------------------------------------------------
# Test 9: Structural steps skip probability model
# ---------------------------------------------------------------------------

def test_structural_steps_skip_prob():
    print("\n=== Test 9: Structural steps skip probability model ===")

    policy = ScriptedPolicy([
        (None,   "GOAL(verdict, is, safe)",         0.9, False, None),
        ("GOAL", "GIVEN(patient, has, ckd)",         0.8, False, None),
        ("ckd",  "FACT(verdict, is, safe)",          0.7, False, None),
    ])
    value = FixedValue(0.5)
    prob = CountingProbability()

    mcts = make_mcts(policy, value, prob, max_llm_calls=20, k=1)
    mcts.run()

    # GOAL + GIVEN are structural → 0 prob calls each
    # FACT → 1 prob call
    assert prob.n_calls == 1, (
        f"Expected 1 prob call (FACT only), got {prob.n_calls}. "
        f"GOAL and GIVEN should not call probability model."
    )

    print(f"  prob_calls={prob.n_calls} (expected 1)")
    print("  ✓ Structural steps correctly skip probability model")


# ---------------------------------------------------------------------------
# Test 10: Score cache prevents double-scoring
# ---------------------------------------------------------------------------

def test_score_cache():
    print("\n=== Test 10: Score cache prevents double-scoring ===")

    call_count = [0]

    class SameFACTPolicy:
        def propose(self, state, k, remaining_budget=0.0):
            call_count[0] += 1
            if call_count[0] == 1:
                return [("GOAL(verdict, is, safe)", 0.9, False, None, "", [])] * k
            return [("FACT(verdict, is, safe)", 0.7, False, None, "", [])] * k

    mcts = make_mcts(SameFACTPolicy(), FixedValue(0.5), CountingProbability(),
                     max_llm_calls=20, k=2)
    prob = mcts.probability
    mcts.run()

    # k=2 returns same FACT twice → deduped to 1 candidate → 1 prob call
    assert prob.n_calls == 1, (
        f"Expected 1 prob call (cache should prevent double-scoring), got {prob.n_calls}"
    )

    print(f"  prob_calls={prob.n_calls} (expected 1 — cache hit on duplicate)")
    print("  ✓ Score cache prevents double-scoring")


# ---------------------------------------------------------------------------
# Test 11: best_result tracks highest jp*(1-ms)
# ---------------------------------------------------------------------------

def test_best_result_tracking():
    print("\n=== Test 11: best_result tracks highest jp*(1-ms) ===")

    kernel = Kernel(session_id="root")
    mcts = MCTS(
        session_id="root", question="test", kernel=kernel,
        policy=ScriptedPolicy([]), value=FixedValue(0.5),
        probability=CountingProbability(), max_llm_calls=10, k=1,
    )

    def make_node(jp, ms):
        triple = Triple(Const("verdict"), Const("is"), Const("safe"))
        entry = BeliefEntry(triple=triple, p=jp, sigma2=ms, construct_type=ConstructType.FACT)
        gr = GoalResult(satisfied=True, matching_entry=entry,
                        joint_probability=jp, max_sigma=ms)
        return MCTSNode(kernel_snapshot={}, goal_result=gr)

    node_a = make_node(jp=0.9,  ms=0.1)   # score = 0.81
    node_b = make_node(jp=0.5,  ms=0.5)   # score = 0.25
    node_c = make_node(jp=0.95, ms=0.05)  # score = 0.9025

    mcts._update_best(node_a)
    assert abs(mcts.best_result.best_joint_p - 0.9) < 1e-6

    mcts._update_best(node_b)
    assert abs(mcts.best_result.best_joint_p - 0.9) < 1e-6, (
        "best_result updated to lower-quality node"
    )

    mcts._update_best(node_c)
    assert abs(mcts.best_result.best_joint_p - 0.95) < 1e-6, (
        "best_result not updated to better node"
    )

    print(f"  scores: a={0.9*0.9:.3f}, b={0.5*0.5:.3f}, c={0.95*0.95:.4f}")
    print("  ✓ best_result correctly tracks highest jp*(1-ms)")


# ---------------------------------------------------------------------------
# Test 12: remaining_budget threaded into policy and value
# ---------------------------------------------------------------------------

def test_remaining_budget_threading():
    print("\n=== Test 12: remaining_budget threaded correctly ===")

    policy = ScriptedPolicy([
        (None,   "GOAL(verdict, is, safe)", 0.9, False, None),
        ("GOAL", "FACT(verdict, is, safe)", 0.8, False, None),
    ])
    value = FixedValue(0.5)
    prob = CountingProbability()
    max_calls = 20

    mcts = make_mcts(policy, value, prob, max_llm_calls=max_calls, k=1)
    mcts.run()

    assert len(policy.calls) >= 2
    budgets = [b for _, b in policy.calls]

    assert budgets[0] == float(max_calls), (
        f"First call budget={budgets[0]}, expected {float(max_calls)}"
    )
    for i in range(1, len(budgets)):
        assert budgets[i] <= budgets[i-1], (
            f"Budget increased: {budgets[i-1]} -> {budgets[i]}"
        )

    first_state = policy.calls[0][0]
    assert first_state.remaining_budget == float(max_calls), (
        f"ReasoningState.remaining_budget={first_state.remaining_budget}, "
        f"expected {float(max_calls)}"
    )

    print(f"  budgets across calls: {budgets}")
    print("  ✓ remaining_budget decreases and is in ReasoningState")


# ---------------------------------------------------------------------------
# Test 13: Subgoal plumbing
# ---------------------------------------------------------------------------

def test_subgoal_plumbing():
    print("\n=== Test 13: Subgoal plumbing ===")

    # For _run_subgoals to fire, best_node must be terminal (goal satisfied)
    # AND have pending_subgoals. This happens when a single path both admits
    # a SUBGOAL and directly satisfies the goal in the same branch.
    # Script: GOAL -> SUBGOAL (adds to node pending_subgoals) -> FACT that satisfies goal.
    # The terminal node has pending_subgoals=[s1], so _run_subgoals fires.
    child_calls = []

    def child_factory(subgoal, kernel, max_llm_calls):
        child_calls.append({
            "id": subgoal.id,
            "type": subgoal.type.value,
            "target": subgoal.target,
            "max_llm_calls": max_llm_calls,
        })
        return MCTSResult(
            success=True, goal_result=None, best_kernel=None,
            best_joint_p=0.9, best_max_sigma=0.1, llm_calls_used=3,
        )

    policy = ScriptedPolicy([
        (None,      "GOAL(verdict, is, safe)",                0.9, False, None),
        ("GOAL",    "SUBGOAL(s1, verify, something_complex)", 0.7, False, 8.0),
        ("SUBGOAL", "FACT(verdict, is, safe)",                0.8, False, None),
    ])

    kernel = Kernel(session_id="root")
    mcts = MCTS(
        session_id="root", question="test", kernel=kernel,
        policy=policy, value=FixedValue(0.5), probability=CountingProbability(),
        max_llm_calls=40, k=1, child_mcts_factory=child_factory,
    )
    mcts.run()

    assert len(child_calls) >= 1, (
        "Child factory never called — _run_subgoals did not fire. "
        "best_node may not have had pending_subgoals."
    )
    call = child_calls[0]
    assert call["id"] == "s1",                   f"id={call['id']}, expected s1"
    assert call["type"] == "verify",              f"type={call['type']}, expected verify"
    assert call["target"] == "something_complex", f"target={call['target']}"
    # cost_est=8.0, budget_multiplier=2.0 (default) -> 16 calls
    assert call["max_llm_calls"] == 16, (
        f"max_llm_calls={call['max_llm_calls']}, expected 16 (8.0 * 2.0)"
    )

    print(f"  child call: {call}")
    print("  ✓ Subgoal plumbing correct — child factory called with right args")


# ---------------------------------------------------------------------------
# Test 14: PRIMITIVE skips probability model
# ---------------------------------------------------------------------------

def test_primitive_skips_prob():
    print("\n=== Test 14: PRIMITIVE skips probability model ===")

    policy = ScriptedPolicy([
        (None,           "GOAL(result, is, big)",                                              0.9, False, None),
        ("GOAL",         "PRIMITIVE(GT, 100, 50)",                                             0.8, False, None),
        ("approximately","RULE(FACT(100_gt_50, approximately_equals, 1.0) -> FACT(result, is, big))", 0.7, False, None),
    ])
    value = FixedValue(0.5)
    prob = CountingProbability()

    mcts = make_mcts(policy, value, prob, max_llm_calls=20, k=1)
    mcts.run()

    # GOAL + PRIMITIVE are structural → 0 prob calls
    # RULE → 1 prob call
    assert prob.n_calls == 1, (
        f"Expected 1 prob call (RULE only), got {prob.n_calls}"
    )
    assert_wm_contains(mcts.kernel, "approximately_equals")

    print(f"  prob_calls={prob.n_calls} (expected 1)")
    print("  ✓ PRIMITIVE correctly skips probability model, result in WM")


# ---------------------------------------------------------------------------
# Test 15: Kernel restored to best state after run()
# ---------------------------------------------------------------------------

def test_kernel_restored_after_run():
    print("\n=== Test 15: Kernel restored to best state after run() ===")

    policy = ScriptedPolicy([
        (None,   "GOAL(verdict, is, safe)", 0.9, False, None),
        ("GOAL", "FACT(verdict, is, safe)", 0.8, False, None),
    ])
    mcts = make_mcts(policy, FixedValue(0.5), CountingProbability(),
                     max_llm_calls=20, k=1)
    result = mcts.run()

    assert result.success
    assert_wm_contains(mcts.kernel, "GOAL(verdict, is, safe)")
    assert_wm_contains(mcts.kernel, "FACT(verdict, is, safe)")

    matching = [
        e for e in mcts.kernel.belief_state
        if str(e.triple.subject) == "verdict"
        and str(e.triple.predicate) == "is"
        and str(e.triple.obj) == "safe"
    ]
    assert len(matching) == 1, (
        f"Expected 1 belief entry for verdict/is/safe, got {len(matching)}"
    )

    print("  ✓ Kernel correctly restored to best terminal state after run()")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

TESTS = [
    test_simple_success,
    test_budget_exhaustion,
    test_trajectory_logging,
    test_llm_calls_accounting,
    test_kernel_isolation,
    test_commit_early_exit,
    test_leave_root_rejected,
    test_leave_child_admitted,
    test_structural_steps_skip_prob,
    test_score_cache,
    test_best_result_tracking,
    test_remaining_budget_threading,
    test_subgoal_plumbing,
    test_primitive_skips_prob,
    test_kernel_restored_after_run,
]

def run(verbose=True) -> bool:
    passed = 0
    failed = 0
    for test in TESTS:
        try:
            test()
            passed += 1
        except Exception as e:
            failed += 1
            if verbose:
                print(f"  FAILED: {e}")
                import traceback
                traceback.print_exc()
    if verbose:
        print(f"\nResults: {passed} passed, {failed} failed")
    return failed == 0

if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)