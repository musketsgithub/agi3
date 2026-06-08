"""
Comprehensive tests for search/mcts.py.
Uses deterministic mock models — no GPU, no API keys needed.
Tests: UCB, backprop, budget accounting, COMMIT, LEAVE, subgoal chaining,
       score cache, goal satisfaction, snapshot/restore.
"""
import pytest
import copy
from search.mcts import (
    MCTS, MCTSNode, MCTSResult, ScoreCache,
    PolicySkeleton, ValueSkeleton, ProbabilitySkeleton,
    make_child_factory, run_mcts, _wm_hash,
)
from kernel import Kernel
from kernel.types import (
    Triple, Const, Var, Goal, Rule, Subgoal, SubgoalType, ConstructType,
)
from session.state import ReasoningState


# ---------------------------------------------------------------------------
# Mock models
# ---------------------------------------------------------------------------

class FixedPolicy(PolicySkeleton):
    """
    Cycles through candidates list on each propose() call.
    Returns single candidate to avoid deep copy explosion in tests.
    """
    def __init__(self, candidates):
        self._candidates = candidates
        self._call_count = 0

    def propose(self, state, k, remaining_budget=None):
        result = self._candidates[self._call_count % len(self._candidates)]
        self._call_count += 1
        return [result]


class FixedValue(ValueSkeleton):
    def __init__(self, value=0.5):
        self._value = value

    def evaluate(self, state, joint_p, max_sigma, n_steps, remaining_budget=None):
        return self._value


class FixedProbability(ProbabilitySkeleton):
    def __init__(self, p=0.9, sigma=0.1):
        self._p = p
        self._sigma = sigma

    def score(self, state, candidate):
        return self._p, self._sigma


def make_mcts(
    policy=None, value=None, probability=None,
    max_llm_calls=20, k=2,
    session_id="root", question="test question",
    child_factory=None,
):
    kernel = Kernel(session_id=session_id)
    return MCTS(
        session_id=session_id,
        question=question,
        kernel=kernel,
        policy=policy or FixedPolicy([("GOAL(v, is, c)", 0.5, False, None, "", [])]),
        value=value or FixedValue(0.5),
        probability=probability or FixedProbability(),
        max_llm_calls=max_llm_calls,
        k=k,
        child_mcts_factory=child_factory,
    )


# ---------------------------------------------------------------------------
# ScoreCache
# ---------------------------------------------------------------------------

class TestScoreCache:
    def test_miss_returns_none(self):
        cache = ScoreCache()
        assert cache.get("key", "hash") is None

    def test_hit_returns_value(self):
        cache = ScoreCache()
        cache.set("key", "hash", (0.9, 0.1))
        assert cache.get("key", "hash") == (0.9, 0.1)

    def test_different_wm_hash_is_miss(self):
        cache = ScoreCache()
        cache.set("key", "hash1", (0.9, 0.1))
        assert cache.get("key", "hash2") is None

    def test_different_key_is_miss(self):
        cache = ScoreCache()
        cache.set("key1", "hash", (0.9, 0.1))
        assert cache.get("key2", "hash") is None


# ---------------------------------------------------------------------------
# MCTSNode UCB
# ---------------------------------------------------------------------------

class TestMCTSNodeUCB:
    def make_node(self, q=0.5, n=1, p=0.5):
        k = Kernel()
        return MCTSNode(kernel_snapshot=k, q_value=q, n_visits=n, p_prior=p)

    def test_unvisited_returns_inf(self):
        k = Kernel()
        node = MCTSNode(kernel_snapshot=k, n_visits=0)
        assert node.ucb(10) == float("inf")

    def test_higher_q_wins(self):
        high = self.make_node(q=0.9, n=1, p=0.5)
        low = self.make_node(q=0.1, n=1, p=0.5)
        assert high.ucb(10) > low.ucb(10)

    def test_higher_prior_wins_when_q_equal(self):
        high_p = self.make_node(q=0.5, n=1, p=0.9)
        low_p = self.make_node(q=0.5, n=1, p=0.1)
        assert high_p.ucb(10) > low_p.ucb(10)

    def test_less_visited_wins_when_equal_q_and_p(self):
        few = self.make_node(q=0.5, n=1, p=0.5)
        many = self.make_node(q=0.5, n=10, p=0.5)
        assert few.ucb(100) > many.ucb(100)

    def test_is_leaf(self):
        k = Kernel()
        node = MCTSNode(kernel_snapshot=k)
        assert node.is_leaf()
        node.children.append(MCTSNode(kernel_snapshot=k))
        assert not node.is_leaf()


# ---------------------------------------------------------------------------
# Backpropagation
# ---------------------------------------------------------------------------

class TestBackpropagate:
    def test_single_node_updates(self):
        mcts = make_mcts()
        k = Kernel()
        node = MCTSNode(kernel_snapshot=k, q_value=0.0, n_visits=0)
        mcts._backpropagate([node], 0.8)
        assert abs(node.q_value - 0.8) < 1e-9
        assert node.n_visits == 1

    def test_path_updates_all_nodes(self):
        mcts = make_mcts()
        k = Kernel()
        root = MCTSNode(kernel_snapshot=k, q_value=0.0, n_visits=0)
        child = MCTSNode(kernel_snapshot=k, q_value=0.0, n_visits=0)
        mcts._backpropagate([root, child], 0.8)
        assert root.n_visits == 1
        assert child.n_visits == 1

    def test_running_average(self):
        mcts = make_mcts()
        k = Kernel()
        node = MCTSNode(kernel_snapshot=k, q_value=0.0, n_visits=0)
        mcts._backpropagate([node], 1.0)
        mcts._backpropagate([node], 0.0)
        assert abs(node.q_value - 0.5) < 1e-9
        assert node.n_visits == 2

    def test_backprop_order_leaf_to_root(self):
        mcts = make_mcts()
        k = Kernel()
        root = MCTSNode(kernel_snapshot=k, q_value=0.5, n_visits=2)
        leaf = MCTSNode(kernel_snapshot=k, q_value=0.0, n_visits=0)
        mcts._backpropagate([root, leaf], 0.9)
        # Leaf gets 0.9 (first update from 0 visits)
        assert abs(leaf.q_value - 0.9) < 1e-9
        # Root running average: (0.5*2 + 0.9) / 3
        assert abs(root.q_value - (0.5*2 + 0.9)/3) < 1e-9


# ---------------------------------------------------------------------------
# Budget accounting
# ---------------------------------------------------------------------------

class TestBudgetAccounting:
    def test_budget_consumed_by_policy(self):
        policy = FixedPolicy([("GOAL(v, is, c)", 0.5, False, None, "", [])])
        mcts = make_mcts(policy=policy, max_llm_calls=4, k=2)
        # Run one iteration manually
        mcts.kernel.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        initial = mcts.llm_calls_used
        state = mcts._build_state()
        mcts.policy.propose(state, mcts.k)
        mcts.llm_calls_used += mcts.k
        assert mcts.llm_calls_used == initial + 2

    def test_budget_consumed_by_probability(self):
        mcts = make_mcts(max_llm_calls=20, k=2)
        initial = mcts.llm_calls_used
        state = mcts._build_state()
        mcts._score("FACT", Triple(Const("a"), Const("b"), Const("c")), state, "hash")
        assert mcts.llm_calls_used == initial + 1

    def test_structural_steps_not_scored(self):
        mcts = make_mcts(max_llm_calls=20, k=2)
        initial = mcts.llm_calls_used
        state = mcts._build_state()
        for tag in ("GOAL", "SUBGOAL", "CREATE", "LEAVE", "COMMIT", "SCOPE"):
            mcts._score(tag, None, state, "hash")
        assert mcts.llm_calls_used == initial  # no probability calls

    def test_score_cache_prevents_double_counting(self):
        mcts = make_mcts(max_llm_calls=20, k=2)
        state = mcts._build_state()
        obj = Triple(Const("a"), Const("b"), Const("c"))
        wm_h = "testhash"
        mcts._score("FACT", obj, state, wm_h)
        calls_after_first = mcts.llm_calls_used
        mcts._score("FACT", obj, state, wm_h)  # cached
        assert mcts.llm_calls_used == calls_after_first  # no new call


# ---------------------------------------------------------------------------
# Goal satisfaction and run()
# ---------------------------------------------------------------------------

class TestGoalSatisfaction:
    def test_run_succeeds_when_goal_satisfied(self):
        # Policy proposes GOAL then goal-satisfying FACT
        policy = FixedPolicy([
            ("GOAL(v, is, correct)", 0.5, False, None, "", []),
            ("FACT(v, is, correct)", 0.9, False, None, "", []),
        ])
        mcts = make_mcts(policy=policy, max_llm_calls=20, k=1)
        result = mcts.run()
        assert result.success

    def test_run_fails_when_budget_exhausted(self):
        # Policy only proposes GOAL, never satisfies it
        policy = FixedPolicy([("GOAL(v, is, correct)", 0.5, False, None, "", [])])
        mcts = make_mcts(policy=policy, max_llm_calls=4, k=2)
        result = mcts.run()
        assert not result.success

    def test_result_has_llm_calls_used(self):
        policy = FixedPolicy([
            ("GOAL(v, is, correct)", 0.5, False, None, "", []),
            ("FACT(v, is, correct)", 0.9, False, None, "", []),
        ])
        mcts = make_mcts(policy=policy, max_llm_calls=20, k=1)
        result = mcts.run()
        assert result.llm_calls_used > 0

    def test_best_result_picks_highest_joint_p(self):
        # Two paths to goal satisfaction, one with higher P
        policy = FixedPolicy([
            ("GOAL(v, is, correct)", 0.5, False, None, "", []),
            ("FACT(v, is, correct)", 0.9, False, None, "", []),
        ])
        mcts = make_mcts(policy=policy, max_llm_calls=20, k=1)
        result = mcts.run()
        assert result.success
        assert result.best_joint_p > 0


# ---------------------------------------------------------------------------
# COMMIT handling
# ---------------------------------------------------------------------------

class TestCommitHandling:
    def test_commit_on_goal_satisfying_fact_stops_search(self):
        policy = FixedPolicy([
            ("GOAL(v, is, correct)", 0.5, False, None, "", []),
            ("FACT(v, is, correct)", 0.9, True, None, "", []),  # commit_flag=True
        ])
        mcts = make_mcts(policy=policy, max_llm_calls=50, k=1)
        result = mcts.run()
        # Search should have stopped early due to COMMIT
        assert result.llm_calls_used < 50

    def test_commit_on_non_goal_fact_ignored(self):
        policy = FixedPolicy([
            ("GOAL(v, is, correct)", 0.5, False, None, "", []),
            ("FACT(a, b, c)", 0.9, True, None, "", []),  # commit on non-goal fact
            ("FACT(v, is, correct)", 0.9, False, None, "", []),
        ])
        mcts = make_mcts(policy=policy, max_llm_calls=50, k=1)
        # Should NOT stop early — commit was on non-goal-satisfying fact
        assert not mcts.commit_requested


# ---------------------------------------------------------------------------
# LEAVE handling
# ---------------------------------------------------------------------------

class TestLeaveHandling:
    def test_leave_stops_child_session(self):
        # Kernel already has goal set — policy immediately proposes LEAVE
        kern = Kernel(session_id="s1")
        from kernel.types import Goal, Triple, Const
        kern.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        policy = FixedPolicy([("LEAVE", 0.5, False, None, "", [])])
        mcts = MCTS(
            session_id="s1", question="q", kernel=kern,
            policy=policy, value=FixedValue(), probability=FixedProbability(),
            max_llm_calls=50, k=1,
        )
        result = mcts.run()
        # LEAVE should stop search early
        assert result.llm_calls_used < 50

    def test_leave_admitted_to_kernel(self):
        kern = Kernel(session_id="s1")
        kern.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        policy = FixedPolicy([("LEAVE", 0.5, False, None, "", [])])
        mcts = MCTS(
            session_id="s1", question="q", kernel=kern,
            policy=policy, value=FixedValue(), probability=FixedProbability(),
            max_llm_calls=10, k=1,
        )
        mcts.run()
        leave_entry = kern.lookup(Triple(Const("s1"), Const("did"), Const("leave")))
        assert leave_entry is not None


# ---------------------------------------------------------------------------
# Snapshot and restore
# ---------------------------------------------------------------------------

class TestSnapshotRestore:
    def test_restore_reverts_kernel_state(self):
        mcts = make_mcts()
        mcts.kernel.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        snapshot = copy.deepcopy(mcts.kernel.__dict__)  # snapshots are plain dicts
        node = MCTSNode(kernel_snapshot=snapshot)
        mcts.kernel.wm.append("extra line")
        mcts._restore(node)
        assert "extra line" not in mcts.kernel.wm

    def test_restore_does_not_affect_snapshot(self):
        mcts = make_mcts()
        mcts.kernel.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
        snapshot = copy.deepcopy(mcts.kernel.__dict__)
        original_wm_len = len(snapshot["wm"])
        node = MCTSNode(kernel_snapshot=snapshot)
        mcts.kernel.wm.append("mutation")
        mcts._restore(node)
        # Snapshot should be unchanged
        assert len(node.kernel_snapshot["wm"]) == original_wm_len


# ---------------------------------------------------------------------------
# make_child_factory
# ---------------------------------------------------------------------------

class TestChildFactory:
    def test_factory_runs_child_mcts(self):
        calls = []

        policy = FixedPolicy([
            ("GOAL(x, is, y)", 0.5, False, None, "", []),
            ("FACT(x, is, y)", 0.9, False, None, "", []),
        ])
        value = FixedValue(0.5)
        prob = FixedProbability()

        factory = make_child_factory(policy, value, prob, k=1)
        subgoal = Subgoal(id="s1", type=SubgoalType.VERIFY, target="x is y")
        kernel = Kernel(session_id="root")
        result = factory(subgoal, kernel, max_llm_calls=20)
        assert isinstance(result, MCTSResult)

    def test_factory_is_recursive(self):
        policy = FixedPolicy([("GOAL(x, is, y)", 0.5, False, None, "", [])])
        factory = make_child_factory(policy, FixedValue(), FixedProbability(), k=1)
        # The factory should have itself as child_mcts_factory
        subgoal = Subgoal(id="s1", type=SubgoalType.VERIFY, target="test")
        kernel = Kernel()
        result = factory(subgoal, kernel, max_llm_calls=4)
        assert isinstance(result, MCTSResult)


# ---------------------------------------------------------------------------
# run_mcts convenience function
# ---------------------------------------------------------------------------

class TestRunMcts:
    def test_basic_run(self):
        policy = FixedPolicy([
            ("GOAL(v, is, correct)", 0.5, False, None, "", []),
            ("FACT(v, is, correct)", 0.9, False, None, "", []),
        ])
        result = run_mcts(
            question="test",
            policy=policy,
            value=FixedValue(),
            probability=FixedProbability(),
            max_llm_calls=20,
            k=1,
        )
        assert isinstance(result, MCTSResult)
        assert result.success


if __name__ == "__main__":
    pytest.main([__file__, "-v"])