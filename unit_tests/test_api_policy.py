"""
Tests for policy/model.py — API PolicyModel.
Mocks OpenAI client to test logic without real API calls.
"""
import pytest
from unittest.mock import MagicMock
from policy.model import PolicyModel
from session.state import ReasoningState
from kernel.kernel import Kernel
from kernel.types import Goal, Triple, Const


def make_state(question="test", goal_str=None):
    k = Kernel()
    if goal_str:
        k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
    return ReasoningState.from_kernel(k, "root", question)


def make_mock_client(response_text: str):
    import json
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = json.dumps({"reasoning": "test", "line": response_text})
    client.chat.completions.create.return_value = MagicMock(choices=[choice])
    return client


class TestPolicyModel:
    def test_propose_returns_k_candidates(self):
        client = make_mock_client("FACT(a, b, c)")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=3)
        assert len(candidates) == 3

    def test_propose_uniform_token_p(self):
        client = make_mock_client("FACT(a, b, c)")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=4)
        for _, token_p, _, _, _, _ in candidates:
            assert abs(token_p - 0.25) < 1e-9

    def test_propose_k_one_token_p_is_one(self):
        client = make_mock_client("FACT(a, b, c)")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=1)
        assert abs(candidates[0][1] - 1.0) < 1e-9

    def test_propose_k_zero_safe(self):
        client = make_mock_client("FACT(a, b, c)")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=0)
        assert candidates == []

    def test_propose_cost_estimate_always_none(self):
        client = make_mock_client("FACT(a, b, c)")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=2)
        for _, _, _, cost, _, _ in candidates:
            assert cost is None

    def test_commit_flag_detected(self):
        client = make_mock_client("FACT(a, b, c) COMMIT")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=1)
        line, _, commit_flag, _, _, _ = candidates[0]
        assert commit_flag is True
        assert "COMMIT" not in line

    def test_commit_inside_fact_not_flagged(self):
        # COMMIT inside the construct should not be stripped or flagged
        client = make_mock_client("FACT(a, COMMIT_val, c)")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=1)
        line, _, commit_flag, _, _, _ = candidates[0]
        assert commit_flag is False
        assert "COMMIT_val" in line

    def test_no_commit_flag(self):
        client = make_mock_client("FACT(a, b, c)")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=1)
        _, _, commit_flag, _, _, _ = candidates[0]
        assert commit_flag is False

    def test_line_stripped(self):
        client = make_mock_client("  FACT(a, b, c)  ")
        model = PolicyModel(client=client)
        state = make_state()
        candidates = model.propose(state, k=1)
        line = candidates[0][0]
        assert line == line.strip()

    def test_no_goal_prompt_mentions_goal(self):
        client = make_mock_client("GOAL(v, is, c)")
        model = PolicyModel(client=client)
        state = make_state(goal_str=None)
        model.propose(state, k=1)
        call_args = client.chat.completions.create.call_args
        user_msg = call_args[1]["messages"][1]["content"]
        assert "GOAL" in user_msg

    def test_api_called_k_times(self):
        client = make_mock_client("FACT(a, b, c)")
        model = PolicyModel(client=client)
        state = make_state()
        model.propose(state, k=3)
        assert client.chat.completions.create.call_count == 3