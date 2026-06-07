"""
Tests for probability/model.py — API ProbabilityModel and APIValueModel.
Mocks OpenAI client.
"""
import pytest
import json
from unittest.mock import MagicMock
from probability.model import ProbabilityModel, APIValueModel
from kernel.types import Triple, Const, Rule
from session.state import ReasoningState
from kernel.kernel import Kernel
from kernel.types import Goal


def make_state():
    k = Kernel()
    k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
    return ReasoningState.from_kernel(k, "root", "test")


def make_mock_client(response_text: str):
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = response_text
    client.chat.completions.create.return_value = MagicMock(choices=[choice])
    return client


class TestProbabilityModelParse:
    def test_parse_valid_json(self):
        client = make_mock_client('{"p": 0.8, "sigma": 0.1, "reasoning": "test"}')
        model = ProbabilityModel(client=client)
        p, sigma = model._parse('{"p": 0.8, "sigma": 0.1}')
        assert abs(p - 0.8) < 1e-9
        assert abs(sigma - 0.1) < 1e-9

    def test_parse_clamps_p_above_one(self):
        model = ProbabilityModel(client=MagicMock())
        p, _ = model._parse('{"p": 1.5, "sigma": 0.1}')
        assert p == 1.0

    def test_parse_clamps_p_below_zero(self):
        model = ProbabilityModel(client=MagicMock())
        p, _ = model._parse('{"p": -0.2, "sigma": 0.1}')
        assert p == 0.0

    def test_parse_clamps_sigma(self):
        model = ProbabilityModel(client=MagicMock())
        _, sigma = model._parse('{"p": 0.5, "sigma": 2.0}')
        assert sigma == 1.0

    def test_parse_missing_p_defaults_to_half(self):
        model = ProbabilityModel(client=MagicMock())
        p, _ = model._parse('{"sigma": 0.1}')
        assert p == 0.5

    def test_parse_missing_sigma_defaults_to_half(self):
        model = ProbabilityModel(client=MagicMock())
        _, sigma = model._parse('{"p": 0.8}')
        assert sigma == 0.5

    def test_parse_no_json_raises(self):
        model = ProbabilityModel(client=MagicMock())
        with pytest.raises(ValueError, match="No JSON"):
            model._parse("sorry, I cannot score this claim")

    def test_parse_invalid_json_raises(self):
        model = ProbabilityModel(client=MagicMock())
        with pytest.raises(ValueError):
            model._parse("{bad json}")

    def test_parse_picks_last_json_block(self):
        model = ProbabilityModel(client=MagicMock())
        raw = 'First {"p": 0.3, "sigma": 0.1} then {"p": 0.9, "sigma": 0.2}'
        p, sigma = model._parse(raw)
        assert abs(p - 0.9) < 1e-9
        assert abs(sigma - 0.2) < 1e-9


class TestProbabilityModelScore:
    def test_score_triple_returns_tuple(self):
        resp = json.dumps({"p": 0.85, "sigma": 0.05})
        client = make_mock_client(resp)
        model = ProbabilityModel(client=client)
        state = make_state()
        candidate = Triple(Const("metformin"), Const("is"), Const("drug"))
        p, sigma = model.score(state, candidate)
        assert isinstance(p, float)
        assert isinstance(sigma, float)
        assert 0.0 <= p <= 1.0
        assert 0.0 <= sigma <= 1.0

    def test_score_rule_works(self):
        resp = json.dumps({"p": 0.7, "sigma": 0.2})
        client = make_mock_client(resp)
        model = ProbabilityModel(client=client)
        state = make_state()
        candidate = Rule(
            premises=[Triple(Const("a"), Const("is"), Const("drug"))],
            conclusion=Triple(Const("a"), Const("needs"), Const("rx")),
        )
        p, sigma = model.score(state, candidate)
        assert 0.0 <= p <= 1.0

    def test_score_calls_api_once(self):
        resp = json.dumps({"p": 0.8, "sigma": 0.1})
        client = make_mock_client(resp)
        model = ProbabilityModel(client=client)
        state = make_state()
        model.score(state, Triple(Const("a"), Const("b"), Const("c")))
        assert client.chat.completions.create.call_count == 1


class TestAPIValueModel:
    def test_basic_evaluation(self):
        model = APIValueModel()
        v = model.evaluate(None, joint_p=0.9, max_sigma=0.1, n_steps=5)
        assert isinstance(v, float)
        assert v > 0

    def test_zero_joint_p_gives_zero(self):
        model = APIValueModel()
        v = model.evaluate(None, joint_p=0.0, max_sigma=0.1, n_steps=5)
        assert v == 0.0

    def test_zero_sigma_capped(self):
        model = APIValueModel()
        v = model.evaluate(None, joint_p=0.9, max_sigma=0.0, n_steps=5)
        assert math.isfinite(v)
        assert v < 1000  # not blown up

    def test_higher_joint_p_higher_value(self):
        model = APIValueModel()
        v_high = model.evaluate(None, joint_p=0.9, max_sigma=0.1, n_steps=5)
        v_low = model.evaluate(None, joint_p=0.3, max_sigma=0.1, n_steps=5)
        assert v_high > v_low

    def test_lower_sigma_higher_value(self):
        model = APIValueModel()
        v_low_s = model.evaluate(None, joint_p=0.9, max_sigma=0.01, n_steps=5)
        v_high_s = model.evaluate(None, joint_p=0.9, max_sigma=0.9, n_steps=5)
        assert v_low_s > v_high_s


import math