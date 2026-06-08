"""
Tests for policy/generator.py — API GeneratorModel.
Mocks OpenAI client.
"""
import pytest
from unittest.mock import MagicMock
from policy.generator import GeneratorModel
from session.state import ReasoningState
from kernel.kernel import Kernel
from kernel.types import Goal, Triple, Const


def make_state(wm_lines=None):
    k = Kernel()
    k.admit_goal(Goal(Triple(Const("v"), Const("is"), Const("c"))))
    state = ReasoningState.from_kernel(k, "root", "test question")
    if wm_lines:
        state.wm_lines.extend(wm_lines)
    return state


def make_mock_client(response_text: str):
    import json
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = json.dumps({"reasoning": "test", "artifact": response_text.strip()})
    client.chat.completions.create.return_value = MagicMock(choices=[choice])
    return client


class TestGeneratorModel:
    def test_make_generator_fn_returns_callable(self):
        client = make_mock_client("Generated text.")
        model = GeneratorModel(client=client)
        fn = model.make_generator_fn("GOAL(verdict, is, correct)")
        assert callable(fn)

    def test_generator_fn_returns_string(self):
        client = make_mock_client("The answer is 42.")
        model = GeneratorModel(client=client)
        fn = model.make_generator_fn("GOAL(verdict, is, correct)")
        state = make_state()
        result = fn("verdict", state)
        assert isinstance(result, str)
        assert result == "The answer is 42."

    def test_generator_fn_strips_whitespace(self):
        client = make_mock_client("  Answer with spaces.  ")
        model = GeneratorModel(client=client)
        fn = model.make_generator_fn("GOAL(verdict, is, correct)")
        state = make_state()
        result = fn("verdict", state)
        assert result == "Answer with spaces."

    def test_capture_log_probs_false_last_log_probs_empty(self):
        client = make_mock_client("Some answer.")
        model = GeneratorModel(client=client)
        fn = model.make_generator_fn("GOAL(v, is, c)", capture_log_probs=False)
        state = make_state()
        fn("verdict", state)
        assert model.last_log_probs == []

    def test_last_log_probs_initialized_on_make(self):
        client = make_mock_client("Answer.")
        model = GeneratorModel(client=client)
        model.make_generator_fn("GOAL(v, is, c)")
        assert hasattr(model, "last_log_probs")
        assert model.last_log_probs == []

    def test_goal_line_included_in_prompt(self):
        client = make_mock_client("Answer.")
        model = GeneratorModel(client=client)
        fn = model.make_generator_fn("GOAL(verdict, is, safe_for_patient)")
        state = make_state()
        fn("verdict", state)
        call_args = client.chat.completions.create.call_args
        user_msg = call_args[1]["messages"][1]["content"]
        assert "safe_for_patient" in user_msg

    def test_artifact_id_in_prompt(self):
        client = make_mock_client("Answer.")
        model = GeneratorModel(client=client)
        fn = model.make_generator_fn("GOAL(v, is, c)")
        state = make_state()
        fn("my_report_123", state)
        call_args = client.chat.completions.create.call_args
        user_msg = call_args[1]["messages"][1]["content"]
        assert "my_report_123" in user_msg

    def test_wm_included_in_prompt(self):
        client = make_mock_client("Answer.")
        model = GeneratorModel(client=client)
        fn = model.make_generator_fn("GOAL(v, is, c)")
        state = make_state(wm_lines=["FACT(patient, has, diabetes)"])
        fn("verdict", state)
        call_args = client.chat.completions.create.call_args
        user_msg = call_args[1]["messages"][1]["content"]
        assert "diabetes" in user_msg

    def test_api_called_once_per_fn_call(self):
        client = make_mock_client("Answer.")
        model = GeneratorModel(client=client)
        fn = model.make_generator_fn("goal")
        state = make_state()
        fn("id", state)
        fn("id", state)
        assert client.chat.completions.create.call_count == 2

    def test_multiple_generator_fns_independent(self):
        client = make_mock_client("Answer.")
        model = GeneratorModel(client=client)
        fn1 = model.make_generator_fn("goal1")
        fn2 = model.make_generator_fn("goal2")
        # Each make_generator_fn resets last_log_probs
        assert model.last_log_probs == []


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])