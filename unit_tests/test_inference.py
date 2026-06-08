"""
Tests for inference.py.
Uses mock models and real kernel to test answer extraction logic.
"""
import pytest
from inference import InferenceResult, extract_answer, InferenceEngine
from kernel import Kernel
from kernel.types import (
    Goal, Triple, Const, Var, Generate, Create, ConstructType,
)
from kernel.kernel import GoalResult, BeliefEntry
from search.mcts import PolicySkeleton, ValueSkeleton, ProbabilitySkeleton


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_kernel_with_goal(session_id="root"):
    k = Kernel(session_id=session_id)
    k.admit_goal(Goal(Triple(Const("verdict"), Const("is"), Const("correct"))))
    return k


def make_goal_result(entry, binding=None):
    return GoalResult(
        satisfied=True,
        matching_entry=entry,
        binding=binding or {},
        joint_probability=entry.p,
        max_sigma=entry.sigma2,
    )


# ---------------------------------------------------------------------------
# extract_answer
# ---------------------------------------------------------------------------

class TestExtractAnswer:
    def test_case1_generated_artifact(self):
        k = make_kernel_with_goal()
        k.generated_artifacts["verdict"] = "The drug is safe."
        answer, artifact_id = extract_answer(k, None)
        assert answer == "The drug is safe."
        assert artifact_id == "verdict"

    def test_case1_prefers_goal_matching_artifact(self):
        k = make_kernel_with_goal()
        k.generated_artifacts["other"] = "Other content."
        k.generated_artifacts["verdict"] = "The verdict content."
        # Goal is GOAL(verdict, is, correct) — subject matches "verdict"
        answer, artifact_id = extract_answer(k, None)
        assert artifact_id == "verdict"
        assert answer == "The verdict content."

    def test_case1_falls_back_to_first_if_no_match(self):
        k = make_kernel_with_goal()
        k.generated_artifacts["report"] = "Report content."
        answer, artifact_id = extract_answer(k, None)
        assert artifact_id == "report"

    def test_case2_variable_binding(self):
        k = Kernel()
        k.admit_goal(Goal(Triple(Var("X"), Const("is"), Const("answer"))))
        entry = BeliefEntry(
            triple=Triple(Const("42"), Const("is"), Const("answer")),
            p=0.95, sigma2=0.0,
            construct_type=ConstructType.FACT,
        )
        goal_result = GoalResult(
            satisfied=True,
            matching_entry=entry,
            binding={Var("X"): Const("42")},
            joint_probability=0.95,
            max_sigma=0.0,
        )
        answer, artifact_id = extract_answer(k, goal_result)
        assert answer == "42"
        assert artifact_id is None

    def test_case3_fallback_fact(self):
        k = make_kernel_with_goal()
        entry = BeliefEntry(
            triple=Triple(Const("verdict"), Const("is"), Const("correct")),
            p=0.9, sigma2=0.1,
            construct_type=ConstructType.FACT,
        )
        goal_result = make_goal_result(entry)
        answer, artifact_id = extract_answer(k, goal_result)
        assert "verdict" in answer
        assert "correct" in answer
        assert artifact_id is None

    def test_no_answer_fallback(self):
        k = make_kernel_with_goal()
        answer, artifact_id = extract_answer(k, None)
        assert answer == "No answer found."
        assert artifact_id is None

    def test_case1_takes_priority_over_binding(self):
        k = make_kernel_with_goal()
        k.generated_artifacts["verdict"] = "Generated answer."
        entry = BeliefEntry(
            triple=Triple(Const("verdict"), Const("is"), Const("correct")),
            p=0.9, sigma2=0.0,
            construct_type=ConstructType.FACT,
        )
        goal_result = GoalResult(
            satisfied=True,
            matching_entry=entry,
            binding={Var("X"): Const("something_else")},
            joint_probability=0.9,
            max_sigma=0.0,
        )
        answer, artifact_id = extract_answer(k, goal_result)
        assert answer == "Generated answer."
        assert artifact_id == "verdict"


# ---------------------------------------------------------------------------
# InferenceResult
# ---------------------------------------------------------------------------

class TestInferenceResult:
    def test_fields(self):
        r = InferenceResult(
            question="Is X safe?",
            answer="Yes.",
            success=True,
            joint_p=0.9,
            max_sigma=0.1,
            llm_calls_used=42,
            artifact_id="verdict",
        )
        assert r.question == "Is X safe?"
        assert r.answer == "Yes."
        assert r.success is True
        assert r.joint_p == 0.9
        assert r.artifact_id == "verdict"
        assert r.goal_result is None  # default

    def test_failure_result(self):
        r = InferenceResult(
            question="q",
            answer="No answer found.",
            success=False,
            joint_p=0.0,
            max_sigma=1.0,
            llm_calls_used=100,
        )
        assert not r.success
        assert r.artifact_id is None


# ---------------------------------------------------------------------------
# InferenceEngine integration (mock models)
# ---------------------------------------------------------------------------

class MockPolicy(PolicySkeleton):
    def __init__(self):
        self.n = 0
        self.steps = [
            ("GOAL(verdict, is, correct)", 0.5, False, None, "", []),
            ("FACT(verdict, is, correct)", 0.9, False, None, "", []),
        ]
    def propose(self, state, k, remaining_budget=None):
        r = self.steps[self.n % len(self.steps)]
        self.n += 1
        return [r]

class MockValue(ValueSkeleton):
    def evaluate(self, state, jp, ms, n, remaining_budget=None): return 0.5

class MockProb(ProbabilitySkeleton):
    def score(self, state, candidate): return 0.9, 0.1

class MockGenerator:
    def make_generator_fn(self, goal_line, capture_log_probs=False):
        self.last_log_probs = []
        def fn(artifact_id, state): return f"Generated content for {artifact_id}"
        return fn


class TestInferenceEngineIntegration:
    def test_run_returns_inference_result(self):
        engine = InferenceEngine(
            policy=MockPolicy(),
            value=MockValue(),
            probability=MockProb(),
            generator=MockGenerator(),
            max_llm_calls=20,
            k=1,
        )
        result = engine.run("Is metformin safe?")
        assert isinstance(result, InferenceResult)
        assert result.question == "Is metformin safe?"

    def test_run_success_finds_answer(self):
        engine = InferenceEngine(
            policy=MockPolicy(),
            value=MockValue(),
            probability=MockProb(),
            generator=MockGenerator(),
            max_llm_calls=20,
            k=1,
        )
        result = engine.run("test question")
        assert result.success
        assert result.joint_p > 0

    def test_run_failure_returns_no_answer(self):
        # Policy only proposes GOAL but never satisfies it
        class GoalOnlyPolicy(PolicySkeleton):
            def propose(self, state, k, remaining_budget=None):
                return [("GOAL(verdict, is, correct)", 0.5, False, None, "", [])]

        engine = InferenceEngine(
            policy=GoalOnlyPolicy(),
            value=MockValue(),
            probability=MockProb(),
            generator=MockGenerator(),
            max_llm_calls=4,
            k=1,
        )
        result = engine.run("test question")
        assert not result.success
        assert "No answer" in result.answer or result.answer == "No answer found."


if __name__ == "__main__":
    pytest.main([__file__, "-v"])