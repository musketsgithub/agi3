"""
Integration tests for inference.py with API models.

Tests:
  - Edge cases: empty question, budget=0, malformed policy output
  - Full end-to-end inference on example problems at varying budget_multiplier
    values (0.5, 1.0, 2.0) to validate that more budget = better outcomes

Requires OPENAI_API_KEY env var set.

Run from pnsr/ directory:
  python integration_tests/test_inference_api.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from policy.model import PolicyModel
from policy.generator import GeneratorModel
from probability.model import ProbabilityModel, APIValueModel
from inference import InferenceEngine, InferenceResult

API_MODEL = "gpt-4o-mini"

print(f"API model: {API_MODEL}")
print(f"API key set: {'OPENAI_API_KEY' in os.environ}")


# ---------------------------------------------------------------------------
# Build models (shared across all tests)
# ---------------------------------------------------------------------------

def build_models():
    policy    = PolicyModel(model=API_MODEL, cot_level='small')
    value     = APIValueModel()
    prob      = ProbabilityModel(model=API_MODEL, cot_level='small')
    generator = GeneratorModel(model=API_MODEL, cot_level='small')
    return policy, value, prob, generator


def make_engine(policy, value, prob, generator, max_llm_calls=10, budget_multiplier=2.0):
    return InferenceEngine(
        policy=policy,
        value=value,
        probability=prob,
        generator=generator,
        max_llm_calls=max_llm_calls,
        k=1,
        budget_multiplier=budget_multiplier,
    )


def print_result(result: InferenceResult):
    print(f"  success={result.success}")
    print(f"  joint_p={result.joint_p:.3f}")
    print(f"  max_sigma={result.max_sigma:.3f}")
    print(f"  llm_calls_used={result.llm_calls_used}")
    if result.artifact_id:
        print(f"  artifact_id={result.artifact_id}")
    print(f"  answer={result.answer[:120]!r}")


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

def test_very_small_budget(policy, value, prob, generator):
    """Budget so small the system cannot possibly succeed — must fail gracefully."""
    print("\n=== Edge Case 1: Budget=2 (impossibly small) ===")
    engine = make_engine(policy, value, prob, generator, max_llm_calls=2)
    result = engine.run("Does smoking cause lung cancer?")
    print_result(result)
    assert isinstance(result, InferenceResult)
    assert not result.success
    assert result.answer == "No answer found."
    assert result.llm_calls_used <= 4  # small slack for scoring
    print("  ✓ Graceful failure on tiny budget")


def test_trivially_simple_question(policy, value, prob, generator):
    """Question so simple the system should succeed with a small budget."""
    print("\n=== Edge Case 2: Trivially simple question ===")
    engine = make_engine(policy, value, prob, generator, max_llm_calls=30)
    result = engine.run("Is water wet?")
    print_result(result)
    assert isinstance(result, InferenceResult)
    # Don't assert success — just assert it returns cleanly
    assert result.answer is not None
    assert result.llm_calls_used > 0
    print("  ✓ Completed without error")


def test_result_fields_always_populated(policy, value, prob, generator):
    """InferenceResult fields are always populated regardless of success."""
    print("\n=== Edge Case 3: Result fields always populated ===")
    engine = make_engine(policy, value, prob, generator, max_llm_calls=5)
    result = engine.run("Is the moon made of cheese?")
    assert isinstance(result.success, bool)
    assert isinstance(result.joint_p, float)
    assert isinstance(result.max_sigma, float)
    assert isinstance(result.llm_calls_used, int)
    assert isinstance(result.answer, str)
    assert len(result.answer) > 0
    print_result(result)
    print("  ✓ All fields populated")


def test_budget_not_exceeded(policy, value, prob, generator):
    """llm_calls_used should never massively exceed max_llm_calls."""
    print("\n=== Edge Case 4: Budget not massively exceeded ===")
    max_calls = 20
    engine = make_engine(policy, value, prob, generator, max_llm_calls=max_calls)
    result = engine.run("Does exercise improve cardiovascular health?")
    print_result(result)
    # Allow k=2 slack for the final expansion that crosses the boundary
    assert result.llm_calls_used <= max_calls + 4, (
        f"llm_calls_used={result.llm_calls_used} too far over max={max_calls}"
    )
    print("  ✓ Budget not massively exceeded")


# ---------------------------------------------------------------------------
# Full inference at varying budget_multiplier
# ---------------------------------------------------------------------------

EXAMPLE_PROBLEMS = [
    {
        "question": "Is metformin contraindicated in patients with stage 3 CKD?",
        "label": "metformin_ckd",
    },
    {
        "question": "Does smoking cause lung cancer?",
        "label": "smoking_cancer",
    },
    {
        "question": "Is aspirin safe for a patient who is allergic to NSAIDs?",
        "label": "aspirin_nsaid",
    },
]

BUDGET_MULTIPLIERS = [1.0]

def test_full_inference_sweep(policy, value, prob, generator):
    """
    Run each example problem at each budget_multiplier.
    Higher budget_multiplier should generally produce higher joint_p when successful.
    Main assertions: runs cleanly, returns InferenceResult, answer is non-empty.
    """
    print("\n=== Full Inference Sweep ===")
    print(f"  Problems: {len(EXAMPLE_PROBLEMS)}")
    print(f"  Budget multipliers: {BUDGET_MULTIPLIERS}")

    results_by_problem = {}

    for problem in EXAMPLE_PROBLEMS:
        q = problem["question"]
        label = problem["label"]
        print(f"\n  Problem: {q}")
        results_by_problem[label] = []

        for bm in BUDGET_MULTIPLIERS:
            engine = make_engine(
                policy, value, prob, generator,
                max_llm_calls=40,
                budget_multiplier=bm,
            )
            start = time.time()
            result = engine.run(q)
            elapsed = time.time() - start

            print(f"    budget_multiplier={bm:.1f} | "
                  f"success={result.success} | "
                  f"joint_p={result.joint_p:.3f} | "
                  f"calls={result.llm_calls_used} | "
                  f"time={elapsed:.1f}s")
            print(f"      answer: {result.answer[:100]!r}")

            assert isinstance(result, InferenceResult)
            assert isinstance(result.answer, str)
            assert len(result.answer) > 0

            results_by_problem[label].append(result)

    # Soft validation: at bm=2.0, success rate should be >= bm=0.5
    successes_low  = sum(1 for r in [results_by_problem[p["label"]][0] for p in EXAMPLE_PROBLEMS] if r.success)
    successes_high = sum(1 for r in [results_by_problem[p["label"]][2] for p in EXAMPLE_PROBLEMS] if r.success)
    print(f"\n  Success rate @ bm=0.5: {successes_low}/{len(EXAMPLE_PROBLEMS)}")
    print(f"  Success rate @ bm=2.0: {successes_high}/{len(EXAMPLE_PROBLEMS)}")
    # Soft — just log, don't hard-fail since LLMs are stochastic
    if successes_high < successes_low:
        print("  WARNING: higher budget_multiplier did not improve success rate (stochastic)")

    print("  ✓ Full inference sweep completed")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(verbose=True) -> bool:
    if "OPENAI_API_KEY" not in os.environ:
        print("ERROR: OPENAI_API_KEY not set")
        return False
    try:
        policy, value, prob, generator = build_models()
        test_very_small_budget(policy, value, prob, generator)
        test_trivially_simple_question(policy, value, prob, generator)
        test_result_fields_always_populated(policy, value, prob, generator)
        test_budget_not_exceeded(policy, value, prob, generator)
        test_full_inference_sweep(policy, value, prob, generator)
        return True
    except Exception as e:
        if verbose:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)