"""
MCTS Integration Test with API models (OpenAI).

Tests full MCTS search with:
- API PolicyModel, APIValueModel, API ProbabilityModel
- Real question requiring multi-step reasoning
- Small budget (keeps API cost low)

Requires OPENAI_API_KEY env var set.

Run from pnsr/ directory:
  python test_scripts/test_mcts_api.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from policy.model import PolicyModel
from policy.generator import GeneratorModel
from probability.model import ProbabilityModel, APIValueModel
from search.mcts import MCTS, run_mcts, make_child_factory
from kernel import Kernel

API_MODEL = "gpt-4o-mini"  # cheap and fast for testing

print(f"API model: {API_MODEL}")
print(f"API key set: {'OPENAI_API_KEY' in os.environ}")


# ---------------------------------------------------------------------------
# Build API models
# ---------------------------------------------------------------------------

def build_api_models():
    policy    = PolicyModel(model=API_MODEL, cot_level='small')
    value     = APIValueModel()
    prob      = ProbabilityModel(model=API_MODEL, cot_level='small')
    generator = GeneratorModel(model=API_MODEL, cot_level='small')
    return policy, value, prob, generator


# ---------------------------------------------------------------------------
# Test 1: Single MCTS run — simple factual question
# ---------------------------------------------------------------------------

def test_mcts_simple(policy, value, prob):
    print("\n=== Test 1: Simple factual MCTS run ===")

    question = "Is metformin contraindicated in patients with severe renal impairment (eGFR < 30)?"

    result = run_mcts(
        question=question,
        policy=policy,
        value=value,
        probability=prob,
        max_llm_calls=8,
        k=1,
        session_id="root",
    )

    print(f"  success={result.success}")
    print(f"  llm_calls_used={result.llm_calls_used}")
    print(f"  total_steps={result.total_steps}")
    print(f"  best_joint_p={result.best_joint_p:.3f}")
    print(f"  best_max_sigma={result.best_max_sigma:.3f}")

    assert result.llm_calls_used > 0, "No LLM calls made"
    print("  ✓ Simple MCTS run completed")
    return result


# ---------------------------------------------------------------------------
# Test 2: MCTS with goal satisfaction check
# ---------------------------------------------------------------------------

def test_mcts_goal_satisfaction(policy, value, prob):
    print("\n=== Test 2: MCTS goal satisfaction ===")

    question = "Does smoking cause lung cancer?"

    result = run_mcts(
        question=question,
        policy=policy,
        value=value,
        probability=prob,
        max_llm_calls=8,
        k=1,
        session_id="root",
    )

    print(f"  success={result.success}")
    print(f"  best_joint_p={result.best_joint_p:.3f}")
    print(f"  best_max_sigma={result.best_max_sigma:.3f}")
    print(f"  llm_calls_used={result.llm_calls_used}")

    if result.success:
        print(f"  goal_result: {result.goal_result}")
    print("  ✓ Goal satisfaction test completed")


# ---------------------------------------------------------------------------
# Test 3: MCTS with child factory (subgoal support)
# ---------------------------------------------------------------------------

def test_mcts_with_subgoals(policy, value, prob):
    print("\n=== Test 3: MCTS with subgoal factory ===")

    question = "Is aspirin safe for a patient who is allergic to NSAIDs?"

    kernel = Kernel(session_id="root")
    factory = make_child_factory(
        policy=policy,
        value=value,
        probability=prob,
        k=2,
        budget_multiplier=2.0,
    )

    mcts = MCTS(
        session_id="root",
        question=question,
        kernel=kernel,
        policy=policy,
        value=value,
        probability=prob,
        max_llm_calls=8,
        k=1,
        child_mcts_factory=factory,
    )

    result = mcts.run()
    print(f"  success={result.success}")
    print(f"  llm_calls_used={result.llm_calls_used}")
    print(f"  total_steps={result.total_steps}")
    print("  ✓ Subgoal factory test completed")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(verbose=True) -> bool:
    if "OPENAI_API_KEY" not in os.environ:
        print("ERROR: OPENAI_API_KEY not set")
        return False
    try:
        policy, value, prob, generator = build_api_models()
        test_mcts_simple(policy, value, prob)
        test_mcts_goal_satisfaction(policy, value, prob)
        test_mcts_with_subgoals(policy, value, prob)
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