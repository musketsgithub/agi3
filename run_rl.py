"""
Human RL runner — run a batch of questions and collect structured traces.
Edit QUESTIONS to run different curriculum levels.

Usage:
  cd /notebooks/probability
  python run_rl.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from policy.model import PolicyModel
from policy.generator import GeneratorModel
from probability.model import ProbabilityModel, APIValueModel
from inference import InferenceEngine
from trace_logger import TraceLogger

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_MODEL    = "gpt-4o-mini"
COT_LEVEL    = "medium"
MAX_LLM_CALLS = 20
K             = 1
RUN_NAME      = "iter_14"

# ---------------------------------------------------------------------------
# Question bank
# ---------------------------------------------------------------------------

# QUESTIONS = [
#     # Tier 0 — structural discipline
#     "Is the earth round?",
#     "Does water boil at 100 degrees celsius?",

#     # Tier 1 — simple causal
#     "Does smoking cause lung cancer?",
#     "Does exercise improve cardiovascular health?",

#     # Tier 1 — numeric
#     "A patient has an eGFR of 25. Is their kidney function severely impaired (threshold: eGFR < 30)?",

#     # Tier 1 — multi-step
#     "If a patient is allergic to penicillin, is amoxicillin safe to prescribe?",

#     # Tier 2 — generation
#     "Write a short essay on the causes of World War 1.",
# ]

QUESTIONS = [
    "A patient has an eGFR of 25. Is their kidney function severely impaired (threshold: eGFR < 30)?",
]

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    policy    = PolicyModel(model=API_MODEL, cot_level=COT_LEVEL)
    value     = APIValueModel()
    prob      = ProbabilityModel(model=API_MODEL, cot_level=COT_LEVEL)
    generator = GeneratorModel(model=API_MODEL, cot_level=COT_LEVEL)

    engine = InferenceEngine(
        policy=policy,
        value=value,
        probability=prob,
        generator=generator,
        max_llm_calls=MAX_LLM_CALLS,
        k=K,
    )

    os.makedirs("logs", exist_ok=True)

    with TraceLogger(log_dir="logs", run_name=RUN_NAME) as logger:
        for q in QUESTIONS:
            print(f"\n{'='*60}")
            print(f"Q: {q}")
            print(f"{'='*60}")
            result = engine.run(q, trace_logger=logger)
            print(f"→ success={result.success} P={result.joint_p:.3f} calls={result.llm_calls_used}")
            print(f"→ answer: {result.answer[:200]}")

        logger.print_batch_summary()


if __name__ == "__main__":
    main()