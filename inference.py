"""
Inference engine for PNSR.

Runs MCTS on a question, extracts the answer from the result.

Answer extraction priority:
1. If a CREATE/GENERATE artifact exists — return its generated text
2. If goal has a variable binding (?X) — return the bound value
3. Fallback — return the goal-satisfying fact as a string

At inference the model is trained to always CREATE and GENERATE an artifact
at the top level, so case 1 is the normal path.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Any

from kernel import Kernel, Var
from search.mcts import MCTS, MCTSResult, make_child_factory
from session.state import ReasoningState


# ---------------------------------------------------------------------------
# Inference result
# ---------------------------------------------------------------------------

@dataclass
class InferenceResult:
    question: str
    answer: str                        # extracted answer text
    success: bool
    joint_p: float
    max_sigma: float
    llm_calls_used: int
    artifact_id: Optional[str] = None  # which artifact was the answer
    goal_result: Any = None            # full GoalResult for inspection


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_answer(kernel: Kernel, goal_result) -> tuple[str, Optional[str]]:
    """
    Extract the answer from a completed kernel.
    Returns (answer_text, artifact_id).
    """
    # Case 1: a generated artifact exists — return its text
    if kernel.generated_artifacts:
        # If there are multiple, prefer the one whose id appears in the goal
        goal_triple = kernel.goal.triple if kernel.goal else None
        preferred_id = None

        if goal_triple:
            # Check if goal subject or object matches an artifact id
            for art_id in kernel.generated_artifacts:
                if (str(goal_triple.subject) == art_id or
                        str(goal_triple.obj) == art_id):
                    preferred_id = art_id
                    break

        # Fall back to first artifact if no preferred match
        artifact_id = preferred_id or next(iter(kernel.generated_artifacts))
        return kernel.generated_artifacts[artifact_id], artifact_id

    # Cases 2 and 3 are fallbacks — the model should always CREATE/GENERATE
    # at the top level after training. If we reach here, something went wrong.
    import logging
    logging.warning("No generated artifact found — model did not CREATE/GENERATE. "                    "This is a training failure, not expected at inference time.")

    # Case 2: variable binding in goal result
    if goal_result and goal_result.binding:
        for var, term in goal_result.binding.items():
            if isinstance(var, Var):
                return str(term), None

    # Case 3: fallback — goal-satisfying fact
    if goal_result and goal_result.matching_entry:
        entry = goal_result.matching_entry
        return (f"{entry.triple.subject}({entry.triple.predicate}, "
                f"{entry.triple.obj}) P={entry.p:.3f}"), None

    return "No answer found.", None


# ---------------------------------------------------------------------------
# Inference engine
# ---------------------------------------------------------------------------

class InferenceEngine:

    def __init__(
        self,
        policy,
        value,
        probability,
        generator,
        max_llm_calls: int = 200,
        k: int = 4,
        c: float = 1.4,
        budget_multiplier: float = 2.0,
    ):
        self.policy = policy
        self.value = value
        self.probability = probability
        self.generator = generator
        self.max_llm_calls = max_llm_calls
        self.k = k
        self.c = c
        self.budget_multiplier = budget_multiplier

    def run(self, question: str, trace_logger=None) -> InferenceResult:
        """Run MCTS on question and return extracted answer."""
        kernel = Kernel(session_id="root")
        if trace_logger:
            trace_logger.start_run(question, self.max_llm_calls)

        def on_generate(generate_obj, k, state):
            goal_line = state.format_goal()
            generator_fn = self.generator.make_generator_fn(goal_line)
            k.admit_generate(generate_obj, generator_fn,
                             session_id=state.session_id,
                             question=state.question)

        factory = make_child_factory(
            policy=self.policy,
            value=self.value,
            probability=self.probability,
            k=self.k,
            c=self.c,
            budget_multiplier=self.budget_multiplier,
            on_generate=on_generate,
        )

        mcts = MCTS(
            session_id="root",
            question=question,
            kernel=kernel,
            policy=self.policy,
            value=self.value,
            probability=self.probability,
            max_llm_calls=self.max_llm_calls,
            k=self.k,
            c=self.c,
            budget_multiplier=self.budget_multiplier,
            child_mcts_factory=factory,
            on_generate=on_generate,
            trace_logger=trace_logger,
        )

        result: MCTSResult = mcts.run()

        # Extract answer from best kernel state
        answer, artifact_id = extract_answer(kernel, result.goal_result)

        inference_result = InferenceResult(
            question=question,
            answer=answer,
            success=result.success,
            joint_p=result.best_joint_p,
            max_sigma=result.best_max_sigma,
            llm_calls_used=result.llm_calls_used,
            artifact_id=artifact_id,
            goal_result=result.goal_result,
        )
        if trace_logger:
            trace_logger.finish_run(inference_result, kernel)
        return inference_result