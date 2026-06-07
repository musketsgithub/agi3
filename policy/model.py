"""
API Policy Model — drop-in replacement for models.PolicyHead.
Same signature: propose(state, k, remaining_budget) -> list[tuple[str, float, bool, Optional[float]]].
Uses OpenAI API instead of local model weights.
No token probabilities available — uses uniform prior 1/k.
No cost estimate — None for all candidates.
"""
from __future__ import annotations
import re
from typing import Optional
from openai import OpenAI

from session.state import ReasoningState
from api_prompts import API_FULL_POLICY_PROMPT as FULL_POLICY_PROMPT


class PolicyModel:

    def __init__(self, model: str = "o4-mini", client: Optional[OpenAI] = None):
        self.model = model
        self.client = client or OpenAI()

    def propose(
        self,
        state: ReasoningState,
        k: int,
        remaining_budget: Optional[float] = None,
    ) -> list[tuple[str, float, bool, Optional[float]]]:
        """
        Call LLM k times independently.
        Returns list of (line, token_p, commit_flag, cost_estimate).
        token_p is uniform 1/k — no logits access via API.
        cost_estimate is always None — no cost head via API.
        COMMIT detected by string presence and stripped from line.
        Matches models.PolicyHead.propose signature.
        """
        token_p = 1.0 / max(k, 1)
        candidates = []

        for _ in range(k):
            line = self._call(state)
            # COMMIT must appear as a trailing standalone token, not inside constructs
            commit_flag = bool(re.search(r'\bCOMMIT\b\s*$', line))
            clean_line = re.sub(r'\bCOMMIT\b\s*$', '', line).strip()
            candidates.append((clean_line, token_p, commit_flag, None))

        return candidates

    def _call(self, state: ReasoningState) -> str:
        goal_line = state.format_goal()
        goal_section = (
            f"Current goal: {goal_line}\n\n"
            if goal_line
            else "No goal set yet — your first output MUST be a GOAL line.\n\n"
        )
        user_content = (
            f"Question: {state.question}\n\n"
            f"{goal_section}"
            f"Working memory:\n{state.format_wm()}\n\n"
            f"NEXT STEP:"
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": FULL_POLICY_PROMPT},
                {"role": "user",   "content": user_content},
            ],
            temperature=1,
        )
        return response.choices[0].message.content.strip()