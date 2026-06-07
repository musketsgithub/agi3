"""
API Probability Model — drop-in replacement for models.ProbabilityModel.
Same signature: score(state, candidate) -> (p, sigma).
Uses OpenAI API instead of local model weights.
"""
from __future__ import annotations
import json
import re
from typing import Optional, Union
from openai import OpenAI

from kernel.types import Triple, Rule
from session.state import ReasoningState
from api_prompts import API_FULL_PROBABILITY_PROMPT as FULL_PROBABILITY_PROMPT


class ProbabilityModel:

    def __init__(self, model: str = "o4-mini", client: Optional[OpenAI] = None):
        self.model = model
        self.client = client or OpenAI()

    def score(
        self,
        state: ReasoningState,
        candidate: Union[Triple, Rule],
    ) -> tuple[float, float]:
        """
        Score a candidate FACT triple or RULE.
        Returns (p, sigma). Matches models.ProbabilityModel.score signature.
        """
        user_content = (
            f"Question: {state.question}\n\n"
            f"Working memory:\n{state.format_wm()}\n\n"
            f"Candidate to score:\n  {repr(candidate)}\n\n"
            f"Assess the epistemic probability of this claim being true."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": FULL_PROBABILITY_PROMPT},
                {"role": "user",   "content": user_content},
            ],
            temperature=1,
        )
        return self._parse(response.choices[0].message.content.strip())

    def _parse(self, raw: str) -> tuple[float, float]:
        matches = list(re.finditer(r'\{[^{}]+\}', raw, re.DOTALL))
        if not matches:
            raise ValueError(f"No JSON in probability model response: {raw!r}")
        try:
            data = json.loads(matches[-1].group())
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON: {matches[-1].group()!r}") from e
        p     = max(0.0, min(1.0, float(data.get("p", 0.5))))
        sigma = max(0.0, min(1.0, float(data.get("sigma", 0.5))))
        return p, sigma


class APIValueModel:
    """
    Drop-in value model for API/experiment mode.
    No neural network — uses already-computed session stats.
    Returns joint_p * (1 / max_sigma) as value estimate.
    Compatible with ValueHead.evaluate signature.
    """

    def evaluate(
        self,
        state,
        joint_p: float,
        max_sigma: float,
        n_steps: int,
        remaining_budget: float = 0.0,
    ) -> float:
        MIN_SIGMA = 0.01  # cap to avoid blowup
        return joint_p * (1.0 / max(max_sigma, MIN_SIGMA))