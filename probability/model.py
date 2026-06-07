"""
Probability Model — scores any candidate step (FACT or RULE) with P and sigma.
Single score() method handles both — giving a probability to a rule vs a fact
is the same operation.
"""
from __future__ import annotations
import json
import re
from typing import Optional, Union
from openai import OpenAI

from kernel.types import Triple, Rule, ConstructType
from session.state import ReasoningState


SYSTEM_PROMPT = """You are an epistemic probability assessor for a neuro-symbolic reasoning system.

Given a candidate claim (a FACT triple or a RULE) and the current working memory,
output a calibrated probability P and uncertainty sigma.

  p: probability in [0, 1] that the claim is true
     (1.0 = certain true, 0.0 = certain false, 0.5 = maximum uncertainty)
  sigma: uncertainty in [0, 1] about your p estimate
     (0.0 = confident in p, 1.0 = no idea what p should be)

Guidelines:
- Score EPISTEMIC probability — what a well-informed expert would believe
- High sigma: claim is too compound, novel, or context-dependent to score reliably
- Use the working memory as context — many claims only make sense against it
- Do NOT be overconfident just because something sounds plausible

Reason step by step, then output ONLY this JSON on the final line:
{"p": <float>, "sigma": <float>, "reasoning": "<one sentence>"}"""


class ProbabilityModel:

    def __init__(self, model: str = "o4-mini", client: Optional[OpenAI] = None):
        self.model = model
        self.client = client or OpenAI()

    def score(
        self,
        candidate: Union[Triple, Rule],
        construct_type: ConstructType,
        state: ReasoningState,
    ) -> tuple[float, float]:
        """
        Score a candidate FACT triple or RULE.
        Returns (p, sigma).
        """
        if isinstance(candidate, Rule):
            candidate_str = repr(candidate)
        else:
            candidate_str = (
                f"{construct_type.value}({candidate.subject}, "
                f"{candidate.predicate}, {candidate.obj})"
            )

        user_content = (
            f"Question: {state.question}\n\n"
            f"Working memory:\n{state.format_wm()}\n\n"
            f"Candidate to score:\n  {candidate_str}\n\n"
            f"Assess the epistemic probability of this claim being true."
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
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