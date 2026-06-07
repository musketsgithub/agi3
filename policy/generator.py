"""
API Generator Model — drop-in replacement for models.GeneratorModel.
Same signature: make_generator_fn(goal_line) -> generator_fn(id, state) -> str.
Uses OpenAI API instead of local model weights.
"""
from __future__ import annotations
from typing import Optional, TYPE_CHECKING
from openai import OpenAI
from api_prompts import API_FULL_GENERATOR_PROMPT as FULL_GENERATOR_PROMPT

if TYPE_CHECKING:
    from session.state import ReasoningState


class GeneratorModel:

    def __init__(self, model: str = "o4-mini", client: Optional[OpenAI] = None):
        self.model = model
        self.client = client or OpenAI()

    def make_generator_fn(self, goal_line: str, capture_log_probs: bool = False):
        """
        Returns generator_fn(id, state) -> str.
        capture_log_probs ignored for API model — no logits access.
        Matches models.GeneratorModel.make_generator_fn signature.
        """
        self.last_log_probs: list[float] = []
        client = self.client
        model = self.model

        def generator_fn(artifact_id: str, state: "ReasoningState") -> str:
            user_content = (
                f"Artifact to generate: {artifact_id}\n\n"
                f"Success condition: {goal_line}\n\n"
                f"Working memory:\n{state.format_wm()}\n\n"
                f"Write the artifact now:"
            )
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": FULL_GENERATOR_PROMPT},
                    {"role": "user",   "content": user_content},
                ],
                temperature=1,
            )
            # No log probs available via API — leave last_log_probs empty
            return response.choices[0].message.content.strip()

        return generator_fn