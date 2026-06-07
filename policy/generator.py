"""
Generator Model

Called by the kernel when GENERATE(id) is admitted.
Receives artifact id and a ReasoningState snapshot.
Uses state.format_wm() for consistent WM formatting.
Produces raw text content — no probabilities, no formal language.
"""
from __future__ import annotations
from typing import Optional, TYPE_CHECKING
from openai import OpenAI

if TYPE_CHECKING:
    from session.state import ReasoningState


SYSTEM_PROMPT = """You are a generation model in a neuro-symbolic reasoning system.

Your job: produce the artifact described by the working memory.

The working memory contains all facts, constraints, and properties established
about the artifact. Write something that satisfies them all.

Output only the artifact content as plain text. No preamble, no explanation,
no meta-commentary."""


class GeneratorModel:

    def __init__(self, model: str = "o4-mini", client: Optional[OpenAI] = None):
        self.model = model
        self.client = client or OpenAI()

    def make_generator_fn(self, goal_line: str):
        """
        Returns a generator_fn(id, state) compatible with kernel.admit_generate().
        goal_line is captured at construction time.
        """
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
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_content},
                ],
                temperature=1,
            )
            return response.choices[0].message.content.strip()

        return generator_fn