"""
API Generator Model — drop-in replacement for models.GeneratorModel.
Same signature: make_generator_fn(goal_line) -> generator_fn(id, state) -> str.
Uses OpenAI API instead of local model weights.
"""
from __future__ import annotations
import json
from typing import Optional, TYPE_CHECKING
from openai import OpenAI
from api_prompts import API_FULL_GENERATOR_PROMPT as FULL_GENERATOR_PROMPT

if TYPE_CHECKING:
    from session.state import ReasoningState


COT_INSTRUCTIONS = {
    "none":   None,
    "small":  "In one sentence, identify what artifact you are generating and the key constraint from WM.",
    "medium": "Identify the artifact id and type. List the key FACT lines about this artifact. Note any constraints from GIVEN lines. Then generate.",
    "large":  "Think carefully: what is the artifact id? What does the GOAL require of it? Which FACT lines are specifications for this artifact vs structural noise? Which GIVENs are hard constraints? What would make this output actually useful vs technically compliant but useless?",
    "heavy":  "Reason exhaustively before generating. Identify: the artifact id and its implied format, every FACT(artifact_id, ...) line as a hard spec, every GIVEN as an absolute constraint, the GOAL as a quality bar. Flag any contradictions. Decide what the user actually needs. Then generate content that satisfies all constraints and is genuinely useful.",
}


class GeneratorModel:

    def __init__(self, model: str = "o4-mini", client: Optional[OpenAI] = None, cot_level: str = "medium"):
        self.model = model
        self.client = client or OpenAI()
        assert cot_level in COT_INSTRUCTIONS, f"cot_level must be one of {list(COT_INSTRUCTIONS)}"
        self.cot_level = cot_level

    def make_generator_fn(self, goal_line: str, capture_log_probs: bool = False):
        """
        Returns generator_fn(id, state) -> str.
        capture_log_probs ignored for API model — no logits access.
        Matches models.GeneratorModel.make_generator_fn signature.
        """
        self.last_log_probs: list[float] = []
        client = self.client
        model = self.model
        cot_level = self.cot_level

        def generator_fn(artifact_id: str, state: "ReasoningState") -> str:
            user_content = (
                f"Artifact to generate: {artifact_id}\n\n"
                f"Success condition: {goal_line}\n\n"
                f"Working memory:\n{state.format_wm()}\n\n"
                f"Write the artifact now:"
            )

            cot_instruction = COT_INSTRUCTIONS[cot_level]
            reasoning_description = cot_instruction if cot_instruction is not None else "Leave empty."

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": FULL_GENERATOR_PROMPT},
                    {"role": "user",   "content": user_content},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "artifact_output",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "reasoning": {
                                    "type": "string",
                                    "description": reasoning_description,
                                },
                                "artifact": {
                                    "type": "string",
                                    "description": "The full artifact content. Plain text only — no formal language syntax.",
                                }
                            },
                            "required": ["reasoning", "artifact"],
                            "additionalProperties": False
                        }
                    }
                },
                **({} if any(m in model for m in ("o1", "o3", "o4")) else {"temperature": 1}),
            )
            data = json.loads(response.choices[0].message.content)
            return data["artifact"].strip()

        return generator_fn