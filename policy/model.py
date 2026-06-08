"""
API Policy Model — drop-in replacement for models.PolicyHead.
Same signature: propose(state, k, remaining_budget) -> list[tuple[str, float, bool, Optional[float]]].
Uses OpenAI API instead of local model weights.
No token probabilities available — uses uniform prior 1/k.
COST estimate: when SUBGOAL is proposed, a second API call with COST_PROMPT extracts step estimate.
"""
from __future__ import annotations
import re
from typing import Optional
from openai import OpenAI

from session.state import ReasoningState
from api_prompts import API_FULL_POLICY_PROMPT as FULL_POLICY_PROMPT, API_COST_PROMPT as COST_PROMPT

def _extract_cost(line: str) -> tuple[str, Optional[float]]:
    """Extract COST=N from end of line. Returns (clean_line, cost_est)."""
    m = re.search(r'\bCOST=(\d+(?:\.\d+)?)\s*$', line)
    if m:
        cost_est = float(m.group(1))
        clean = line[:m.start()].strip()
        return clean, cost_est
    return line, None


COT_INSTRUCTIONS = {
    "none":   "State your answer only.",
    "small":  "One sentence of reasoning.",
    "medium": "2-3 sentences: what the goal needs, what's in WM, what to propose next.",
    "large":  "Think carefully: what does the goal require? What rules could fire? What premises are missing? What would waste budget? Then decide.",
    "heavy":  "Reason exhaustively before committing. Consider: current goal direction, all WM facts, which rule conclusion matches the goal, what premises are missing, whether PRIMITIVE is needed, whether budget is low, whether GENERATE should be called. Only then output the line.",
}

class PolicyModel:

    def __init__(self, model: str = "o4-mini", client: Optional[OpenAI] = None, cot_level: str = "medium"):
        self.model = model
        self.client = client or OpenAI()
        assert cot_level in COT_INSTRUCTIONS, f"cot_level must be one of {list(COT_INSTRUCTIONS)}"
        self.cot_level = cot_level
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
        If line is a SUBGOAL, makes a second call with COST_PROMPT to get step estimate.
        COMMIT detected by trailing regex and stripped from line.
        """
        token_p = 1.0 / max(k, 1)
        candidates = []

        for _ in range(k):
            # Step 1: get candidate line
            line = self._call(state)
            commit_flag = bool(re.search(r'\bCOMMIT\b\s*$', line))
            clean_line = re.sub(r'\bCOMMIT\b\s*$', '', line).strip()

            # Step 2: if SUBGOAL, make a second call to get cost estimate
            cost_est = None
            if clean_line.upper().startswith("SUBGOAL"):
                cost_response = self._call_cost(state, clean_line)
                _, cost_est = _extract_cost(cost_response)

            candidates.append((clean_line, token_p, commit_flag, cost_est, "", []))

        return candidates

    def _call(self, state: ReasoningState) -> str:
        import json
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
            f"Remaining budget: {state.remaining_budget:.0f} steps\n\n"
            f"NEXT STEP:"
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": FULL_POLICY_PROMPT},
                {"role": "user",   "content": user_content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "policy_step",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "reasoning": {
                                "type": "string",
                                "description": COT_INSTRUCTIONS[self.cot_level]
                            },
                            "line": {
                                "type": "string",
                                "description": "Exactly one line of formal language."
                            }
                        },
                        "required": ["reasoning", "line"],
                        "additionalProperties": False
                    }
                }
            },
            **({} if any(m in self.model for m in ("o1", "o3", "o4")) else {"temperature": 1}),
        )
        data = json.loads(response.choices[0].message.content)
        return data["line"].strip()

    def _call_cost(self, state: ReasoningState, subgoal_line: str) -> str:
        import json
        user_content = (
            f"Question: {state.question}\n\n"
            f"Working memory:\n{state.format_wm()}\n\n"
            f"You just proposed: {subgoal_line}\n\n"
            f"Respond with only the SUBGOAL line with COST appended:"
        )
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": API_COST_PROMPT},
                {"role": "user",   "content": user_content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "cost_estimate",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "reasoning": {"type": "string"},
                            "cost": {"type": "integer"}
                        },
                        "required": ["reasoning", "cost"],
                        "additionalProperties": False
                    }
                }
            },
            **({} if any(m in self.model for m in ("o1", "o3", "o4")) else {"temperature": 0}),
        )
        data = json.loads(response.choices[0].message.content)
        return f"{subgoal_line} COST={data['cost']}"