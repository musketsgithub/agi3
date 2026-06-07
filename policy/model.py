"""
Policy Model — proposes one formal language step at a time.
Receives ReasoningState; WM is the full history, no separate steps_so_far.
"""
from __future__ import annotations
from typing import Optional
from openai import OpenAI

from session.state import ReasoningState


FORMAL_LANGUAGE_SPEC = """You are the policy model for a Probabilistic Neuro-Symbolic Reasoning (PNSR) system.

FORMAL LANGUAGE:
  GIVEN(s, p, o)            - fact from user query, P=1.0
  FACT(s, p, o)             - world knowledge claim (will be scored separately)
  NEGATED_FACT(s, p, o)     - assertion something is false
  RULE(FACT(s,p,o) AND FACT(s,p,o) -> FACT(s,p,o))  - modus ponens
  RULE(FACT(s,p,o) AND NOT FACT(s,p,o) -> FACT(s,p,o)) - with negation
  PRIMITIVE(result, equals, OP, arg1, arg2) - arithmetic (ADD/SUBTRACT/MULTIPLY/DIVIDE/MOD/EQ/LT/GT/LTE/GTE)
  GOAL(s, p, o)             - session goal (output FIRST, before anything else)
  GOAL(?X, p, o)            - proposal goal
  GOAL_NEGATED(s, p, o)     - negated goal
  SUBGOAL(id, type, target) - spawn child session (type: verify/propose/do)
  CREATE(id, type, artifact_type) - instantiate object
  GENERATE(id)              - invoke generation LLM for object
  LEAVE                     - signal: abandon this session early, admit to WM
  COMMIT                    - signal: stop search, execute pending subgoals now

STRICT RULES:
1. Output EXACTLY ONE line. No explanation, no comments, no probability annotations.
2. If no GOAL exists yet — your FIRST output must be a GOAL line.
3. All triples are (subject, predicate, object). Keep predicates short.
4. FACT must use ground terms only. Variables (?X) only in RULE premises/conclusions.
5. Never assert FACT about an object before CREATE has fired for it.
6. SUBGOAL pattern — three sequential steps:
     SUBGOAL(s1, verify, some_claim)
     FACT(s1, will, work)
     RULE(FACT(s1, will, work) -> FACT(subject, predicate, object))
7. GENERATE must precede any quality assertions about the artifact.
8. Reason over classes/types directly — never instantiate hypothetical entities.
9. Do NOT output probability values — scoring is done by a separate model.

The working memory shows everything admitted so far including derived facts.
The kernel closes the session automatically when the goal is satisfied."""


class PolicyModel:

    def __init__(self, model: str = "o4-mini", client: Optional[OpenAI] = None):
        self.model = model
        self.client = client or OpenAI()

    def propose_step(self, state: ReasoningState) -> str:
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
                {"role": "system", "content": FORMAL_LANGUAGE_SPEC},
                {"role": "user",   "content": user_content},
            ],
            temperature=1,
        )
        return response.choices[0].message.content.strip()
