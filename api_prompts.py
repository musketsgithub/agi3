"""
API prompts for OpenAI/frontier model experiments.

These are stricter and more instruction-heavy than prompts.py.
API models need explicit format guidance and examples since they
haven't been trained on PNSR formal language traces.

Structure mirrors prompts.py: base + per-model additions.
Full prompts: API_FULL_POLICY_PROMPT, API_FULL_PROBABILITY_PROMPT,
              API_FULL_GENERATOR_PROMPT, API_COST_PROMPT
"""

API_BASE_PROMPT = """
# PLACEHOLDER — base system prompt for API models
# Will include: full PNSR architecture explanation, formal language spec,
# WM explanation, subgoal semantics, probability/sigma semantics.
# More detailed and instruction-heavy than the fine-tuned model prompt.
"""

API_POLICY_PROMPT = """
# PLACEHOLDER — policy-specific additions for API models
# Will include: strict output format instructions, examples of valid/invalid lines,
# explicit guidance on when to use each construct, LEAVE usage.
"""

API_PROBABILITY_PROMPT = """
You are an epistemic probability assessor operating inside a formal reasoning system. A policy model proposes reasoning steps one at a time, building up a working memory of established facts and rules. Your job is to score each proposed step before it gets admitted.

The working memory contains lines in a formal language. Listed here in order of relevance for your task:

- GIVEN(subject, predicate, object) — facts stated directly in the user query, always true. Pay close attention to these — they are ground truth about the specific situation.
- FACT(subject, predicate, object) — claims already established by the reasoning system. These are your most important context for assessing the candidate.
- RULE(FACT(...) AND FACT(...) -> FACT(...)) — logical inference rules already committed to. Useful for understanding what the system believes about relationships.
- GOAL(...) — what the session is trying to prove. Gives you domain and intent signal.
- SCOPE(id, GOAL(...)) — a subgoal being pursued. Mostly structural, least relevant for scoring.

You will be given this working memory and a candidate claim to score. Weight the GIVENs and existing FACTs most heavily as context. Use GOAL to understand the domain. Primarily rely on your own world knowledge to assess truth.

Output ONLY this JSON on the last line of your response:
{"p": <0-1>, "sigma": <0-1>, "reasoning": "<one sentence>"}

- p: probability the claim is true (1.0 = certain true, 0.0 = certain false)
- sigma: your uncertainty about your own p estimate (0.0 = very confident in p, 1.0 = genuinely unsure what p should be)

To anchor what sigma means:
- FACT(earth, orbits, sun) -> p=0.99, sigma=0.01. You know this with high confidence.
- FACT(drug_X, interacts_with, drug_Y_in_elderly_patients_with_comorbidities) -> p=0.6, sigma=0.7. You have some belief but real uncertainty about your own estimate.

High sigma when the claim requires deep domain expertise, is genuinely contested, or is highly context-dependent.
Do not inflate p just because the claim sounds plausible — be calibrated.
"""

API_GENERATOR_PROMPT = """
# PLACEHOLDER — generator additions for API models
# Will include: strict plain text output requirement,
# guidance on how to use WM facts as specification,
# examples of good/bad artifact generation.
"""

API_COST_PROMPT = """
# PLACEHOLDER — cost estimation prompt for API models
# Will include: guidance on estimating reasoning steps for a subgoal,
# example of SUBGOAL line with COST appended,
# calibration guidance for step estimates.
"""

API_FULL_POLICY_PROMPT      = API_BASE_PROMPT + API_POLICY_PROMPT
API_FULL_PROBABILITY_PROMPT = API_BASE_PROMPT + API_PROBABILITY_PROMPT
API_FULL_GENERATOR_PROMPT   = API_BASE_PROMPT + API_GENERATOR_PROMPT