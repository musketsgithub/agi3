"""
API prompts for OpenAI/frontier model experiments.

These are stricter and more instruction-heavy than the prompts used for
fine-tuned models (prompts.py). API models need explicit guidance on
output format since they haven't been trained on formal language traces.

Structure mirrors prompts.py: base + per-model additions.
Full prompts: API_FULL_POLICY_PROMPT, API_FULL_PROBABILITY_PROMPT, API_FULL_GENERATOR_PROMPT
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
# explicit guidance on when to use each construct, LEAVE/COMMIT usage.
"""

API_PROBABILITY_PROMPT = """
# PLACEHOLDER — probability model additions for API models
# Will include: strict JSON output format, calibration guidance,
# examples of high/low confidence claims, sigma interpretation.
"""

API_GENERATOR_PROMPT = """
# PLACEHOLDER — generator additions for API models
# Will include: strict plain text output requirement,
# guidance on how to use WM facts as specification,
# examples of good/bad artifact generation.
"""

API_FULL_POLICY_PROMPT      = API_BASE_PROMPT + API_POLICY_PROMPT
API_FULL_PROBABILITY_PROMPT = API_BASE_PROMPT + API_PROBABILITY_PROMPT
API_FULL_GENERATOR_PROMPT   = API_BASE_PROMPT + API_GENERATOR_PROMPT