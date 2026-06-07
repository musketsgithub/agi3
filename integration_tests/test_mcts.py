"""
MCTS Integration Test with real models (facebook/opt-125m).

Tests full MCTS search with:
- Real PolicyHead, ValueHead, CostHead sharing opt-125m trunk
- Real ProbabilityModel (separate opt-125m)
- Synthetic question
- Random weights — just verifies the plumbing works end to end

Run from pnsr/ directory:
  python test_scripts/test_mcts_real.py
"""
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer, AutoModelForCausalLM
from models import (
    ModelConfig, BudgetInjectionHook,
    PolicyHead, ValueHead, CostHead,
    ProbabilityModel, GeneratorModel,
    compute_token_probability,
)
from search.mcts import MCTS, run_mcts, make_child_factory
from kernel import Kernel
from kernel.types import Goal, Triple, Const

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "facebook/opt-125m"

print(f"Device: {DEVICE}")
print(f"Model: {MODEL_NAME}")


# ---------------------------------------------------------------------------
# Build tiny config and models
# ---------------------------------------------------------------------------

def build_models():
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
    d_model = base_model.config.hidden_size
    n_layers = base_model.config.num_hidden_layers
    print(f"  d_model={d_model}, n_layers={n_layers}")

    # Build a minimal ModelConfig matching opt-125m
    config = ModelConfig(
        base_model_name=MODEL_NAME,
        d_model=d_model,
        n_layers=n_layers,
        budget_injection_layer=n_layers // 2,
        max_new_tokens_policy=16,   # short for speed
        max_new_tokens_generator=32,
        k_candidates=2,
    )

    # Patch trunk manually — reuse the loaded model
    import types
    from models import PNSRTrunk

    trunk = object.__new__(PNSRTrunk)
    trunk.config = config
    trunk.tokenizer = tokenizer
    trunk.model = base_model

    # Add [COMMIT] token
    tokenizer.add_special_tokens({'additional_special_tokens': [config.commit_token]})
    base_model.resize_token_embeddings(len(tokenizer))
    trunk.commit_token_id = tokenizer.convert_tokens_to_ids(config.commit_token)

    # Attach budget hook
    trunk.budget_hook = BudgetInjectionHook(d_model)
    base_model.model.decoder.layers[config.budget_injection_layer].register_forward_hook(
        trunk.budget_hook
    )

    def trunk_forward(self, text, remaining_budget=0.0):
        self.budget_hook.set_budget(remaining_budget)
        inputs = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=256).to(DEVICE)
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        return outputs.hidden_states[-1]

    def trunk_generate(self, text, max_new_tokens, remaining_budget=0.0):
        self.budget_hook.set_budget(remaining_budget)
        inputs = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=256).to(DEVICE)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                output_scores=True,
                return_dict_in_generate=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        prompt_len = inputs['input_ids'].shape[1]
        generated_ids = output.sequences[0][prompt_len:]
        return generated_ids, output.scores

    trunk.forward = types.MethodType(trunk_forward, trunk)
    trunk.generate = types.MethodType(trunk_generate, trunk)

    # Heads
    cost_head = CostHead(config).to(DEVICE)
    policy_head = PolicyHead(trunk, cost_head)
    value_head = ValueHead(trunk, config).to(DEVICE)

    # Separate probability model
    prob_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if prob_tokenizer.pad_token is None:
        prob_tokenizer.pad_token = prob_tokenizer.eos_token
    prob_model_base = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)

    prob_p_head = nn.Linear(d_model, 1).to(DEVICE)
    prob_sigma_head = nn.Linear(d_model, 1).to(DEVICE)

    class SimpleProbModel:
        def __init__(self, model, tokenizer, p_head, sigma_head):
            self.model = model
            self.tokenizer = tokenizer
            self.p_head = p_head
            self.sigma_head = sigma_head

        def score(self, state, candidate):
            sep = self.tokenizer.eos_token or "\n"
            text = state.format_wm() + sep + repr(candidate)
            inputs = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=256).to(DEVICE)
            with torch.no_grad():
                hidden = self.model(**inputs, output_hidden_states=True).hidden_states[-1]
            last = hidden[:, -1, :]
            p = torch.sigmoid(self.p_head(last)).item()
            sigma = torch.sigmoid(self.sigma_head(last)).item()
            return p, sigma

    prob_model = SimpleProbModel(prob_model_base, prob_tokenizer, prob_p_head, prob_sigma_head)

    print(f"  Models built successfully")
    return policy_head, value_head, prob_model, config


# ---------------------------------------------------------------------------
# Test 1: Single MCTS run
# ---------------------------------------------------------------------------

def test_mcts_run(policy_head, value_head, prob_model, config):
    print("\n=== Test 1: Basic MCTS run ===")

    question = "Is metformin appropriate for a patient with stage 3 CKD?"

    result = run_mcts(
        question=question,
        policy=policy_head,
        value=value_head,
        probability=prob_model,
        max_llm_calls=10,  # small budget for speed
        k=2,
        session_id="root",
    )

    print(f"  success={result.success}")
    print(f"  llm_calls_used={result.llm_calls_used}")
    print(f"  total_steps={result.total_steps}")
    print(f"  best_joint_p={result.best_joint_p:.3f}")
    print("  ✓ MCTS run completed without crashing")
    return result


# ---------------------------------------------------------------------------
# Test 2: MCTS with child factory (subgoal support)
# ---------------------------------------------------------------------------

def test_mcts_with_factory(policy_head, value_head, prob_model, config):
    print("\n=== Test 2: MCTS with child factory ===")

    question = "Should this patient take metformin?"
    kernel = Kernel(session_id="root")

    factory = make_child_factory(
        policy=policy_head,
        value=value_head,
        probability=prob_model,
        k=2,
        budget_multiplier=2.0,
    )

    mcts = MCTS(
        session_id="root",
        question=question,
        kernel=kernel,
        policy=policy_head,
        value=value_head,
        probability=prob_model,
        max_llm_calls=10,
        k=2,
        child_mcts_factory=factory,
    )

    result = mcts.run()
    print(f"  success={result.success}")
    print(f"  llm_calls_used={result.llm_calls_used}")
    print("  ✓ MCTS with child factory completed without crashing")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    policy_head, value_head, prob_model, config = build_models()
    result = test_mcts_run(policy_head, value_head, prob_model, config)
    test_mcts_with_factory(policy_head, value_head, prob_model, config)
    print("\n✓ All MCTS tests passed.")