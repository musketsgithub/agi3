"""
Model architectures for PNSR.

Three model groups:
  1. Policy trunk — shared by PolicyHead, ValueHead, CostHead
  2. ProbabilityModel — separate model, same base architecture
  3. GeneratorModel — separate model, same base architecture

All use the same HuggingFace causal LM base.

Special vocabulary:
  [COMMIT] — added to tokenizer vocab, detected in generated token ids

Budget injection:
  remaining_budget scalar injected into residual stream at middle layer
  via permanently-attached forward hook: hidden += remaining_budget * budget_projection
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING
import math
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import FULL_POLICY_PROMPT, FULL_PROBABILITY_PROMPT, FULL_GENERATOR_PROMPT

if TYPE_CHECKING:
    from session.state import ReasoningState


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    base_model_name: str = "meta-llama/Llama-3-8B-Instruct"
    d_model: int = 4096
    n_layers: int = 32
    budget_injection_layer: int = 16

    commit_token: str = "[COMMIT]"
    max_new_tokens_policy: int = 64
    max_new_tokens_generator: int = 2048

    k_candidates: int = 4
    c_ucb: float = 1.4
    sft_lr: float = 2e-5
    rl_lr: float = 1e-6
    reward_failure: float = -10.0
    budget_multiplier: float = 2.0


# ---------------------------------------------------------------------------
# Budget injection hook
# ---------------------------------------------------------------------------

class BudgetInjectionHook:
    """
    Permanently-attached forward hook on layer L.
    Before each forward pass, call set_budget(remaining_budget).
    The hook adds remaining_budget * budget_projection to hidden states.
    budget_projection is a learned parameter initialized to zeros — no-op at init.
    """

    def __init__(self, d_model: int):
        self.budget_projection = nn.Parameter(torch.zeros(d_model))
        self.remaining_budget: float = 0.0

    def set_budget(self, remaining_budget: float):
        self.remaining_budget = remaining_budget

    def __call__(self, module, input, output):
        hidden_states = output[0] if isinstance(output, tuple) else output
        injection = self.remaining_budget * self.budget_projection.to(hidden_states.device)
        hidden_states = hidden_states + injection
        if isinstance(output, tuple):
            return (hidden_states,) + output[1:]
        return hidden_states


# ---------------------------------------------------------------------------
# Policy trunk
# ---------------------------------------------------------------------------

class PNSRTrunk:
    """
    Shared HuggingFace causal LM trunk.
    Budget injection hook permanently attached at middle layer.
    [COMMIT] token added to vocabulary.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name,
            torch_dtype=torch.bfloat16,
        )

        # Add [COMMIT] to vocabulary
        self.tokenizer.add_special_tokens(
            {'additional_special_tokens': [config.commit_token]}
        )
        self.model.resize_token_embeddings(len(self.tokenizer))
        self.commit_token_id = self.tokenizer.convert_tokens_to_ids(config.commit_token)

        # Attach budget injection hook permanently
        self.budget_hook = BudgetInjectionHook(config.d_model)
        self.model.model.layers[config.budget_injection_layer].register_forward_hook(
            self.budget_hook
        )

    def forward(self, text: str, remaining_budget: float = 0.0):
        """
        Tokenize text, set budget, run forward pass.
        Returns last_hidden_state: (1, seq_len, d_model)
        """
        self.budget_hook.set_budget(remaining_budget)
        inputs = self.tokenizer(text, return_tensors='pt').to(self.model.device)
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        return outputs.hidden_states[-1]

    def generate(self, text: str, max_new_tokens: int, remaining_budget: float = 0.0):
        """
        Generate tokens autoregressively.
        Returns (generated_ids, scores) where scores is list of per-step logits.
        """
        self.budget_hook.set_budget(remaining_budget)
        inputs = self.tokenizer(text, return_tensors='pt').to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                output_scores=True,
                return_dict_in_generate=True,
            )
        # Only return newly generated tokens (not the prompt)
        prompt_len = inputs['input_ids'].shape[1]
        generated_ids = output.sequences[0][prompt_len:]
        return generated_ids, output.scores


# ---------------------------------------------------------------------------
# Token probability
# ---------------------------------------------------------------------------

def compute_token_probability(generated_ids: torch.Tensor, scores: tuple) -> float:
    """
    Compute probability of generated sequence as product of per-token probs.
    scores: tuple of (batch_size, vocab_size) tensors, one per generated token.
    """
    log_prob = 0.0
    for token_id, score in zip(generated_ids, scores):
        log_prob += torch.log_softmax(score[0], dim=-1)[token_id].item()
    return math.exp(log_prob)


# ---------------------------------------------------------------------------
# Policy head
# ---------------------------------------------------------------------------

class PolicyHead:
    """
    Samples k candidate next steps autoregressively.
    Detects [COMMIT] in generated ids — strips it, sets commit_flag.
    For SUBGOAL candidates, runs cost head on same hidden state.
    Returns list of (line, token_probability, commit_flag, cost_estimate).
    """

    def __init__(self, trunk: PNSRTrunk, cost_head: "CostHead"):
        self.trunk = trunk
        self.cost_head = cost_head

    def propose(
        self,
        state: "ReasoningState",
        k: int,
        remaining_budget: float = 0.0,
    ) -> list[tuple[str, float, bool, Optional[float], str, list[int]]]:
        """
        Returns list of (line, token_p, commit_flag, cost_est, input_text, generated_ids).
        input_text and generated_ids are stored for PPO re-evaluation — the policy
        re-runs a forward pass on (input_text + decoded(generated_ids)) to get
        differentiable log probs during training.
        """
        text = FULL_POLICY_PROMPT + "\n" + state.format_goal() + "\n" + state.format_wm()
        candidates = []

        for _ in range(k):
            generated_ids, scores = self.trunk.generate(
                text,
                max_new_tokens=self.trunk.config.max_new_tokens_policy,
                remaining_budget=remaining_budget,
            )

            # Detect and strip [COMMIT]
            commit_flag = self.trunk.commit_token_id in generated_ids
            clean_ids = generated_ids[generated_ids != self.trunk.commit_token_id]
            line = self.trunk.tokenizer.decode(clean_ids, skip_special_tokens=True).strip()

            # Token probability as product of per-token probs
            token_p = compute_token_probability(generated_ids, scores)

            # Cost estimate: run cost head if SUBGOAL, reusing hidden state
            cost_est = None
            if line.strip().upper().startswith("SUBGOAL"):
                full_text = text + "\n" + line
                hidden = self.trunk.forward(full_text, remaining_budget)
                cost_est = self.cost_head.predict_cost_from_hidden(hidden[:, -1, :])

            candidates.append((line, token_p, commit_flag, cost_est,
                                text, generated_ids.tolist()))

        return candidates


# ---------------------------------------------------------------------------
# Value head
# ---------------------------------------------------------------------------

class ValueHead(nn.Module):
    """
    Scalar value estimate in [0, 1].
    Reads last hidden state, concatenates [joint_p, max_sigma, n_steps].
    remaining_budget injected into trunk residual stream via budget hook.
    """

    def __init__(self, trunk: PNSRTrunk, config: ModelConfig):
        super().__init__()
        self.trunk = trunk
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model + 3, 256),
            nn.GELU(),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def evaluate(
        self,
        state: "ReasoningState",
        joint_p: float,
        max_sigma: float,
        n_steps: int,
        remaining_budget: float = 0.0,
    ) -> float:
        text = state.format_goal() + "\n" + state.format_wm()
        hidden = self.trunk.forward(text, remaining_budget)
        last = hidden[:, -1, :]
        features = torch.tensor(
            [[joint_p, max_sigma, float(n_steps)]],
            dtype=last.dtype, device=last.device
        )
        x = torch.cat([last, features], dim=-1)
        return self.mlp(x).item()


# ---------------------------------------------------------------------------
# Cost head
# ---------------------------------------------------------------------------

class CostHead(nn.Module):
    """
    Predicts total compute steps of a subgoal subtree.
    Called after SUBGOAL line is generated — reuses hidden state from policy.
    SFT pretrained on (context, actual_total_steps), RL refines.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.head = nn.Linear(config.d_model, 1)

    def predict_cost_from_hidden(self, last_hidden: torch.Tensor) -> float:
        """
        Takes last hidden state (already computed by policy trunk).
        No extra forward pass.
        """
        return torch.relu(self.head(last_hidden)).item()


# ---------------------------------------------------------------------------
# Probability model
# ---------------------------------------------------------------------------

class ProbabilityModel(nn.Module):
    """
    Separate causal LM scoring FACTs and RULEs.
    Input: format_wm() + sep_token + repr(candidate)
    Reads last hidden state through p_head and sigma_head.
    Trained with Brier loss on crowdsourced binary judgments.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name,
            torch_dtype=torch.bfloat16,
        )
        self.p_head = nn.Linear(config.d_model, 1)
        self.sigma_head = nn.Linear(config.d_model, 1)

    def score(
        self,
        state: "ReasoningState",
        candidate,
    ) -> tuple[float, float]:
        text = FULL_PROBABILITY_PROMPT + "\n" + state.format_wm() + self.tokenizer.sep_token + repr(candidate)
        inputs = self.tokenizer(text, return_tensors='pt').to(self.model.device)
        with torch.no_grad():
            hidden = self.model(**inputs, output_hidden_states=True).hidden_states[-1]
        last = hidden[:, -1, :]
        p = torch.sigmoid(self.p_head(last)).item()
        sigma = torch.sigmoid(self.sigma_head(last)).item()
        return p, sigma


# ---------------------------------------------------------------------------
# Generator model
# ---------------------------------------------------------------------------

class GeneratorModel:
    """
    Separate causal LM for artifact generation.
    No probability heads — pure autoregressive generation.
    Receives full WM as context via make_generator_fn.

    capture_log_probs=True stores per-token log probs in self.last_log_probs
    after each generation call — used by RL rollout collector.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name,
            torch_dtype=torch.bfloat16,
        )
        self.last_log_probs: list[float] = []

    def make_generator_fn(self, goal_line: str, capture_log_probs: bool = False):
        """Returns generator_fn(id, state) compatible with kernel.admit_generate."""
        # Reset at factory time so stale probs are never read if generate is never called
        self.last_log_probs = []

        def generator_fn(artifact_id: str, state: "ReasoningState") -> str:
            text = (
                f"Artifact to generate: {artifact_id}\n\n"
                f"Goal: {goal_line}\n\n"
                f"Working memory:\n{state.format_wm()}\n\n"
                f"Generate the artifact:"
            )
            inputs = self.tokenizer(text, return_tensors='pt').to(self.model.device)
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_new_tokens_generator,
                    do_sample=True,
                    output_scores=capture_log_probs,
                    return_dict_in_generate=True,
                )
            prompt_len = inputs['input_ids'].shape[1]
            generated = output.sequences[0][prompt_len:]

            if capture_log_probs and output.scores:
                log_probs = []
                for token_id, score in zip(generated, output.scores):
                    lp = torch.log_softmax(score[0], dim=-1)[token_id].item()
                    log_probs.append(lp)
                self.last_log_probs = log_probs

            return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

        return generator_fn