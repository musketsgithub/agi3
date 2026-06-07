"""
Model architectures for PNSR.

All models share a base LLM trunk.
Heads are attached for different purposes:
  - Policy head: autoregressive next step generation
  - Value head: scalar reward estimate, reads last hidden state
  - Cost head: subgoal subtree cost estimate, reads last hidden state

Special vocabulary tokens:
  [COMMIT] - policy emits this to signal early subgoal execution

Budget injection:
  remaining_budget injected as scalar into residual stream at middle layer.


"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from session.state import ReasoningState


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    # Base LLM
    base_model_name: str = "placeholder"
    d_model: int = 4096
    n_layers: int = 32
    budget_injection_layer: int = 16   # ~50% depth

    # Special tokens
    commit_token: str = "[COMMIT]"

    # MCTS
    k_candidates: int = 4
    c_ucb: float = 1.4

    # Training
    sft_lr: float = 2e-5
    rl_lr: float = 1e-6
    reward_failure: float = -10.0


# ---------------------------------------------------------------------------
# Base trunk
# ---------------------------------------------------------------------------

class PNSRTrunk:
    """
    Shared LLM trunk. All heads attach here.
    Injects remaining_budget into residual stream at budget_injection_layer.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        # placeholder: self.lm = load_base_model(config.base_model_name)
        # placeholder: self.budget_projection = nn.Parameter(torch.zeros(config.d_model))

    def forward(self, tokens, remaining_budget: Optional[float] = None):
        """
        Forward pass. Injects remaining_budget at middle layer if provided.
        Returns hidden states for all token positions.
        """
        # placeholder:
        # hidden = self.lm(tokens, inject_at=self.config.budget_injection_layer,
        #                  inject_vec=remaining_budget * self.budget_projection)
        # return hidden
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Policy head
# ---------------------------------------------------------------------------

class PolicyHead:
    """
    Autoregressive next-step generation.
    Outputs one line of formal language per call.
    Also detects [COMMIT] token in output.
    """

    def __init__(self, trunk: PNSRTrunk):
        self.trunk = trunk
        # placeholder: self.lm_head = nn.Linear(config.d_model, vocab_size)

    def propose(
        self,
        state: "ReasoningState",
        remaining_budget: Optional[float] = None,
        k: int = 4,
    ) -> list[tuple[str, float, bool, Optional[float]]]:
        """
        Sample k candidate next steps from current reasoning state.
        Returns list of (line, token_probability, commit_flag, cost_estimate).
        commit_flag: True if [COMMIT] token appeared in that candidate.
        cost_estimate: predicted total steps from cost head, only set for SUBGOAL
        candidates (same forward pass), None for all others.
        """
        # placeholder:
        # tokens = tokenize(state.format_goal(), state.format_wm())
        # hidden = self.trunk.forward(tokens, remaining_budget)
        # candidates = sample_k(hidden, self.lm_head, k)
        # return [(strip_commit(c.text), c.token_p, has_commit(c.text),
        #          cost_head(hidden[-1]) if is_subgoal(c.text) else None)
        #         for c in candidates]
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Value head
# ---------------------------------------------------------------------------

class ValueHead:
    """
    Estimates expected future reward from current partial state.
    Reads hidden state at last token position.
    Receives numeric features: joint_p, max_sigma, n_steps.
    """

    def __init__(self, trunk: PNSRTrunk, config: ModelConfig):
        self.trunk = trunk
        self.config = config
        # placeholder: self.mlp = nn.Sequential(
        #     nn.Linear(config.d_model + 3, 256),
        #     nn.GELU(),
        #     nn.Linear(256, 1),
        # )

    def evaluate(
        self,
        state: "ReasoningState",
        joint_p: float,
        max_sigma: float,
        n_steps: int,
        remaining_budget: Optional[float] = None,
    ) -> float:
        """
        Returns scalar value estimate in [0, 1].
        numeric_features = [joint_p, max_sigma, n_steps] concatenated onto
        last hidden state.
        remaining_budget injected into trunk residual stream, not passed here.
        """
        # placeholder:
        # tokens = tokenize(state.format_goal(), state.format_wm())
        # hidden = self.trunk.forward(tokens, remaining_budget)
        # value_hidden = hidden[-1]
        # features = torch.tensor([joint_p, max_sigma, n_steps])
        # return self.mlp(torch.cat([value_hidden, features])).squeeze()
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Cost head
# ---------------------------------------------------------------------------

class CostHead:
    """
    Predicts total compute cost (steps) of a subgoal subtree.
    Reads hidden state at last token position, called after SUBGOAL lines.
    SFT pretrained on (subgoal, actual_total_steps) pairs.
    RL refines on actual realized costs.
    """

    def __init__(self, trunk: PNSRTrunk, config: ModelConfig):
        self.trunk = trunk
        self.config = config
        # placeholder: self.head = nn.Linear(config.d_model, 1)

    def predict_cost(
        self,
        state: "ReasoningState",
        remaining_budget: Optional[float] = None,
    ) -> float:
        """
        Returns predicted total steps for the subgoal subtree.
        Called immediately after a SUBGOAL line is generated.
        """
        # placeholder:
        # tokens = tokenize(state.format_goal(), state.format_wm())
        # hidden = self.trunk.forward(tokens, remaining_budget)
        # cost_hidden = hidden[-1]
        # return self.head(cost_hidden).squeeze()
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Probability model
# ---------------------------------------------------------------------------

class ProbabilityModel:
    """
    Separate model (same base architecture as trunk) that scores
    candidate FACTs and RULEs with calibrated P and sigma.
    Trained on crowdsourced binary judgments.
    Fast inference critical — called at every MCTS step.
    Two-head output: P (Brier loss) and sigma (uncertainty of P).
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        # placeholder: self.trunk = load_base_model(config.base_model_name)
        # placeholder: self.p_head = nn.Linear(config.d_model, 1)
        # placeholder: self.sigma_head = nn.Linear(config.d_model, 1)

    def score(
        self,
        state: "ReasoningState",
        candidate,   # Triple or Rule
    ) -> tuple[float, float]:
        """
        Returns (p, sigma) for a candidate claim given WM context.
        Tokenizes: [WM...] [CANDIDATE] and reads last hidden state.
        """
        # placeholder:
        # tokens = tokenize(state.format_wm(), repr(candidate))
        # hidden = self.trunk(tokens)
        # p = torch.sigmoid(self.p_head(hidden[-1]))
        # sigma = torch.sigmoid(self.sigma_head(hidden[-1]))
        # return p.item(), sigma.item()
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Generator model
# ---------------------------------------------------------------------------

class GeneratorModel:
    """
    Separate model for artifact generation (essays, plans, code etc).
    Called by kernel when GENERATE(id) is admitted.
    Receives full WM as context, produces raw text.
    No probability outputs — pure generation.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        # placeholder: self.lm = load_base_model(config.base_model_name)

    def generate(self, tokens) -> str:
        """
        Generate artifact content from WM context tokens.
        Returns raw text string.
        """
        # placeholder:
        # return self.lm.generate(tokens, max_new_tokens=2048)
        raise NotImplementedError