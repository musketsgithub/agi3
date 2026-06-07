"""
Tests for models.py.
Mocks HuggingFace model/tokenizer to test architecture logic without GPU.
Focus: BudgetInjectionHook, compute_token_probability, ModelConfig,
       ValueHead/CostHead pure tensor logic.
"""
import pytest
import math
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch
from models import (
    ModelConfig, BudgetInjectionHook, compute_token_probability,
    ValueHead, CostHead,
)


# ---------------------------------------------------------------------------
# ModelConfig
# ---------------------------------------------------------------------------

class TestModelConfig:
    def test_defaults(self):
        config = ModelConfig()
        assert config.d_model == 4096
        assert config.n_layers == 32
        assert config.budget_injection_layer == 16
        assert config.commit_token == "[COMMIT]"
        assert config.k_candidates == 4

    def test_custom(self):
        config = ModelConfig(d_model=768, n_layers=12, budget_injection_layer=6)
        assert config.d_model == 768
        assert config.budget_injection_layer == 6


# ---------------------------------------------------------------------------
# BudgetInjectionHook
# ---------------------------------------------------------------------------

class TestBudgetInjectionHook:
    def test_zero_budget_no_injection(self):
        hook = BudgetInjectionHook(d_model=8)
        hook.set_budget(0.0)
        hidden = torch.ones(1, 4, 8)
        # With zero budget, projection (zeros) * 0 = zeros added
        output = hook(None, None, hidden)
        assert torch.allclose(output, hidden)

    def test_set_budget(self):
        hook = BudgetInjectionHook(d_model=8)
        hook.set_budget(0.5)
        assert hook.remaining_budget == 0.5

    def test_tuple_output_preserved(self):
        hook = BudgetInjectionHook(d_model=8)
        hook.set_budget(0.0)
        hidden = torch.ones(1, 4, 8)
        extra = torch.tensor([1.0])
        output = hook(None, None, (hidden, extra))
        assert isinstance(output, tuple)
        assert len(output) == 2
        assert torch.allclose(output[0], hidden)
        assert torch.allclose(output[1], extra)

    def test_nonzero_budget_with_nonzero_projection(self):
        hook = BudgetInjectionHook(d_model=4)
        # Manually set projection to ones
        hook.budget_projection.data = torch.ones(4)
        hook.set_budget(2.0)
        hidden = torch.zeros(1, 2, 4)
        output = hook(None, None, hidden)
        # Expected: hidden + 2.0 * ones = 2.0 everywhere
        assert torch.allclose(output, torch.full((1, 2, 4), 2.0))

    def test_projection_initialized_to_zeros(self):
        hook = BudgetInjectionHook(d_model=16)
        assert torch.all(hook.budget_projection.data == 0.0)

    def test_is_nn_parameter(self):
        hook = BudgetInjectionHook(d_model=8)
        assert isinstance(hook.budget_projection, nn.Parameter)


# ---------------------------------------------------------------------------
# compute_token_probability
# ---------------------------------------------------------------------------

class TestComputeTokenProbability:
    def test_single_token_certain(self):
        # One token, score makes that token have prob 1.0
        vocab_size = 10
        token_id = torch.tensor(3)
        score = torch.full((1, vocab_size), -1e9)
        score[0, 3] = 0.0  # log prob 0 after softmax = prob 1.0
        result = compute_token_probability(
            torch.tensor([3]),
            (score,)
        )
        assert abs(result - 1.0) < 1e-3

    def test_uniform_distribution(self):
        vocab_size = 4
        token_id = torch.tensor(0)
        score = torch.zeros(1, vocab_size)  # uniform: each prob = 0.25
        result = compute_token_probability(
            torch.tensor([0]),
            (score,)
        )
        assert abs(result - 0.25) < 1e-3

    def test_two_tokens_product(self):
        vocab_size = 4
        # Each token has prob 0.5
        score = torch.zeros(1, vocab_size)
        score[0, 0] = math.log(2)  # token 0 gets ~0.5
        result = compute_token_probability(
            torch.tensor([0, 0]),
            (score, score)
        )
        # ~0.5 * 0.5 = ~0.25
        assert result < 0.5

    def test_empty_sequence(self):
        result = compute_token_probability(
            torch.tensor([], dtype=torch.long),
            ()
        )
        assert abs(result - 1.0) < 1e-9  # exp(0) = 1.0

    def test_score_shape_batch_first(self):
        # scores should be (batch_size, vocab_size) — batch_size=1
        vocab_size = 10
        score = torch.zeros(1, vocab_size)  # correct shape
        # Should not raise
        result = compute_token_probability(
            torch.tensor([0]),
            (score,)
        )
        assert math.isfinite(result)


# ---------------------------------------------------------------------------
# ValueHead (pure tensor logic, no trunk)
# ---------------------------------------------------------------------------

class TestValueHeadLogic:
    def test_mlp_output_in_range(self):
        # Test the MLP architecture produces [0,1] output
        d_model = 8
        mlp = nn.Sequential(
            nn.Linear(d_model + 3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        last_hidden = torch.randn(1, d_model)
        features = torch.tensor([[0.9, 0.1, 5.0]])
        x = torch.cat([last_hidden, features], dim=-1)
        output = mlp(x).item()
        assert 0.0 <= output <= 1.0

    def test_mlp_deterministic(self):
        d_model = 8
        mlp = nn.Sequential(
            nn.Linear(d_model + 3, 16),
            nn.GELU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        last_hidden = torch.randn(1, d_model)
        features = torch.tensor([[0.9, 0.1, 5.0]])
        x = torch.cat([last_hidden, features], dim=-1)
        out1 = mlp(x).item()
        out2 = mlp(x).item()
        assert out1 == out2


# ---------------------------------------------------------------------------
# CostHead (pure tensor logic)
# ---------------------------------------------------------------------------

class TestCostHeadLogic:
    def test_predict_cost_non_negative(self):
        head = nn.Linear(8, 1)
        last_hidden = torch.randn(1, 8)
        # relu ensures non-negative
        cost = torch.relu(head(last_hidden)).item()
        assert cost >= 0.0

    def test_predict_cost_from_hidden(self):
        config = ModelConfig(d_model=8)
        cost_head = CostHead(config)
        hidden = torch.randn(1, 8)
        cost = cost_head.predict_cost_from_hidden(hidden)
        assert isinstance(cost, float)
        assert cost >= 0.0  # relu ensures non-negative


if __name__ == "__main__":
    pytest.main([__file__, "-v"])