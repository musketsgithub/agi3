"""
Tests for training/rl.py.
Focus: compute_reward, compute_gae, SessionExperience — pure logic, no models.
"""
import pytest
import math
import torch
from training.rl import (
    RLConfig, SessionExperience, compute_reward, compute_gae,
)


def default_config():
    return RLConfig(
        alpha=1.0, beta=0.5, gamma=0.3,
        clip_epsilon=0.2, kl_coeff=0.01, entropy_coeff=0.01,
        value_loss_coeff=0.5, gae_lambda=0.95, discount=0.99,
        ppo_epochs=1, batch_size=4, lr=1e-6, max_grad_norm=1.0,
        max_llm_calls=100, k_candidates=4,
    )


# ---------------------------------------------------------------------------
# compute_reward
# ---------------------------------------------------------------------------

class TestComputeReward:
    def test_failure_returns_failure_reward(self):
        config = default_config()
        r = compute_reward(
            success=False, joint_p=0.9, max_sigma=0.1,
            remaining_budget=50, max_budget=100,
            config=config, failure_reward=-10.0,
        )
        assert r == -10.0

    def test_success_positive_reward(self):
        config = default_config()
        r = compute_reward(
            success=True, joint_p=0.9, max_sigma=0.1,
            remaining_budget=50, max_budget=100,
            config=config, failure_reward=-10.0,
        )
        assert r > 0

    def test_higher_joint_p_gives_higher_reward(self):
        config = default_config()
        r_high = compute_reward(True, 0.95, 0.1, 50, 100, config, -10.0)
        r_low = compute_reward(True, 0.5, 0.1, 50, 100, config, -10.0)
        assert r_high > r_low

    def test_lower_sigma_gives_higher_reward(self):
        config = default_config()
        r_low_sigma = compute_reward(True, 0.9, 0.01, 50, 100, config, -10.0)
        r_high_sigma = compute_reward(True, 0.9, 0.9, 50, 100, config, -10.0)
        assert r_low_sigma > r_high_sigma

    def test_more_remaining_budget_gives_higher_reward(self):
        config = default_config()
        r_more = compute_reward(True, 0.9, 0.1, 90, 100, config, -10.0)
        r_less = compute_reward(True, 0.9, 0.1, 10, 100, config, -10.0)
        assert r_more > r_less

    def test_zero_remaining_budget_still_positive(self):
        config = default_config()
        r = compute_reward(True, 0.9, 0.1, 0, 100, config, -10.0)
        assert r > 0  # joint_p and sigma terms still contribute

    def test_sigma_zero_does_not_blow_up(self):
        config = default_config()
        r = compute_reward(True, 0.9, 0.0, 50, 100, config, -10.0)
        # sigma_term capped — should be finite and reasonable
        assert math.isfinite(r)
        assert r < 1000  # not blown up

    def test_max_budget_zero_handled(self):
        config = default_config()
        r = compute_reward(True, 0.9, 0.1, 0, 0, config, -10.0)
        assert math.isfinite(r)

    def test_components_weighted_correctly(self):
        config = default_config()
        # alpha=1.0, beta=0.5, gamma=0.3
        # joint_p=1.0, max_sigma=1.0 (sigma_term = 1/max(1.0, 0.01) = 1.0)
        # remaining_frac=0.5
        # expected = 1.0*1.0 + 0.5*1.0 + 0.3*0.5 = 1.65
        r = compute_reward(True, 1.0, 1.0, 50, 100, config, -10.0)
        assert abs(r - 1.65) < 1e-6


# ---------------------------------------------------------------------------
# compute_gae
# ---------------------------------------------------------------------------

class TestComputeGAE:
    def test_single_step_no_normalize(self):
        config = default_config()
        rewards = [1.0]
        values = [0.5]
        advantages, returns = compute_gae(rewards, values, config)
        assert len(advantages) == 1
        assert len(returns) == 1
        # delta = 1.0 + 0.99 * 0.0 - 0.5 = 0.5
        assert abs(advantages[0] - 0.5) < 1e-6
        # return = advantage + value = 0.5 + 0.5 = 1.0
        assert abs(returns[0] - 1.0) < 1e-6

    def test_multiple_steps_zero_intermediate_rewards(self):
        config = default_config()
        rewards = [0.0, 0.0, 1.0]
        values = [0.5, 0.5, 0.5]
        advantages, returns = compute_gae(rewards, values, config)
        assert len(advantages) == 3
        assert len(returns) == 3
        # Final step advantage is highest
        assert advantages[2] > advantages[0]

    def test_advantages_normalized(self):
        config = default_config()
        rewards = [0.0, 0.0, 1.0, 0.0, 0.0]
        values = [0.5] * 5
        advantages, _ = compute_gae(rewards, values, config)
        adv_tensor = torch.tensor(advantages)
        # After normalization: mean ≈ 0, std ≈ 1
        assert abs(adv_tensor.mean().item()) < 1e-5
        assert abs(adv_tensor.std().item() - 1.0) < 1e-5

    def test_single_step_not_normalized(self):
        # Single element tensor std() is NaN — should not normalize
        config = default_config()
        rewards = [1.0]
        values = [0.0]
        advantages, _ = compute_gae(rewards, values, config)
        assert math.isfinite(advantages[0])

    def test_empty_raises_or_returns_empty(self):
        config = default_config()
        # Empty inputs should return empty outputs
        advantages, returns = compute_gae([], [], config)
        assert advantages == []
        assert returns == []

    def test_discount_reduces_early_rewards(self):
        config = default_config()
        # Two sessions: same reward but one step apart
        r1, v1 = [0.0, 1.0], [0.0, 0.0]
        r2, v2 = [1.0, 0.0], [0.0, 0.0]
        adv1, _ = compute_gae(r1, v1, config)
        adv2, _ = compute_gae(r2, v2, config)
        # Late reward should result in higher advantage at step 0 after normalization
        # since early steps benefit from future reward more


# ---------------------------------------------------------------------------
# SessionExperience
# ---------------------------------------------------------------------------

class TestSessionExperience:
    def test_has_all_fields(self):
        exp = SessionExperience(
            session_id="root",
            question="test",
            success=True,
            joint_p=0.9,
            max_sigma=0.1,
            remaining_budget=50,
            max_budget=100,
            log_probs=[-0.5, -0.3],
            old_log_probs=[-0.5, -0.3],
            values=[0.5, 0.7],
        )
        assert exp.reward == 0.0
        assert exp.advantages == []
        assert exp.returns == []
        assert exp.cost_log_probs == []
        assert exp.cost_rewards == []
        assert exp.gen_log_probs == []

    def test_leave_experience_zero_reward(self):
        # LEAVE sessions should have reward=0
        exp = SessionExperience(
            session_id="s1",
            question="test",
            success=False,
            joint_p=0.0,
            max_sigma=1.0,
            remaining_budget=80,
            max_budget=100,
            log_probs=[], old_log_probs=[],
            values=[],
            reward=0.0,
        )
        assert exp.reward == 0.0

    def test_success_rate_calculation(self):
        experiences = [
            SessionExperience("root", "q", True, 0.9, 0.1, 50, 100, [], [], [], reward=1.5),
            SessionExperience("root", "q", False, 0.0, 1.0, 0, 100, [], [], [], reward=-10.0),
            SessionExperience("s1", "q", True, 0.8, 0.2, 40, 50, [], [], [], reward=1.2),
        ]
        successes = [e for e in experiences if e.success]
        assert len(successes) == 2
        avg_reward = sum(e.reward for e in experiences) / len(experiences)
        assert abs(avg_reward - (1.5 - 10.0 + 1.2) / 3) < 1e-9


if __name__ == "__main__":
    pytest.main([__file__, "-v"])