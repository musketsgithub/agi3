"""
Central configuration for PNSR.
All hyperparameters in one place.
"""
from models import ModelConfig
from training.rl import RLConfig


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

MODEL = ModelConfig(
    base_model_name="meta-llama/Llama-3-8B-Instruct",
    d_model=4096,
    n_layers=32,
    budget_injection_layer=16,
    commit_token="[COMMIT]",
    max_new_tokens_policy=64,
    max_new_tokens_generator=2048,
    k_candidates=4,
    c_ucb=1.4,
    sft_lr=2e-5,
    rl_lr=1e-6,
    reward_failure=-10.0,
    budget_multiplier=2.0,
)


# ---------------------------------------------------------------------------
# RL training
# ---------------------------------------------------------------------------

RL = RLConfig(
    alpha=1.0,          # joint_p weight in reward
    beta=0.5,           # 1/max_sigma weight in reward
    gamma=0.3,          # remaining_budget weight in reward
    clip_epsilon=0.2,
    kl_coeff=0.01,
    entropy_coeff=0.01,
    value_loss_coeff=0.5,
    gae_lambda=0.95,
    discount=0.99,
    ppo_epochs=4,
    batch_size=32,
    lr=1e-6,
    max_grad_norm=1.0,
    max_llm_calls=100,
    k_candidates=4,
)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

INFERENCE_MAX_LLM_CALLS = 200
INFERENCE_K = 4
INFERENCE_C = 1.4
INFERENCE_BUDGET_MULTIPLIER = 2.0


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

CHECKPOINT_DIR = "checkpoints/"
LOG_DIR = "logs/"


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

DEVICE = "cuda"  # or "cpu" for testing