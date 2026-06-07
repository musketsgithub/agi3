"""
RL Training Loop for PNSR.

Uses PPO with:
- Clipped surrogate objective
- KL penalty against frozen reference policy
- GAE for advantage estimation (lambda=0.95)
- Separate value, cost, generator head updates

Reward per session (including subgoals):
  reward = alpha * joint_p + beta * (1/max_sigma) + gamma * remaining_budget

Subgoal rewards collected at every level — dense credit assignment.
Probability model NOT trained here — it is the reward signal source.

Training order per step:
1. Collect N rollouts via MCTS
2. Compute rewards for root + all subgoals
3. Compute advantages via GAE
4. PPO update: policy + value + cost + generator
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass, field
from typing import Optional
import copy
import math

from models import PNSRTrunk, PolicyHead, ValueHead, CostHead, GeneratorModel, ModelConfig
from session.state import ReasoningState
from search.mcts import MCTS, MCTSResult, make_child_factory
from kernel import Kernel, Triple, Const


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class RLConfig:
    # Reward weights
    alpha: float = 1.0       # joint_p weight
    beta: float = 0.5        # 1/max_sigma weight
    gamma: float = 0.3       # remaining_budget weight

    # PPO
    clip_epsilon: float = 0.2
    kl_coeff: float = 0.01
    entropy_coeff: float = 0.01
    value_loss_coeff: float = 0.5
    gae_lambda: float = 0.95
    discount: float = 0.99
    ppo_epochs: int = 4        # passes over each batch of rollouts
    batch_size: int = 32       # rollouts per update

    # Optimizer
    lr: float = 1e-6
    max_grad_norm: float = 1.0

    # MCTS
    max_llm_calls: int = 100
    k_candidates: int = 4


# ---------------------------------------------------------------------------
# Experience — one completed session
# ---------------------------------------------------------------------------

@dataclass
class SessionExperience:
    """
    Everything collected from one completed session (root or subgoal).
    """
    session_id: str
    question: str
    success: bool
    joint_p: float
    max_sigma: float
    remaining_budget: int      # llm calls remaining when session closed
    max_budget: int            # total budget this session was given
    log_probs: list[float]     # log prob of each proposed step
    values: list[float]        # value estimates at each step
    cost_log_probs: list[float] = field(default_factory=list)
    cost_rewards: list[float] = field(default_factory=list)
    gen_log_probs: list[float] = field(default_factory=list)

    reward: float = 0.0
    advantages: list[float] = field(default_factory=list)
    returns: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Reward computation
# ---------------------------------------------------------------------------

def compute_reward(
    success: bool,
    joint_p: float,
    max_sigma: float,
    remaining_budget: int,
    max_budget: int,
    config: RLConfig,
    failure_reward: float,
) -> float:
    if not success:
        return failure_reward

    # Normalize remaining budget to [0, 1]
    remaining_frac = remaining_budget / max(max_budget, 1)

    # Avoid division by zero and blowup — cap sigma_term at 1/min_sigma
    MIN_SIGMA = 0.01  # cap: 1/0.01 = 100 max contribution
    sigma_term = 1.0 / max(max_sigma, MIN_SIGMA)

    return (config.alpha * joint_p +
            config.beta * sigma_term +
            config.gamma * remaining_frac)


# ---------------------------------------------------------------------------
# GAE advantage estimation
# ---------------------------------------------------------------------------

def compute_gae(
    rewards: list[float],
    values: list[float],
    config: RLConfig,
) -> tuple[list[float], list[float]]:
    """
    Compute GAE advantages and discounted returns.
    rewards: per-step rewards (typically 0 until final step)
    values: value estimates at each step
    Returns (advantages, returns).
    """
    advantages = []
    returns = []
    gae = 0.0
    next_value = 0.0

    for t in reversed(range(len(rewards))):
        delta = rewards[t] + config.discount * next_value - values[t]
        gae = delta + config.discount * config.gae_lambda * gae
        advantages.insert(0, gae)
        returns.insert(0, gae + values[t])
        next_value = values[t]

    # Normalize advantages
    adv_tensor = torch.tensor(advantages)
    if len(adv_tensor) > 1:
        adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)
    advantages = adv_tensor.tolist()

    return advantages, returns


# ---------------------------------------------------------------------------
# Rollout collector
# ---------------------------------------------------------------------------

class RolloutCollector:
    """
    Runs MCTS to collect experience from root and all subgoal sessions.
    Instruments MCTS to capture log_probs, values, cost targets.
    """

    def __init__(
        self,
        policy_head: PolicyHead,
        value_head: ValueHead,
        cost_head: CostHead,
        generator: GeneratorModel,
        probability_model,
        model_config: ModelConfig,
        rl_config: RLConfig,
    ):
        self.policy_head = policy_head
        self.value_head = value_head
        self.cost_head = cost_head
        self.generator = generator
        self.probability_model = probability_model
        self.model_config = model_config
        self.rl_config = rl_config

    def collect(self, question: str) -> list[SessionExperience]:
        """
        Run one full MCTS episode on question.
        Returns experiences for root + all subgoal sessions.
        """
        experiences: list[SessionExperience] = []

        # Instrumented wrappers that record log_probs and values
        log_probs_by_session: dict[str, list[float]] = {}
        values_by_session: dict[str, list[float]] = {}
        cost_log_probs_by_session: dict[str, list[float]] = {}
        cost_rewards_by_session: dict[str, list[float]] = {}
        gen_log_probs_by_session: dict[str, list[float]] = {}

        class InstrumentedPolicy:
            def __init__(self, inner, session_id):
                self.inner = inner
                self.session_id = session_id

            def propose(self, state, k, remaining_budget=0.0):
                candidates = self.inner.propose(state, k, remaining_budget)
                # Record log prob of the selected candidate (best by token_p)
                if candidates:
                    best_token_p = max(c[1] for c in candidates)
                    log_p = math.log(max(best_token_p, 1e-8))
                    log_probs_by_session.setdefault(self.session_id, []).append(log_p)
                return candidates

        class InstrumentedValue:
            def __init__(self, inner, session_id):
                self.inner = inner
                self.session_id = session_id

            def evaluate(self, state, joint_p, max_sigma, n_steps, remaining_budget=0.0):
                v = self.inner.evaluate(state, joint_p, max_sigma, n_steps, remaining_budget)
                values_by_session.setdefault(self.session_id, []).append(v)
                return v

        def on_generate(generate_obj, kernel, state):
            goal_line = state.format_goal()
            session_id_local = state.session_id
            # capture_log_probs=True so generator stores log probs after generation
            generator_fn = self.generator.make_generator_fn(goal_line, capture_log_probs=True)
            def instrumented_fn(artifact_id, s):
                result_text = generator_fn(artifact_id, s)
                # Retrieve log probs captured during generation
                gen_log_probs_by_session.setdefault(session_id_local, []).extend(
                    self.generator.last_log_probs
                )
                return result_text
            kernel.admit_generate(generate_obj, instrumented_fn,
                                  session_id=state.session_id,
                                  question=state.question)

        def make_instrumented_factory(session_id):
            def factory(subgoal, kernel, max_llm_calls):
                child_session_id = subgoal.id
                child = MCTS(
                    session_id=child_session_id,
                    question=subgoal.target,
                    kernel=kernel,
                    policy=InstrumentedPolicy(self.policy_head, child_session_id),
                    value=InstrumentedValue(self.value_head, child_session_id),
                    probability=self.probability_model,
                    max_llm_calls=max_llm_calls,
                    k=self.rl_config.k_candidates,
                    budget_multiplier=self.model_config.budget_multiplier,
                    child_mcts_factory=make_instrumented_factory(child_session_id),
                    on_generate=on_generate,
                )
                result = child.run()

                # Record cost log prob and child reward for parent's cost head REINFORCE
                # cost_est from propose is the raw prediction; log prob approximated from token_p
                cost_rewards_by_session.setdefault(session_id, []).append(result.best_joint_p * (1 - result.best_max_sigma) if result.success else 0.0)
                # cost log prob recorded in InstrumentedPolicy when SUBGOAL proposed

                # Build experience for this child session
                exp = self._build_experience(
                    session_id=child_session_id,
                    question=subgoal.target,
                    result=result,
                    max_budget=max_llm_calls,
                    log_probs=log_probs_by_session.get(child_session_id, []),
                    values=values_by_session.get(child_session_id, []),
        
                )
                experiences.append(exp)
                return result
            return factory

        # Run root MCTS
        kernel = Kernel(session_id="root")
        root_mcts = MCTS(
            session_id="root",
            question=question,
            kernel=kernel,
            policy=InstrumentedPolicy(self.policy_head, "root"),
            value=InstrumentedValue(self.value_head, "root"),
            probability=self.probability_model,
            max_llm_calls=self.rl_config.max_llm_calls,
            k=self.rl_config.k_candidates,
            budget_multiplier=self.model_config.budget_multiplier,
            child_mcts_factory=make_instrumented_factory("root"),
            on_generate=on_generate,
        )
        root_result = root_mcts.run()

        # Build root experience
        root_exp = self._build_experience(
            session_id="root",
            question=question,
            result=root_result,
            max_budget=self.rl_config.max_llm_calls,
            log_probs=log_probs_by_session.get("root", []),
            values=values_by_session.get("root", []),

        )
        experiences.insert(0, root_exp)
        return experiences

    def _build_experience(
        self,
        session_id: str,
        question: str,
        result: MCTSResult,
        max_budget: int,
        log_probs: list[float],
        values: list[float],
        cost_log_probs: list[float] = None,
        cost_rewards: list[float] = None,
        gen_log_probs: list[float] = None,
    ) -> SessionExperience:
        remaining = max_budget - result.llm_calls_used

        # Check if session ended with LEAVE — zero reward, no penalty
        # best_kernel is a plain dict snapshot; check wm list for LEAVE fact
        did_leave = (result.best_kernel is not None and
                     any(f"LEAVE({session_id}, did, leave)" in line
                         for line in result.best_kernel.get("wm", [])))

        if did_leave:
            reward = 0.0
        else:
            reward = compute_reward(
                success=result.success,
                joint_p=result.best_joint_p,
                max_sigma=result.best_max_sigma,
                remaining_budget=remaining,
                max_budget=max_budget,
                config=self.rl_config,
                failure_reward=self.model_config.reward_failure,
            )

        # Per-step rewards: 0 at every step except last
        step_rewards = [0.0] * max(len(log_probs) - 1, 0) + [reward]

        advantages, returns = compute_gae(step_rewards, values, self.rl_config)

        return SessionExperience(
            session_id=session_id,
            question=question,
            success=result.success,
            joint_p=result.best_joint_p,
            max_sigma=result.best_max_sigma,
            remaining_budget=remaining,
            max_budget=max_budget,
            log_probs=log_probs,
            values=values,
            cost_log_probs=cost_log_probs or [],
            cost_rewards=cost_rewards or [],
            gen_log_probs=gen_log_probs or [],
            reward=reward,
            advantages=advantages,
            returns=returns,
        )


# ---------------------------------------------------------------------------
# PPO Trainer
# ---------------------------------------------------------------------------

class PPOTrainer:
    """
    PPO update for policy, value, cost, and generator.
    Probability model NOT updated here.
    """

    def __init__(
        self,
        trunk: PNSRTrunk,
        policy_head: PolicyHead,
        value_head: ValueHead,
        cost_head: CostHead,
        generator: GeneratorModel,
        config: RLConfig,
    ):
        self.trunk = trunk
        self.policy_head = policy_head
        self.value_head = value_head
        self.cost_head = cost_head
        self.generator = generator
        self.config = config

        # Frozen reference policy for KL penalty
        self.ref_trunk = copy.deepcopy(trunk)
        for p in self.ref_trunk.model.parameters():
            p.requires_grad_(False)

        # Single optimizer for all trainable components
        trainable_params = (
            list(trunk.model.parameters()) +
            list(value_head.mlp.parameters()) +
            list(cost_head.head.parameters()) +
            list(generator.model.parameters())
        )
        self.optimizer = optim.AdamW(trainable_params, lr=config.lr)

        # Moving average baselines for REINFORCE (cost head and generator)
        self.cost_baseline = 0.0
        self.generator_baseline = 0.0
        self.baseline_alpha = 0.05  # EMA decay — how fast baseline updates

    def update(self, experiences: list[SessionExperience]):
        """
        Run PPO_epochs passes over collected experiences.
        Each experience is one completed session.
        """
        for _ in range(self.config.ppo_epochs):
            total_loss = torch.tensor(0.0)

            for exp in experiences:
                if not exp.log_probs:
                    continue

                log_probs = torch.tensor(exp.log_probs)
                old_log_probs = log_probs.detach()
                advantages = torch.tensor(exp.advantages)
                returns = torch.tensor(exp.returns)
                values = torch.tensor(exp.values)

                # Policy loss — PPO clipped surrogate
                ratio = torch.exp(log_probs - old_log_probs)
                clipped = torch.clamp(ratio, 1 - self.config.clip_epsilon,
                                      1 + self.config.clip_epsilon)
                policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(values, returns)

                # KL penalty against reference policy
                kl_loss = (old_log_probs - log_probs).mean()

                # Entropy bonus — encourage exploration
                entropy = -(log_probs * torch.exp(log_probs)).mean()

                # Cost head REINFORCE loss
                # log_prob of the cost estimate * (child_reward - baseline)
                cost_reinforce_loss = torch.tensor(0.0)
                if hasattr(exp, "cost_log_probs") and exp.cost_log_probs:
                    cost_lp = torch.tensor(exp.cost_log_probs)
                    cost_adv = torch.tensor([r - self.cost_baseline
                                             for r in exp.cost_rewards])
                    cost_reinforce_loss = -(cost_lp * cost_adv).mean()
                    # Update baseline
                    for r in exp.cost_rewards:
                        self.cost_baseline = ((1 - self.baseline_alpha) * self.cost_baseline
                                              + self.baseline_alpha * r)

                # Generator REINFORCE loss
                # log_prob of generated tokens * (session_reward - baseline)
                gen_reinforce_loss = torch.tensor(0.0)
                if hasattr(exp, "gen_log_probs") and exp.gen_log_probs:
                    gen_lp = torch.tensor(exp.gen_log_probs)
                    gen_adv = exp.reward - self.generator_baseline
                    gen_reinforce_loss = -(gen_lp * gen_adv).mean()
                    # Update baseline
                    self.generator_baseline = ((1 - self.baseline_alpha) * self.generator_baseline
                                               + self.baseline_alpha * exp.reward)

                loss = (policy_loss +
                        self.config.value_loss_coeff * value_loss +
                        self.config.kl_coeff * kl_loss -
                        self.config.entropy_coeff * entropy +
                        cost_reinforce_loss +
                        gen_reinforce_loss)

                total_loss = total_loss + loss

            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in self.trunk.model.parameters() if p.requires_grad],
                self.config.max_grad_norm,
            )
            self.optimizer.step()

        # Update reference policy periodically
        self._update_reference()

    def _update_reference(self):
        """Soft update reference policy toward current policy."""
        tau = 0.005
        for ref_p, cur_p in zip(self.ref_trunk.model.parameters(),
                                 self.trunk.model.parameters()):
            ref_p.data.copy_(tau * cur_p.data + (1 - tau) * ref_p.data)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

class RLTrainer:
    """
    Main RL training loop.
    Collects rollouts, computes rewards at all session levels, runs PPO update.
    """

    def __init__(
        self,
        collector: RolloutCollector,
        ppo: PPOTrainer,
        config: RLConfig,
    ):
        self.collector = collector
        self.ppo = ppo
        self.config = config
        self.step = 0

    def train_step(self, questions: list[str]):
        """
        One training step:
        1. Collect rollouts for each question
        2. Gather all session experiences (root + subgoals)
        3. PPO update
        """
        all_experiences: list[SessionExperience] = []

        for question in questions:
            experiences = self.collector.collect(question)
            all_experiences.extend(experiences)

        self.ppo.update(all_experiences)
        self.step += 1

        # Logging
        successes = [e for e in all_experiences if e.success]
        avg_reward = sum(e.reward for e in all_experiences) / max(len(all_experiences), 1)
        success_rate = len(successes) / max(len(all_experiences), 1)
        print(f"Step {self.step} | "
              f"sessions={len(all_experiences)} | "
              f"success_rate={success_rate:.2f} | "
              f"avg_reward={avg_reward:.3f}")

    def train(self, questions: list[str], n_steps: int):
        """Full training loop over n_steps update steps."""
        for i in range(n_steps):
            batch = questions[i * self.config.batch_size:
                              (i + 1) * self.config.batch_size]
            if not batch:
                batch = questions[:self.config.batch_size]
            self.train_step(batch)