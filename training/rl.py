"""
RL Training Loop for PNSR.

Uses PPO with:
- Clipped surrogate objective
- Behavioral KL penalty (old vs new log probs)
- GAE for advantage estimation (lambda=0.95)
- Separate value, cost, generator head updates

Reward per session (including subgoals):
  reward = alpha * joint_p + beta * (1/max_sigma) + gamma * remaining_budget

Subgoal rewards collected at every level — dense credit assignment.
Probability model NOT trained here — it is the reward signal source.

Training order per step:
1. Collect N rollouts via MCTS
2. Read trajectory log from each MCTS instance
3. Compute rewards for root + all subgoals
4. Compute advantages via GAE
5. PPO update: policy + value + cost + generator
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
    ppo_epochs: int = 4
    batch_size: int = 32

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
    old_log_probs is a frozen copy taken at collection time — used as
    the denominator in the PPO importance ratio so ratio != 1 after updates.
    input_texts and generated_ids allow PPOTrainer to re-run the policy
    forward pass to get differentiable log probs for training.
    """
    session_id: str
    question: str
    success: bool
    joint_p: float
    max_sigma: float
    remaining_budget: int
    max_budget: int
    log_probs: list[float]
    old_log_probs: list[float]      # frozen at collection time
    values: list[float]
    input_texts: list[str] = field(default_factory=list)       # prompt at each step
    generated_ids: list[list[int]] = field(default_factory=list)  # token ids at each step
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

    remaining_frac = remaining_budget / max(max_budget, 1)
    MIN_SIGMA = 0.01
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
    rewards: per-step rewards (0 at every step except last)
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
    Runs MCTS and reads trajectory logs for RL training data.
    No instrumented wrappers needed — MCTS records trajectory directly.
    Generator log probs still captured via on_generate hook since the
    generator runs outside MCTS's expansion loop.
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
        experiences: list[SessionExperience] = []
        gen_log_probs_by_session: dict[str, list[float]] = {}

        def on_generate(generate_obj, kernel, state):
            goal_line = state.format_goal()
            session_id_local = state.session_id
            generator_fn = self.generator.make_generator_fn(goal_line, capture_log_probs=True)

            def instrumented_fn(artifact_id, s):
                result_text = generator_fn(artifact_id, s)
                gen_log_probs_by_session.setdefault(session_id_local, []).extend(
                    self.generator.last_log_probs
                )
                return result_text

            kernel.admit_generate(generate_obj, instrumented_fn,
                                  session_id=state.session_id,
                                  question=state.question)

        def make_factory(parent_session_id: str):
            def factory(subgoal, kernel, max_llm_calls: int) -> MCTSResult:
                child_id = subgoal.id
                child_mcts = MCTS(
                    session_id=child_id,
                    question=subgoal.target,
                    kernel=kernel,
                    policy=self.policy_head,
                    value=self.value_head,
                    probability=self.probability_model,
                    max_llm_calls=max_llm_calls,
                    k=self.rl_config.k_candidates,
                    budget_multiplier=self.model_config.budget_multiplier,
                    child_mcts_factory=make_factory(child_id),
                    on_generate=on_generate,
                )
                result = child_mcts.run()

                log_probs  = [s.log_prob       for s in child_mcts.trajectory]
                values     = [s.value          for s in child_mcts.trajectory]
                cost_lp    = [s.cost_log_prob  for s in child_mcts.trajectory
                              if s.cost_log_prob != 0.0]
                input_texts   = [s.input_text    for s in child_mcts.trajectory]
                generated_ids = [s.generated_ids for s in child_mcts.trajectory]
                # One cost reward per subgoal step: child outcome as signal
                child_outcome = (result.best_joint_p * (1 - result.best_max_sigma)
                                 if result.success else 0.0)
                cost_rewards_list = [child_outcome] * len(cost_lp)

                exp = self._build_experience(
                    session_id=child_id,
                    question=subgoal.target,
                    result=result,
                    max_budget=max_llm_calls,
                    log_probs=log_probs,
                    values=values,
                    input_texts=input_texts,
                    generated_ids=generated_ids,
                    cost_log_probs=cost_lp,
                    cost_rewards=cost_rewards_list,
                    gen_log_probs=gen_log_probs_by_session.get(child_id, []),
                )
                experiences.append(exp)
                return result
            return factory

        kernel = Kernel(session_id="root")
        root_mcts = MCTS(
            session_id="root",
            question=question,
            kernel=kernel,
            policy=self.policy_head,
            value=self.value_head,
            probability=self.probability_model,
            max_llm_calls=self.rl_config.max_llm_calls,
            k=self.rl_config.k_candidates,
            budget_multiplier=self.model_config.budget_multiplier,
            child_mcts_factory=make_factory("root"),
            on_generate=on_generate,
        )
        root_result = root_mcts.run()

        root_log_probs = [s.log_prob      for s in root_mcts.trajectory]
        root_values    = [s.value         for s in root_mcts.trajectory]
        root_cost_lp   = [s.cost_log_prob for s in root_mcts.trajectory
                          if s.cost_log_prob != 0.0]
        root_input_texts   = [s.input_text    for s in root_mcts.trajectory]
        root_generated_ids = [s.generated_ids for s in root_mcts.trajectory]
        root_outcome   = (root_result.best_joint_p * (1 - root_result.best_max_sigma)
                          if root_result.success else 0.0)
        root_cost_rewards = [root_outcome] * len(root_cost_lp)

        root_exp = self._build_experience(
            session_id="root",
            question=question,
            result=root_result,
            max_budget=self.rl_config.max_llm_calls,
            log_probs=root_log_probs,
            values=root_values,
            input_texts=root_input_texts,
            generated_ids=root_generated_ids,
            cost_log_probs=root_cost_lp,
            cost_rewards=root_cost_rewards,
            gen_log_probs=gen_log_probs_by_session.get("root", []),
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
        input_texts: list[str] = None,
        generated_ids: list[list[int]] = None,
        cost_log_probs: list[float] = None,
        cost_rewards: list[float] = None,
        gen_log_probs: list[float] = None,
    ) -> SessionExperience:
        remaining = max_budget - result.llm_calls_used

        did_leave = (result.best_kernel is not None and
                     any(f"FACT({session_id}, did, leave)" in line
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
                failure_reward=-10.0,
            )

        step_rewards = [0.0] * max(len(log_probs) - 1, 0) + [reward]

        # Pad values to match rewards length if needed
        padded_values = values + [0.0] * max(0, len(step_rewards) - len(values))

        advantages, returns = compute_gae(step_rewards, padded_values, self.rl_config)

        return SessionExperience(
            session_id=session_id,
            question=question,
            success=result.success,
            joint_p=result.best_joint_p,
            max_sigma=result.best_max_sigma,
            remaining_budget=remaining,
            max_budget=max_budget,
            log_probs=log_probs,
            old_log_probs=list(log_probs),  # frozen copy
            values=values,
            input_texts=input_texts or [],
            generated_ids=generated_ids or [],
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

    Uses old_log_probs from SessionExperience (frozen at collection time)
    as the importance ratio denominator — ratio is meaningful after the
    first update step unlike the original which always gave ratio=1.

    KL is behavioral: mean absolute difference between old and new log probs.
    True ref-policy KL would require re-running the trunk on stored inputs,
    which needs input texts stored in SessionExperience — future work.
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

        trainable_params = (
            list(trunk.model.parameters()) +
            list(value_head.mlp.parameters()) +
            list(cost_head.head.parameters()) +
            list(generator.model.parameters())
        )
        self.optimizer = optim.AdamW(trainable_params, lr=config.lr)

        self.cost_baseline = 0.0
        self.generator_baseline = 0.0
        self.baseline_alpha = 0.05

    def _compute_log_probs(self, input_texts: list[str], generated_ids_list: list[list[int]]) -> torch.Tensor:
        """
        Re-run policy forward pass on stored (input_text, generated_ids) pairs
        to get differentiable log probs for PPO training.

        For each step: concatenate input_text tokens with generated_ids,
        run a single forward pass, read log probs of the generated portion only.
        Returns a 1D tensor of per-step log probs with grad_fn.
        """
        step_log_probs = []
        for input_text, gen_ids in zip(input_texts, generated_ids_list):
            if not gen_ids:
                continue

            gen_ids_tensor = torch.tensor(gen_ids, device=self.trunk.model.device)

            # Tokenize input text
            input_enc = self.trunk.tokenizer(
                input_text, return_tensors='pt', truncation=True, max_length=512
            ).to(self.trunk.model.device)

            # Full sequence: input tokens + generated tokens
            full_ids = torch.cat([input_enc['input_ids'][0], gen_ids_tensor]).unsqueeze(0)

            # Forward pass — get logits for all positions
            outputs = self.trunk.model(input_ids=full_ids)
            logits = outputs.logits  # (1, seq_len, vocab_size)

            # Logits at position i predict token at position i+1
            # Generated tokens start at position input_len
            input_len = input_enc['input_ids'].shape[1]
            gen_logits = logits[0, input_len - 1: input_len - 1 + len(gen_ids)]

            # Log prob of each generated token
            log_probs_per_token = torch.nn.functional.log_softmax(gen_logits, dim=-1)
            token_log_probs = log_probs_per_token[
                torch.arange(len(gen_ids), device=self.trunk.model.device),
                gen_ids_tensor,
            ]
            # Sum log probs over generated sequence = log prob of full sequence
            step_log_probs.append(token_log_probs.sum())

        if not step_log_probs:
            return torch.zeros(0, requires_grad=True)
        return torch.stack(step_log_probs)

    def update(self, experiences: list[SessionExperience]):
        for _ in range(self.config.ppo_epochs):
            total_loss = torch.zeros(1, requires_grad=True).squeeze()

            for exp in experiences:
                if not exp.log_probs:
                    continue

                # Re-run forward pass if we have stored input texts — gives
                # differentiable log probs connected to model parameters.
                # Falls back to stored scalars (no grad) if texts not available
                # (e.g. API models, scripted mocks in tests).
                if exp.input_texts and exp.generated_ids:
                    log_probs = self._compute_log_probs(exp.input_texts, exp.generated_ids)
                    if len(log_probs) == 0:
                        continue
                else:
                    device = next(self.trunk.model.parameters()).device
                    log_probs = torch.tensor(exp.log_probs, dtype=torch.float32).to(device)

                old_log_probs = torch.tensor(exp.old_log_probs, dtype=torch.float32).to(log_probs.device)
                advantages    = torch.tensor(exp.advantages,    dtype=torch.float32).to(log_probs.device)
                returns       = torch.tensor(exp.returns,       dtype=torch.float32).to(log_probs.device)
                values        = torch.tensor(exp.values,        dtype=torch.float32).to(log_probs.device)

                # Align lengths — values may be shorter than log_probs if
                # some expansions produced no children
                min_len = min(len(log_probs), len(values), len(advantages), len(returns))
                log_probs     = log_probs[:min_len]
                old_log_probs = old_log_probs[:min_len]
                advantages    = advantages[:min_len]
                returns       = returns[:min_len]
                values        = values[:min_len]

                # PPO clipped surrogate
                ratio   = torch.exp(log_probs - old_log_probs)
                clipped = torch.clamp(ratio,
                                      1 - self.config.clip_epsilon,
                                      1 + self.config.clip_epsilon)
                policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(values, returns)

                # Behavioral KL — meaningful once old and new diverge
                kl_loss = (old_log_probs - log_probs).abs().mean()

                # Entropy bonus
                entropy = -(log_probs * torch.exp(log_probs)).mean()

                # Cost head REINFORCE
                cost_reinforce_loss = torch.tensor(0.0)
                if exp.cost_log_probs:
                    cost_lp  = torch.tensor(exp.cost_log_probs, dtype=torch.float32)
                    cost_adv = torch.tensor(
                        [r - self.cost_baseline for r in exp.cost_rewards],
                        dtype=torch.float32,
                    )
                    min_cost = min(len(cost_lp), len(cost_adv))
                    cost_reinforce_loss = -(cost_lp[:min_cost] * cost_adv[:min_cost]).mean()
                    for r in exp.cost_rewards:
                        self.cost_baseline = ((1 - self.baseline_alpha) * self.cost_baseline
                                              + self.baseline_alpha * r)

                # Generator REINFORCE
                gen_reinforce_loss = torch.tensor(0.0)
                if exp.gen_log_probs:
                    gen_lp  = torch.tensor(exp.gen_log_probs, dtype=torch.float32)
                    gen_adv = exp.reward - self.generator_baseline
                    gen_reinforce_loss = -(gen_lp * gen_adv).mean()
                    self.generator_baseline = ((1 - self.baseline_alpha) * self.generator_baseline
                                               + self.baseline_alpha * exp.reward)

                loss = (policy_loss
                        + self.config.value_loss_coeff * value_loss
                        + self.config.kl_coeff * kl_loss
                        - self.config.entropy_coeff * entropy
                        + cost_reinforce_loss
                        + gen_reinforce_loss)

                total_loss = total_loss + loss

            self.optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(
                [p for p in self.trunk.model.parameters() if p.requires_grad],
                self.config.max_grad_norm,
            )
            self.optimizer.step()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

class RLTrainer:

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
        all_experiences: list[SessionExperience] = []

        for question in questions:
            experiences = self.collector.collect(question)
            all_experiences.extend(experiences)

        self.ppo.update(all_experiences)
        self.step += 1

        successes  = [e for e in all_experiences if e.success]
        avg_reward = sum(e.reward for e in all_experiences) / max(len(all_experiences), 1)
        success_rate = len(successes) / max(len(all_experiences), 1)
        print(f"Step {self.step} | "
              f"sessions={len(all_experiences)} | "
              f"success_rate={success_rate:.2f} | "
              f"avg_reward={avg_reward:.3f}")

    def train(self, questions: list[str], n_steps: int):
        for i in range(n_steps):
            batch = questions[i * self.config.batch_size:
                              (i + 1) * self.config.batch_size]
            if not batch:
                batch = questions[:self.config.batch_size]
            self.train_step(batch)