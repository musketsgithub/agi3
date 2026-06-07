"""
PNSR main entrypoint.

Usage:
  python main.py train --questions questions.txt --steps 1000
  python main.py infer --question "Is metformin safe for stage 3 CKD?"
"""
from __future__ import annotations
import argparse
import logging
import os

import config
from models import PNSRTrunk, PolicyHead, ValueHead, CostHead, ProbabilityModel, GeneratorModel
from training.rl import RLTrainer, PPOTrainer, RolloutCollector
from inference import InferenceEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model initialization
# ---------------------------------------------------------------------------

def build_models():
    """Instantiate all models sharing the same trunk."""
    logger.info(f"Loading base model: {config.MODEL.base_model_name}")

    trunk = PNSRTrunk(config.MODEL)
    value_head = ValueHead(trunk, config.MODEL)
    cost_head = CostHead(config.MODEL)
    policy_head = PolicyHead(trunk, cost_head)

    probability_model = ProbabilityModel(config.MODEL)
    generator = GeneratorModel(config.MODEL)

    return trunk, policy_head, value_head, cost_head, probability_model, generator


def build_api_models(api_model: str = "o4-mini"):
    """Instantiate API models for experiment mode. No GPU required."""
    from policy.model import PolicyModel as APIPolicyModel
    from policy.generator import GeneratorModel as APIGeneratorModel
    from probability.model import ProbabilityModel as APIProbabilityModel, APIValueModel

    policy = APIPolicyModel(model=api_model)
    probability = APIProbabilityModel(model=api_model)
    generator = APIGeneratorModel(model=api_model)
    value = APIValueModel()

    return policy, value, probability, generator


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(questions_file: str, n_steps: int):
    logger.info("Building models...")
    trunk, policy_head, value_head, cost_head, probability_model, generator = build_models()

    collector = RolloutCollector(
        policy_head=policy_head,
        value_head=value_head,
        cost_head=cost_head,
        generator=generator,
        probability_model=probability_model,
        model_config=config.MODEL,
        rl_config=config.RL,
    )

    ppo = PPOTrainer(
        trunk=trunk,
        policy_head=policy_head,
        value_head=value_head,
        cost_head=cost_head,
        generator=generator,
        config=config.RL,
    )

    trainer = RLTrainer(
        collector=collector,
        ppo=ppo,
        config=config.RL,
    )

    logger.info(f"Loading questions from {questions_file}")
    with open(questions_file) as f:
        questions = [line.strip() for line in f if line.strip()]

    logger.info(f"Starting training: {n_steps} steps, {len(questions)} questions")
    trainer.train(questions, n_steps)

    import torch
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    logger.info(f"Saving checkpoint to {config.CHECKPOINT_DIR}")
    torch.save(trunk.model.state_dict(), os.path.join(config.CHECKPOINT_DIR, "trunk.pt"))
    torch.save(value_head.mlp.state_dict(), os.path.join(config.CHECKPOINT_DIR, "value_head.pt"))
    torch.save(cost_head.head.state_dict(), os.path.join(config.CHECKPOINT_DIR, "cost_head.pt"))
    torch.save(probability_model.p_head.state_dict(), os.path.join(config.CHECKPOINT_DIR, "prob_p_head.pt"))
    torch.save(probability_model.sigma_head.state_dict(), os.path.join(config.CHECKPOINT_DIR, "prob_sigma_head.pt"))
    torch.save(generator.model.state_dict(), os.path.join(config.CHECKPOINT_DIR, "generator.pt"))
    logger.info("Checkpoint saved.")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def infer(question: str, use_api: bool = False, api_model: str = "o4-mini"):
    logger.info("Building models...")
    if use_api:
        logger.info(f"Using API models: {api_model}")
        policy, value, probability, generator = build_api_models(api_model)
    else:
        _, policy, value, _, probability, generator = build_models()

    engine = InferenceEngine(
        policy=policy,
        value=value,
        probability=probability,
        generator=generator,
        max_llm_calls=config.INFERENCE_MAX_LLM_CALLS,
        k=config.INFERENCE_K,
        c=config.INFERENCE_C,
        budget_multiplier=config.INFERENCE_BUDGET_MULTIPLIER,
    )

    logger.info(f"Running inference: {question}")
    result = engine.run(question)

    print(f"\nQuestion: {result.question}")
    print(f"Answer: {result.answer}")
    print(f"Success: {result.success}")
    print(f"Joint P: {result.joint_p:.3f}")
    print(f"Max sigma: {result.max_sigma:.3f}")
    print(f"LLM calls used: {result.llm_calls_used}")
    if result.artifact_id:
        print(f"Artifact: {result.artifact_id}")

    return result


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="PNSR")
    subparsers = parser.add_subparsers(dest="command")

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--questions", required=True)
    train_parser.add_argument("--steps", type=int, default=1000)

    infer_parser = subparsers.add_parser("infer")
    infer_parser.add_argument("--question", required=True)
    infer_parser.add_argument("--api", action="store_true", help="Use API models instead of local")
    infer_parser.add_argument("--api-model", default="o4-mini", help="API model name")

    args = parser.parse_args()

    if args.command == "train":
        train(args.questions, args.steps)
    elif args.command == "infer":
        infer(args.question, use_api=args.api, api_model=args.api_model)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()