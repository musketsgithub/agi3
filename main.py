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

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    logger.info(f"Saving checkpoint to {config.CHECKPOINT_DIR}")
    # placeholder: torch.save(trunk.model.state_dict(), f"{config.CHECKPOINT_DIR}/trunk.pt")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def infer(question: str):
    logger.info("Building models...")
    _, policy_head, value_head, _, probability_model, generator = build_models()

    engine = InferenceEngine(
        policy=policy_head,
        value=value_head,
        probability=probability_model,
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

    args = parser.parse_args()

    if args.command == "train":
        train(args.questions, args.steps)
    elif args.command == "infer":
        infer(args.question)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()