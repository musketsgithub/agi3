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

import torch
import config
from models import PNSRTrunk, PolicyHead, ValueHead, CostHead, ProbabilityModel, GeneratorModel
from training.rl import RLTrainer, PPOTrainer, RolloutCollector
from training.sft import SFTConfig, PolicySFTTrainer, ProbabilitySFTTrainer, SigmaFineTuner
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
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_checkpoint(trunk, value_head, cost_head, probability_model, generator, checkpoint_dir: str):
    """Load all model components from checkpoint directory."""
    logger.info(f"Loading checkpoint from {checkpoint_dir}")
    trunk.model.load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "trunk.pt"), map_location="cpu"))
    value_head.mlp.load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "value_head.pt"), map_location="cpu"))
    cost_head.head.load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "cost_head.pt"), map_location="cpu"))
    probability_model.p_head.load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "prob_p_head.pt"), map_location="cpu"))
    probability_model.sigma_head.load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "prob_sigma_head.pt"), map_location="cpu"))
    generator.model.load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "generator.pt"), map_location="cpu"))
    logger.info("Checkpoint loaded.")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(questions_file: str, n_steps: int, checkpoint_dir: str = None):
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
    if checkpoint_dir:
        load_checkpoint(trunk, value_head, cost_head, probability_model, generator, checkpoint_dir)
    trainer.train(questions, n_steps)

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
# SFT training
# ---------------------------------------------------------------------------

def sft_policy(data_path: str, checkpoint_dir: str = None):
    logger.info("Building models for policy SFT...")
    trunk, _, _, _, _, _ = build_models()
    if checkpoint_dir:
        trunk.model.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "trunk.pt"), map_location="cpu"))
    trainer = PolicySFTTrainer(
        model=trunk.model,
        tokenizer=trunk.tokenizer,
        config=SFTConfig(checkpoint_dir=config.CHECKPOINT_DIR),
        device=config.DEVICE,
    )
    trainer.train(data_path)


def sft_prob(data_path: str, checkpoint_dir: str = None):
    logger.info("Building models for probability SFT...")
    prob_model = ProbabilityModel(config.MODEL)
    if checkpoint_dir:
        prob_model.model.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "prob_model_final.pt"), map_location="cpu"))
    trainer = ProbabilitySFTTrainer(
        model=prob_model.model,
        p_head=prob_model.p_head,
        sigma_head=prob_model.sigma_head,
        tokenizer=prob_model.tokenizer,
        config=SFTConfig(checkpoint_dir=config.CHECKPOINT_DIR),
        device=config.DEVICE,
    )
    trainer.train(data_path)


def sft_sigma(data_path: str, checkpoint_dir: str = None):
    logger.info("Building probability model for sigma fine-tuning...")
    prob_model = ProbabilityModel(config.MODEL)
    if checkpoint_dir:
        prob_model.model.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "prob_model_final.pt"), map_location="cpu"))
        prob_model.p_head.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "prob_p_head_final.pt"), map_location="cpu"))
        prob_model.sigma_head.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "prob_sigma_head_final.pt"), map_location="cpu"))
    trainer = SigmaFineTuner(
        model=prob_model.model,
        p_head=prob_model.p_head,
        sigma_head=prob_model.sigma_head,
        tokenizer=prob_model.tokenizer,
        config=SFTConfig(checkpoint_dir=config.CHECKPOINT_DIR),
        device=config.DEVICE,
    )
    trainer.train(data_path)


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
    train_parser.add_argument("--checkpoint", default=None, help="Load checkpoint before training")

    sft_policy_parser = subparsers.add_parser("sft-policy")
    sft_policy_parser.add_argument("--data", required=True)
    sft_policy_parser.add_argument("--checkpoint", default=None)

    sft_prob_parser = subparsers.add_parser("sft-prob")
    sft_prob_parser.add_argument("--data", required=True)
    sft_prob_parser.add_argument("--checkpoint", default=None)

    sft_sigma_parser = subparsers.add_parser("sft-sigma")
    sft_sigma_parser.add_argument("--data", required=True)
    sft_sigma_parser.add_argument("--checkpoint", default=None)

    infer_parser = subparsers.add_parser("infer")
    infer_parser.add_argument("--question", required=True)
    infer_parser.add_argument("--api", action="store_true", help="Use API models instead of local")
    infer_parser.add_argument("--api-model", default="o4-mini", help="API model name")

    args = parser.parse_args()

    if args.command == "train":
        train(args.questions, args.steps, args.checkpoint)
    elif args.command == "infer":
        infer(args.question, use_api=args.api, api_model=args.api_model)
    elif args.command == "sft-policy":
        sft_policy(args.data, args.checkpoint)
    elif args.command == "sft-prob":
        sft_prob(args.data, args.checkpoint)
    elif args.command == "sft-sigma":
        sft_sigma(args.data, args.checkpoint)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()