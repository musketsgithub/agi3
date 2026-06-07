"""
SFT Integration Test.

Tests PolicySFTTrainer and ProbabilitySFTTrainer end-to-end with:
- facebook/opt-125m as base model (small, fast)
- Synthetic jsonl data generated inline
- CPU or GPU depending on availability

Run from the pnsr/ directory:
  python test_scripts/test_sft.py
"""
import json
import os
import sys
import tempfile
import torch

# Add pnsr root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn as nn
from training.sft import SFTConfig, PolicySFTTrainer, ProbabilitySFTTrainer, SigmaFineTuner

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "facebook/opt-125m"

print(f"Device: {DEVICE}")
print(f"Model: {MODEL_NAME}")


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def make_policy_data(path: str, n: int = 20):
    examples = [
        {"input": f"Question: Is drug_{i} safe?\n\nWorking memory:\n(empty)\n\nNEXT STEP:",
         "output": f"GOAL(drug_{i}, is, safe)"}
        for i in range(n)
    ] + [
        {"input": f"Question: Is drug_{i} safe?\n\nCurrent goal: GOAL(drug_{i}, is, safe)\n\nWorking memory:\nGOAL(drug_{i}, is, safe)\n\nNEXT STEP:",
         "output": f"FACT(drug_{i}, is, safe)"}
        for i in range(n)
    ]
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"  Created {len(examples)} policy examples")


def make_prob_data(path: str, n: int = 20):
    examples = [
        {"input": f"Working memory:\nGOAL(drug_{i}, is, safe)\n[SEP]FACT(drug_{i}, is, safe)",
         "probability": round(0.5 + (i % 5) * 0.1, 1)}
        for i in range(n)
    ]
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    print(f"  Created {len(examples)} probability examples")


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------

def load_model_and_tokenizer():
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    print(f"  Loaded. Params: {sum(p.numel() for p in model.parameters()):,}")
    return model, tokenizer


# ---------------------------------------------------------------------------
# Test 1: Policy SFT
# ---------------------------------------------------------------------------

def test_policy_sft(model, tokenizer, tmp_dir):
    print("\n=== Test 1: Policy SFT ===")

    data_path = os.path.join(tmp_dir, "policy_data.jsonl")
    make_policy_data(data_path, n=16)

    config = SFTConfig(
        policy_lr=1e-4,
        policy_epochs=1,
        policy_batch_size=4,
        policy_max_length=128,
        warmup_steps=2,
        save_every_n_steps=999,
        checkpoint_dir=os.path.join(tmp_dir, "policy_ckpt"),
    )

    import copy
    model_copy = copy.deepcopy(model).to(DEVICE)
    trainer = PolicySFTTrainer(model=model_copy, tokenizer=tokenizer, config=config, device=DEVICE)
    trainer.train(data_path)

    # Verify checkpoint saved
    ckpt_path = os.path.join(config.checkpoint_dir, "policy_sft_final.pt")
    assert os.path.exists(ckpt_path), f"Checkpoint not found: {ckpt_path}"
    print("  ✓ Policy SFT completed and checkpoint saved")


# ---------------------------------------------------------------------------
# Test 2: Probability SFT
# ---------------------------------------------------------------------------

def test_prob_sft(model, tokenizer, tmp_dir):
    print("\n=== Test 2: Probability SFT ===")

    data_path = os.path.join(tmp_dir, "prob_data.jsonl")
    make_prob_data(data_path, n=16)

    d_model = model.config.hidden_size
    p_head = nn.Linear(d_model, 1)
    sigma_head = nn.Linear(d_model, 1)

    config = SFTConfig(
        prob_lr=1e-4,
        prob_epochs=1,
        prob_batch_size=4,
        prob_max_length=128,
        warmup_steps=2,
        save_every_n_steps=999,
        checkpoint_dir=os.path.join(tmp_dir, "prob_ckpt"),
    )

    import copy
    model_copy = copy.deepcopy(model).to(DEVICE)
    trainer = ProbabilitySFTTrainer(
        model=model_copy,
        p_head=p_head.to(DEVICE),
        sigma_head=sigma_head.to(DEVICE),
        tokenizer=tokenizer,
        config=config,
        device=DEVICE,
    )
    trainer.train(data_path)

    ckpt_dir = config.checkpoint_dir
    assert os.path.exists(os.path.join(ckpt_dir, "prob_model_final.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "prob_p_head_final.pt"))
    assert os.path.exists(os.path.join(ckpt_dir, "prob_sigma_head_final.pt"))
    print("  ✓ Probability SFT completed and checkpoints saved")


# ---------------------------------------------------------------------------
# Test 3: Sigma fine-tuning
# ---------------------------------------------------------------------------

def test_sigma_finetune(model, tokenizer, tmp_dir):
    print("\n=== Test 3: Sigma Fine-tuning ===")

    data_path = os.path.join(tmp_dir, "sigma_data.jsonl")
    make_prob_data(data_path, n=16)

    d_model = model.config.hidden_size
    p_head = nn.Linear(d_model, 1)
    sigma_head = nn.Linear(d_model, 1)

    config = SFTConfig(
        prob_lr=1e-4,
        prob_epochs=1,
        prob_batch_size=4,
        prob_max_length=128,
        warmup_steps=2,
        save_every_n_steps=999,
        checkpoint_dir=os.path.join(tmp_dir, "sigma_ckpt"),
    )

    import copy
    model_copy = copy.deepcopy(model).to(DEVICE)
    trainer = SigmaFineTuner(
        model=model_copy,
        p_head=p_head.to(DEVICE),
        sigma_head=sigma_head.to(DEVICE),
        tokenizer=tokenizer,
        config=config,
        device=DEVICE,
    )
    trainer.train(data_path)

    ckpt_path = os.path.join(config.checkpoint_dir, "sigma_head_final.pt")
    assert os.path.exists(ckpt_path)

    # Verify trunk and p_head are frozen (no grad)
    for param in model_copy.parameters():
        assert not param.requires_grad, "Trunk should be frozen"
    for param in p_head.parameters():
        assert not param.requires_grad, "P head should be frozen"

    print("  ✓ Sigma fine-tuning completed, trunk and P head correctly frozen")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        model, tokenizer = load_model_and_tokenizer()

        test_policy_sft(model, tokenizer, tmp_dir)
        test_prob_sft(model, tokenizer, tmp_dir)
        test_sigma_finetune(model, tokenizer, tmp_dir)

    print("\n✓ All SFT tests passed.")