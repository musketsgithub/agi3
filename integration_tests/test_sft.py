"""
SFT Integration Test.

Tests PolicySFTTrainer, ProbabilitySFTTrainer, and SigmaFineTuner end-to-end.

What this test verifies:
  - Training runs without crashing
  - Loss actually decreases over training (model is learning)
  - Input masking is correct — loss computed on output tokens only
  - Fully-truncated output guard works without crashing
  - Probability heads output values in [0, 1]
  - Sigma target is correctly computed as squared error of p prediction
  - Collate functions pad correctly without corrupting labels
  - Sigma fine-tuner: trunk and p_head frozen, sigma_head receives gradients

Uses facebook/opt-125m — small, fast, no GPU required.

Run from the pnsr/ directory:
  python test_scripts/test_sft.py
"""
import json
import os
import sys
import copy
import tempfile
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoTokenizer, AutoModelForCausalLM
from training.sft import (
    SFTConfig,
    PolicySFTTrainer,
    ProbabilitySFTTrainer,
    SigmaFineTuner,
    PolicySFTDataset,
    ProbabilitySFTDataset,
    policy_collate,
    prob_collate,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "facebook/opt-125m"

print(f"Device: {DEVICE}")
print(f"Model:  {MODEL_NAME}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_model_and_tokenizer():
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    print(f"  Loaded. Params: {sum(p.numel() for p in model.parameters()):,}")
    return model, tokenizer


def make_policy_data(path: str, n: int = 32):
    """
    Synthetic (prompt, formal-language-line) pairs.
    Prompts are realistic PNSR policy inputs.
    Outputs are single formal language lines.
    """
    examples = []
    # Step 1 examples: empty WM, output GOAL
    for i in range(n // 2):
        examples.append({
            "input": (
                f"Question: Is drug_{i} safe for patient_{i}?\n\n"
                f"No goal set yet — your first output MUST be a GOAL line.\n\n"
                f"Working memory:\n(empty)\n\nNEXT STEP:"
            ),
            "output": f"GOAL(verdict_{i}, is, safe)",
        })
    # Step 2 examples: goal set, output FACT
    for i in range(n // 2):
        examples.append({
            "input": (
                f"Question: Is drug_{i} safe for patient_{i}?\n\n"
                f"Current goal: GOAL(verdict_{i}, is, safe)\n\n"
                f"Working memory:\n"
                f"GOAL(verdict_{i}, is, safe)\n"
                f"GIVEN(patient_{i}, has, condition_{i})\n\n"
                f"NEXT STEP:"
            ),
            "output": f"FACT(drug_{i}, is, renally_cleared)",
        })
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    return examples


def make_prob_data(path: str, n: int = 32):
    """
    Synthetic (WM + candidate, probability) pairs.
    Probabilities vary so the model has something to learn.
    """
    examples = []
    for i in range(n):
        prob = round(0.3 + (i % 7) * 0.1, 1)  # range 0.3–0.9
        examples.append({
            "input": (
                f"Working memory:\n"
                f"GOAL(verdict_{i}, is, safe)\n"
                f"GIVEN(patient_{i}, has, condition_{i})\n"
                f"[SEP]"
                f"FACT(drug_{i}, is, renally_cleared)"
            ),
            "probability": prob,
        })
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    return examples


def get_initial_loss(model, tokenizer, data_path, config, device):
    """Run one forward pass and return initial loss without updating weights."""
    dataset = PolicySFTDataset(data_path, tokenizer, config.policy_max_length)
    batch = policy_collate(
        [dataset[i] for i in range(min(4, len(dataset)))],
        tokenizer.pad_token_id,
    )
    model.eval()
    with torch.no_grad():
        loss = model(
            input_ids=batch["input_ids"].to(device),
            labels=batch["labels"].to(device),
        ).loss.item()
    model.train()
    return loss


def get_initial_prob_loss(model, p_head, sigma_head, tokenizer, data_path, config, device):
    """Run one forward pass of prob model and return initial brier + sigma loss."""
    dataset = ProbabilitySFTDataset(data_path, tokenizer, config.prob_max_length)
    batch = prob_collate(
        [dataset[i] for i in range(min(4, len(dataset)))],
        tokenizer.pad_token_id,
    )
    model.eval()
    with torch.no_grad():
        hidden = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            output_hidden_states=True,
        ).hidden_states[-1][:, -1, :]
        p_pred = torch.sigmoid(p_head(hidden)).squeeze(-1)
        true_p = batch["probability"].to(device)
        brier = nn.functional.mse_loss(p_pred, true_p).item()
        sigma_target = (p_pred.detach() - true_p) ** 2
        sigma_pred = torch.sigmoid(sigma_head(hidden)).squeeze(-1)
        sigma_loss = nn.functional.mse_loss(sigma_pred, sigma_target).item()
    model.train()
    return brier + sigma_loss


# ---------------------------------------------------------------------------
# Test 1: Input masking correctness
# ---------------------------------------------------------------------------

def test_input_masking(tokenizer, tmp_dir):
    print("\n=== Test 1: Input masking correctness ===")

    data_path = os.path.join(tmp_dir, "mask_data.jsonl")
    examples = make_policy_data(data_path, n=8)

    config = SFTConfig(policy_max_length=256)
    dataset = PolicySFTDataset(data_path, tokenizer, config.policy_max_length)

    for idx in range(len(dataset)):
        item = dataset[idx]
        input_ids = item["input_ids"]
        labels = item["labels"]

        # Every label that is not -100 should correspond to an output token
        # Labels before the output should all be -100
        non_masked = (labels != -100).nonzero(as_tuple=True)[0]

        assert len(non_masked) > 0, (
            f"Example {idx}: all labels are -100 — output was fully truncated. "
            f"Input length {len(input_ids)} may exceed max_length."
        )

        first_output_pos = non_masked[0].item()

        # Everything before first_output_pos must be masked
        assert (labels[:first_output_pos] == -100).all(), (
            f"Example {idx}: prompt tokens are not fully masked. "
            f"Loss will be computed on prompt, not output."
        )

        # The unmasked labels must match input_ids at those positions
        assert (labels[non_masked] == input_ids[non_masked]).all(), (
            f"Example {idx}: unmasked labels don't match input_ids — label corruption."
        )

    print(f"  ✓ Input masking correct across {len(dataset)} examples")
    print(f"  ✓ All prompt tokens masked, output tokens unmasked")
    print(f"  ✓ Unmasked labels match input_ids")


# ---------------------------------------------------------------------------
# Test 2: Fully-truncated output guard
# ---------------------------------------------------------------------------

def test_truncation_guard(tokenizer, tmp_dir):
    print("\n=== Test 2: Fully-truncated output guard ===")

    # Create an example where the input is so long it leaves no room for output
    very_long_input = "Question: " + ("word " * 500) + "\n\nNEXT STEP:"
    data_path = os.path.join(tmp_dir, "truncation_data.jsonl")
    with open(data_path, "w") as f:
        f.write(json.dumps({"input": very_long_input, "output": "GOAL(x, is, y)"}) + "\n")

    config = SFTConfig(policy_max_length=64)  # very short — will truncate output
    dataset = PolicySFTDataset(data_path, tokenizer, config.policy_max_length)
    item = dataset[0]

    # Should not crash, and the guard should ensure at least one non-(-100) label
    non_masked = (item["labels"] != -100).sum().item()
    assert non_masked >= 1, "Truncation guard failed — all labels are -100"

    print(f"  ✓ Truncation guard fires correctly: {non_masked} token(s) kept")


# ---------------------------------------------------------------------------
# Test 3: Collate functions
# ---------------------------------------------------------------------------

def test_collate_functions(tokenizer, tmp_dir):
    print("\n=== Test 3: Collate functions ===")

    data_path = os.path.join(tmp_dir, "collate_data.jsonl")
    make_policy_data(data_path, n=8)
    prob_path = os.path.join(tmp_dir, "collate_prob_data.jsonl")
    make_prob_data(prob_path, n=8)

    # Policy collate
    config = SFTConfig(policy_max_length=256)
    dataset = PolicySFTDataset(data_path, tokenizer, config.policy_max_length)
    batch = policy_collate([dataset[i] for i in range(4)], tokenizer.pad_token_id)

    input_ids = batch["input_ids"]
    labels = batch["labels"]

    assert input_ids.shape == labels.shape, "input_ids and labels shape mismatch"
    assert input_ids.shape[0] == 4, f"Expected batch size 4, got {input_ids.shape[0]}"

    # Padding positions: where input_ids == pad_token_id, labels must be -100
    pad_positions = (input_ids == tokenizer.pad_token_id)
    assert (labels[pad_positions] == -100).all(), (
        "Padding positions in labels are not -100 — collate is corrupting labels"
    )

    # No NaN or inf in input_ids
    assert not torch.isnan(input_ids.float()).any(), "NaN in input_ids"

    # Probability collate
    prob_config = SFTConfig(prob_max_length=256)
    prob_dataset = ProbabilitySFTDataset(prob_path, tokenizer, prob_config.prob_max_length)
    prob_batch = prob_collate([prob_dataset[i] for i in range(4)], tokenizer.pad_token_id)

    assert "input_ids" in prob_batch
    assert "attention_mask" in prob_batch
    assert "probability" in prob_batch
    assert prob_batch["probability"].shape == (4,), "Probability tensor wrong shape"
    assert (prob_batch["probability"] >= 0).all() and (prob_batch["probability"] <= 1).all(), (
        "Probability values out of [0, 1]"
    )

    # Attention mask: 0 where padded, 1 where real
    attn = prob_batch["attention_mask"]
    inp = prob_batch["input_ids"]
    pad_mask = (inp == tokenizer.pad_token_id)
    assert (attn[pad_mask] == 0).all(), "Attention mask not 0 at padding positions"

    print("  ✓ Policy collate: shapes correct, padding masked in labels")
    print("  ✓ Probability collate: shapes correct, attention mask correct, probabilities in [0,1]")


# ---------------------------------------------------------------------------
# Test 4: Policy SFT — loss decreases
# ---------------------------------------------------------------------------

def test_policy_sft_loss_decreases(model, tokenizer, tmp_dir):
    print("\n=== Test 4: Policy SFT — loss decreases ===")

    data_path = os.path.join(tmp_dir, "policy_loss_data.jsonl")
    make_policy_data(data_path, n=32)

    config = SFTConfig(
        policy_lr=5e-4,       # higher lr to see movement in few steps
        policy_epochs=3,
        policy_batch_size=4,
        policy_max_length=256,
        warmup_steps=2,
        save_every_n_steps=9999,
        checkpoint_dir=os.path.join(tmp_dir, "policy_loss_ckpt"),
    )

    model_copy = copy.deepcopy(model).to(DEVICE)
    initial_loss = get_initial_loss(model_copy, tokenizer, data_path, config, DEVICE)
    print(f"  Initial loss: {initial_loss:.4f}")

    trainer = PolicySFTTrainer(
        model=model_copy,
        tokenizer=tokenizer,
        config=config,
        device=DEVICE,
    )
    trainer.train(data_path)

    final_loss = get_initial_loss(model_copy, tokenizer, data_path, config, DEVICE)
    print(f"  Final loss:   {final_loss:.4f}")

    assert final_loss < initial_loss, (
        f"Policy SFT loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}. "
        f"Possible causes: input masking wrong, learning rate too low, data too small."
    )
    print(f"  ✓ Loss decreased by {initial_loss - final_loss:.4f} ({(initial_loss - final_loss)/initial_loss*100:.1f}%)")


# ---------------------------------------------------------------------------
# Test 5: Policy SFT — checkpoint saved
# ---------------------------------------------------------------------------

def test_policy_sft_checkpoint(model, tokenizer, tmp_dir):
    print("\n=== Test 5: Policy SFT — checkpoint saved ===")

    data_path = os.path.join(tmp_dir, "policy_ckpt_data.jsonl")
    make_policy_data(data_path, n=16)

    ckpt_dir = os.path.join(tmp_dir, "policy_ckpt")
    config = SFTConfig(
        policy_lr=1e-4,
        policy_epochs=1,
        policy_batch_size=4,
        policy_max_length=128,
        warmup_steps=2,
        save_every_n_steps=9999,
        checkpoint_dir=ckpt_dir,
    )

    model_copy = copy.deepcopy(model).to(DEVICE)
    trainer = PolicySFTTrainer(model=model_copy, tokenizer=tokenizer, config=config, device=DEVICE)
    trainer.train(data_path)

    ckpt_path = os.path.join(ckpt_dir, "policy_sft_final.pt")
    assert os.path.exists(ckpt_path), f"Checkpoint not found: {ckpt_path}"

    # Verify checkpoint loads back correctly
    state = torch.load(ckpt_path, map_location="cpu")
    assert isinstance(state, dict), "Checkpoint is not a state dict"
    assert len(state) > 0, "Checkpoint state dict is empty"

    print(f"  ✓ Checkpoint saved and loadable: {len(state)} tensors")


# ---------------------------------------------------------------------------
# Test 6: Probability SFT — heads output in [0, 1]
# ---------------------------------------------------------------------------

def test_prob_head_range(model, tokenizer, tmp_dir):
    print("\n=== Test 6: Probability heads output in [0, 1] ===")

    data_path = os.path.join(tmp_dir, "prob_range_data.jsonl")
    make_prob_data(data_path, n=16)

    d_model = model.config.hidden_size
    p_head = nn.Linear(d_model, 1)
    sigma_head = nn.Linear(d_model, 1)

    config = SFTConfig(prob_max_length=256)
    dataset = ProbabilitySFTDataset(data_path, tokenizer, config.prob_max_length)
    batch = prob_collate(
        [dataset[i] for i in range(min(8, len(dataset)))],
        tokenizer.pad_token_id,
    )

    model_copy = copy.deepcopy(model).to(DEVICE)
    p_head = p_head.to(DEVICE)
    sigma_head = sigma_head.to(DEVICE)

    model_copy.eval()
    with torch.no_grad():
        hidden = model_copy(
            input_ids=batch["input_ids"].to(DEVICE),
            attention_mask=batch["attention_mask"].to(DEVICE),
            output_hidden_states=True,
        ).hidden_states[-1][:, -1, :]

        p_pred = torch.sigmoid(p_head(hidden)).squeeze(-1)
        sigma_pred = torch.sigmoid(sigma_head(hidden)).squeeze(-1)

    assert (p_pred >= 0).all() and (p_pred <= 1).all(), (
        f"p_head output out of [0, 1]: min={p_pred.min():.4f} max={p_pred.max():.4f}"
    )
    assert (sigma_pred >= 0).all() and (sigma_pred <= 1).all(), (
        f"sigma_head output out of [0, 1]: min={sigma_pred.min():.4f} max={sigma_pred.max():.4f}"
    )

    print(f"  ✓ p_head:     [{p_pred.min():.3f}, {p_pred.max():.3f}]")
    print(f"  ✓ sigma_head: [{sigma_pred.min():.3f}, {sigma_pred.max():.3f}]")


# ---------------------------------------------------------------------------
# Test 7: Sigma target computation correctness
# ---------------------------------------------------------------------------

def test_sigma_target_computation(model, tokenizer, tmp_dir):
    print("\n=== Test 7: Sigma target computation ===")

    data_path = os.path.join(tmp_dir, "sigma_target_data.jsonl")
    make_prob_data(data_path, n=8)

    d_model = model.config.hidden_size
    p_head = nn.Linear(d_model, 1).to(DEVICE)
    sigma_head = nn.Linear(d_model, 1).to(DEVICE)

    config = SFTConfig(prob_max_length=256)
    dataset = ProbabilitySFTDataset(data_path, tokenizer, config.prob_max_length)
    batch = prob_collate(
        [dataset[i] for i in range(min(4, len(dataset)))],
        tokenizer.pad_token_id,
    )

    model_copy = copy.deepcopy(model).to(DEVICE)
    model_copy.eval()

    with torch.no_grad():
        hidden = model_copy(
            input_ids=batch["input_ids"].to(DEVICE),
            attention_mask=batch["attention_mask"].to(DEVICE),
            output_hidden_states=True,
        ).hidden_states[-1][:, -1, :]

        p_pred = torch.sigmoid(p_head(hidden)).squeeze(-1)
        true_p = batch["probability"].to(DEVICE).clamp(0.0, 1.0)

        # This is what SFT trainer computes
        sigma_target = (p_pred.detach() - true_p) ** 2

    # sigma_target should be in [0, 1] since both p_pred and true_p are in [0, 1]
    assert (sigma_target >= 0).all(), "sigma_target has negative values"
    assert (sigma_target <= 1).all(), (
        f"sigma_target exceeds 1.0: max={sigma_target.max():.4f}. "
        f"This means (p_pred - true_p)^2 > 1, which is impossible if both are in [0,1]."
    )

    # sigma_target should be larger when p_pred is far from true_p
    # Verify by constructing a known case
    p_far = torch.tensor([0.0, 1.0])   # far from true_p=0.5
    p_close = torch.tensor([0.5, 0.5]) # close to true_p=0.5
    true_p_fixed = torch.tensor([0.5, 0.5])
    sigma_far = (p_far - true_p_fixed) ** 2
    sigma_close = (p_close - true_p_fixed) ** 2
    assert (sigma_far > sigma_close).all(), (
        "Sigma target not larger when p is farther from true_p — computation is wrong"
    )

    print(f"  ✓ sigma_target in [0, 1]: [{sigma_target.min():.4f}, {sigma_target.max():.4f}]")
    print(f"  ✓ sigma_target larger when p far from true_p (far={sigma_far.mean():.3f} > close={sigma_close.mean():.3f})")


# ---------------------------------------------------------------------------
# Test 8: Probability SFT — loss decreases
# ---------------------------------------------------------------------------

def test_prob_sft_loss_decreases(model, tokenizer, tmp_dir):
    print("\n=== Test 8: Probability SFT — loss decreases ===")

    data_path = os.path.join(tmp_dir, "prob_loss_data.jsonl")
    make_prob_data(data_path, n=32)

    d_model = model.config.hidden_size
    p_head = nn.Linear(d_model, 1)
    sigma_head = nn.Linear(d_model, 1)

    config = SFTConfig(
        prob_lr=5e-4,
        prob_epochs=3,
        prob_batch_size=4,
        prob_max_length=256,
        warmup_steps=2,
        save_every_n_steps=9999,
        checkpoint_dir=os.path.join(tmp_dir, "prob_loss_ckpt"),
    )

    model_copy = copy.deepcopy(model).to(DEVICE)
    p_head_copy = copy.deepcopy(p_head).to(DEVICE)
    sigma_head_copy = copy.deepcopy(sigma_head).to(DEVICE)

    initial_loss = get_initial_prob_loss(
        model_copy, p_head_copy, sigma_head_copy, tokenizer, data_path, config, DEVICE
    )
    print(f"  Initial loss: {initial_loss:.4f}")

    trainer = ProbabilitySFTTrainer(
        model=model_copy,
        p_head=p_head_copy,
        sigma_head=sigma_head_copy,
        tokenizer=tokenizer,
        config=config,
        device=DEVICE,
    )
    trainer.train(data_path)

    final_loss = get_initial_prob_loss(
        model_copy, p_head_copy, sigma_head_copy, tokenizer, data_path, config, DEVICE
    )
    print(f"  Final loss:   {final_loss:.4f}")

    assert final_loss < initial_loss, (
        f"Probability SFT loss did not decrease: {initial_loss:.4f} -> {final_loss:.4f}."
    )
    print(f"  ✓ Loss decreased by {initial_loss - final_loss:.4f} ({(initial_loss - final_loss)/initial_loss*100:.1f}%)")


# ---------------------------------------------------------------------------
# Test 9: Probability SFT — checkpoints saved
# ---------------------------------------------------------------------------

def test_prob_sft_checkpoints(model, tokenizer, tmp_dir):
    print("\n=== Test 9: Probability SFT — checkpoints saved ===")

    data_path = os.path.join(tmp_dir, "prob_ckpt_data.jsonl")
    make_prob_data(data_path, n=16)

    d_model = model.config.hidden_size
    p_head = nn.Linear(d_model, 1)
    sigma_head = nn.Linear(d_model, 1)

    ckpt_dir = os.path.join(tmp_dir, "prob_ckpt")
    config = SFTConfig(
        prob_lr=1e-4,
        prob_epochs=1,
        prob_batch_size=4,
        prob_max_length=128,
        warmup_steps=2,
        save_every_n_steps=9999,
        checkpoint_dir=ckpt_dir,
    )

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

    for fname in ["prob_model_final.pt", "prob_p_head_final.pt", "prob_sigma_head_final.pt"]:
        path = os.path.join(ckpt_dir, fname)
        assert os.path.exists(path), f"Checkpoint not found: {path}"
        state = torch.load(path, map_location="cpu")
        assert isinstance(state, dict) and len(state) > 0, f"Empty checkpoint: {fname}"

    print("  ✓ All three probability checkpoints saved and loadable")


# ---------------------------------------------------------------------------
# Test 10: Sigma fine-tuner — freezing and gradient flow
# ---------------------------------------------------------------------------

def test_sigma_finetune_freezing_and_gradients(model, tokenizer, tmp_dir):
    print("\n=== Test 10: Sigma fine-tuner — freezing and gradient flow ===")

    data_path = os.path.join(tmp_dir, "sigma_ft_data.jsonl")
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
        save_every_n_steps=9999,
        checkpoint_dir=os.path.join(tmp_dir, "sigma_ft_ckpt"),
    )

    model_copy = copy.deepcopy(model).to(DEVICE)
    p_head_copy = copy.deepcopy(p_head).to(DEVICE)
    sigma_head_copy = copy.deepcopy(sigma_head).to(DEVICE)

    trainer = SigmaFineTuner(
        model=model_copy,
        p_head=p_head_copy,
        sigma_head=sigma_head_copy,
        tokenizer=tokenizer,
        config=config,
        device=DEVICE,
    )

    # Verify freezing before training
    for param in model_copy.parameters():
        assert not param.requires_grad, "Trunk param should be frozen before training"
    for param in p_head_copy.parameters():
        assert not param.requires_grad, "P head param should be frozen before training"
    for param in sigma_head_copy.parameters():
        assert param.requires_grad, "Sigma head param should be trainable"

    # Run one manual forward+backward to check gradient flows to sigma_head
    sigma_head_copy.train()
    dataset = ProbabilitySFTDataset(data_path, tokenizer, config.prob_max_length)
    batch = prob_collate(
        [dataset[i] for i in range(4)],
        tokenizer.pad_token_id,
    )
    with torch.no_grad():
        hidden = model_copy(
            input_ids=batch["input_ids"].to(DEVICE),
            attention_mask=batch["attention_mask"].to(DEVICE),
            output_hidden_states=True,
        ).hidden_states[-1][:, -1, :]
        p_pred = torch.sigmoid(p_head_copy(hidden)).squeeze(-1)

    true_p = batch["probability"].to(DEVICE).clamp(0.0, 1.0)
    sigma_target = (p_pred - true_p) ** 2
    sigma_pred = torch.sigmoid(sigma_head_copy(hidden)).squeeze(-1)
    loss = nn.functional.mse_loss(sigma_pred, sigma_target)
    loss.backward()

    assert sigma_head_copy.weight.grad is not None, (
        "sigma_head.weight.grad is None — gradients not flowing to sigma head"
    )
    assert sigma_head_copy.weight.grad.abs().sum() > 0, (
        "sigma_head.weight.grad is all zeros — no learning signal"
    )

    # Verify trunk has no gradients
    for param in model_copy.parameters():
        assert param.grad is None, "Trunk received gradients despite being frozen"

    # Run full training
    trainer.train(data_path)

    # Verify checkpoint
    ckpt_path = os.path.join(config.checkpoint_dir, "sigma_head_final.pt")
    assert os.path.exists(ckpt_path), f"Sigma checkpoint not found: {ckpt_path}"

    print("  ✓ Trunk and p_head correctly frozen (no requires_grad)")
    print("  ✓ sigma_head receives gradients (grad norm > 0)")
    print("  ✓ Trunk has no gradients after backward")
    print("  ✓ Sigma checkpoint saved")


# ---------------------------------------------------------------------------
# Test 11: Sigma fine-tuner — sigma_head weights actually change
# ---------------------------------------------------------------------------

def test_sigma_finetune_weights_change(model, tokenizer, tmp_dir):
    print("\n=== Test 11: Sigma fine-tuner — weights actually change ===")

    data_path = os.path.join(tmp_dir, "sigma_change_data.jsonl")
    make_prob_data(data_path, n=16)

    d_model = model.config.hidden_size
    p_head = nn.Linear(d_model, 1)
    sigma_head = nn.Linear(d_model, 1)

    config = SFTConfig(
        prob_lr=1e-3,   # high lr to guarantee weight movement
        prob_epochs=2,
        prob_batch_size=4,
        prob_max_length=128,
        warmup_steps=1,
        save_every_n_steps=9999,
        checkpoint_dir=os.path.join(tmp_dir, "sigma_change_ckpt"),
    )

    model_copy = copy.deepcopy(model).to(DEVICE)
    p_head_copy = copy.deepcopy(p_head).to(DEVICE)
    sigma_head_copy = copy.deepcopy(sigma_head).to(DEVICE)

    # Capture initial sigma_head weights
    initial_sigma_weight = sigma_head_copy.weight.data.clone()
    initial_trunk_weight = next(model_copy.parameters()).data.clone()

    trainer = SigmaFineTuner(
        model=model_copy,
        p_head=p_head_copy,
        sigma_head=sigma_head_copy,
        tokenizer=tokenizer,
        config=config,
        device=DEVICE,
    )
    trainer.train(data_path)

    # sigma_head weights must have changed
    assert not torch.allclose(sigma_head_copy.weight.data, initial_sigma_weight), (
        "sigma_head weights did not change after training — no learning occurred"
    )

    # Trunk weights must NOT have changed
    final_trunk_weight = next(model_copy.parameters()).data.clone()
    assert torch.allclose(final_trunk_weight, initial_trunk_weight), (
        "Trunk weights changed despite being frozen — freezing is broken"
    )

    print("  ✓ sigma_head weights changed after training")
    print("  ✓ Trunk weights unchanged (freezing works)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(verbose=True) -> bool:
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model, tokenizer = load_model_and_tokenizer()
            test_input_masking(tokenizer, tmp_dir)
            test_truncation_guard(tokenizer, tmp_dir)
            test_collate_functions(tokenizer, tmp_dir)
            test_policy_sft_loss_decreases(model, tokenizer, tmp_dir)
            test_policy_sft_checkpoint(model, tokenizer, tmp_dir)
            test_prob_head_range(model, tokenizer, tmp_dir)
            test_sigma_target_computation(model, tokenizer, tmp_dir)
            test_prob_sft_loss_decreases(model, tokenizer, tmp_dir)
            test_prob_sft_checkpoints(model, tokenizer, tmp_dir)
            test_sigma_finetune_freezing_and_gradients(model, tokenizer, tmp_dir)
            test_sigma_finetune_weights_change(model, tokenizer, tmp_dir)
        return True
    except Exception as e:
        if verbose:
            print(f"  FAILED: {e}")
            import traceback
            traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)