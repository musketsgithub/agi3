"""
Tests for training/sft.py.
Focus: datasets, collate functions, Brier+sigma loss logic.
No real tokenizer or model — mock tokenizer used.
"""
import pytest
import json
import os
import torch
import torch.nn as nn
from training.sft import (
    SFTConfig, PolicySFTDataset, ProbabilitySFTDataset,
    policy_collate, prob_collate,
)


# ---------------------------------------------------------------------------
# Mock tokenizer
# ---------------------------------------------------------------------------

class MockTokenizer:
    """Minimal tokenizer for testing datasets and collate functions."""
    pad_token_id = 0
    sep_token = "[SEP]"

    def __call__(self, text, max_length=512, truncation=True, return_tensors="pt"):
        # Encode as character IDs, capped at max_length
        ids = [ord(c) % 100 + 1 for c in text[:max_length]]
        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def write_policy_jsonl(path, examples):
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")


def write_prob_jsonl(path, examples):
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")


# ---------------------------------------------------------------------------
# SFTConfig
# ---------------------------------------------------------------------------

class TestSFTConfig:
    def test_defaults(self):
        config = SFTConfig()
        assert config.policy_epochs == 3
        assert config.prob_epochs == 3
        assert config.max_grad_norm == 1.0

    def test_custom(self):
        config = SFTConfig(policy_lr=1e-4, policy_epochs=1)
        assert config.policy_lr == 1e-4
        assert config.policy_epochs == 1


# ---------------------------------------------------------------------------
# PolicySFTDataset
# ---------------------------------------------------------------------------

class TestPolicySFTDataset:
    def test_loads_examples(self, tmp_path):
        p = tmp_path / "data.jsonl"
        write_policy_jsonl(p, [
            {"input": "Question: test\nWM: empty\n", "output": "FACT(a, b, c)"},
            {"input": "Question: test2\nWM: empty\n", "output": "GOAL(v, is, c)"},
        ])
        dataset = PolicySFTDataset(str(p), MockTokenizer(), max_length=512)
        assert len(dataset) == 2

    def test_skips_blank_lines(self, tmp_path):
        p = tmp_path / "data.jsonl"
        with open(p, "w") as f:
            f.write(json.dumps({"input": "in", "output": "out"}) + "\n")
            f.write("\n")  # blank line
            f.write(json.dumps({"input": "in2", "output": "out2"}) + "\n")
        dataset = PolicySFTDataset(str(p), MockTokenizer(), max_length=512)
        assert len(dataset) == 2

    def test_input_masked_in_labels(self, tmp_path):
        p = tmp_path / "data.jsonl"
        write_policy_jsonl(p, [
            {"input": "ABC", "output": "XYZ"},
        ])
        dataset = PolicySFTDataset(str(p), MockTokenizer(), max_length=512)
        item = dataset[0]
        labels = item["labels"]
        # First len("ABC") tokens should be masked (-100)
        assert labels[0].item() == -100
        assert labels[1].item() == -100
        assert labels[2].item() == -100

    def test_output_not_masked(self, tmp_path):
        p = tmp_path / "data.jsonl"
        write_policy_jsonl(p, [
            {"input": "A", "output": "XYZ"},
        ])
        dataset = PolicySFTDataset(str(p), MockTokenizer(), max_length=512)
        item = dataset[0]
        labels = item["labels"]
        # At least some output tokens should NOT be -100
        assert (labels != -100).any()

    def test_returns_input_ids_and_labels(self, tmp_path):
        p = tmp_path / "data.jsonl"
        write_policy_jsonl(p, [{"input": "in", "output": "out"}])
        dataset = PolicySFTDataset(str(p), MockTokenizer(), max_length=512)
        item = dataset[0]
        assert "input_ids" in item
        assert "labels" in item
        assert item["input_ids"].shape == item["labels"].shape


# ---------------------------------------------------------------------------
# ProbabilitySFTDataset
# ---------------------------------------------------------------------------

class TestProbabilitySFTDataset:
    def test_loads_examples(self, tmp_path):
        p = tmp_path / "data.jsonl"
        write_prob_jsonl(p, [
            {"input": "claim text", "probability": 0.87},
            {"input": "another claim", "probability": 0.3},
        ])
        dataset = ProbabilitySFTDataset(str(p), MockTokenizer(), max_length=512)
        assert len(dataset) == 2

    def test_probability_clamped_above_one(self, tmp_path):
        p = tmp_path / "data.jsonl"
        write_prob_jsonl(p, [{"input": "text", "probability": 1.5}])
        dataset = ProbabilitySFTDataset(str(p), MockTokenizer(), max_length=512)
        item = dataset[0]
        assert item["probability"].item() <= 1.0

    def test_probability_clamped_below_zero(self, tmp_path):
        p = tmp_path / "data.jsonl"
        write_prob_jsonl(p, [{"input": "text", "probability": -0.5}])
        dataset = ProbabilitySFTDataset(str(p), MockTokenizer(), max_length=512)
        item = dataset[0]
        assert item["probability"].item() >= 0.0

    def test_skips_blank_lines(self, tmp_path):
        p = tmp_path / "data.jsonl"
        with open(p, "w") as f:
            f.write(json.dumps({"input": "a", "probability": 0.5}) + "\n")
            f.write("\n")
            f.write(json.dumps({"input": "b", "probability": 0.7}) + "\n")
        dataset = ProbabilitySFTDataset(str(p), MockTokenizer(), max_length=512)
        assert len(dataset) == 2

    def test_returns_correct_keys(self, tmp_path):
        p = tmp_path / "data.jsonl"
        write_prob_jsonl(p, [{"input": "text", "probability": 0.8}])
        dataset = ProbabilitySFTDataset(str(p), MockTokenizer(), max_length=512)
        item = dataset[0]
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "probability" in item


# ---------------------------------------------------------------------------
# policy_collate
# ---------------------------------------------------------------------------

class TestPolicyCollate:
    def test_pads_to_max_length(self):
        batch = [
            {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([1, 2, 3])},
            {"input_ids": torch.tensor([4, 5]), "labels": torch.tensor([4, 5])},
        ]
        result = policy_collate(batch, pad_token_id=0)
        assert result["input_ids"].shape == (2, 3)
        assert result["labels"].shape == (2, 3)

    def test_pads_input_with_pad_token(self):
        batch = [
            {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([1, 2, 3])},
            {"input_ids": torch.tensor([4, 5]), "labels": torch.tensor([4, 5])},
        ]
        result = policy_collate(batch, pad_token_id=0)
        assert result["input_ids"][1, 2].item() == 0  # padded with 0

    def test_pads_labels_with_minus100(self):
        batch = [
            {"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([1, 2, 3])},
            {"input_ids": torch.tensor([4, 5]), "labels": torch.tensor([4, 5])},
        ]
        result = policy_collate(batch, pad_token_id=0)
        assert result["labels"][1, 2].item() == -100  # padded with -100

    def test_single_example(self):
        batch = [{"input_ids": torch.tensor([1, 2, 3]), "labels": torch.tensor([1, 2, 3])}]
        result = policy_collate(batch, pad_token_id=0)
        assert result["input_ids"].shape == (1, 3)


# ---------------------------------------------------------------------------
# prob_collate
# ---------------------------------------------------------------------------

class TestProbCollate:
    def test_pads_to_max_length(self):
        batch = [
            {"input_ids": torch.tensor([1, 2, 3]),
             "attention_mask": torch.tensor([1, 1, 1]),
             "probability": torch.tensor(0.9)},
            {"input_ids": torch.tensor([4, 5]),
             "attention_mask": torch.tensor([1, 1]),
             "probability": torch.tensor(0.5)},
        ]
        result = prob_collate(batch, pad_token_id=0)
        assert result["input_ids"].shape == (2, 3)
        assert result["attention_mask"].shape == (2, 3)
        assert result["probability"].shape == (2,)

    def test_pads_attention_mask_with_zero(self):
        batch = [
            {"input_ids": torch.tensor([1, 2, 3]),
             "attention_mask": torch.tensor([1, 1, 1]),
             "probability": torch.tensor(0.9)},
            {"input_ids": torch.tensor([4, 5]),
             "attention_mask": torch.tensor([1, 1]),
             "probability": torch.tensor(0.5)},
        ]
        result = prob_collate(batch, pad_token_id=0)
        assert result["attention_mask"][1, 2].item() == 0


# ---------------------------------------------------------------------------
# Brier loss and sigma target logic (pure torch, no model)
# ---------------------------------------------------------------------------

class TestBrierAndSigmaLogic:
    def test_brier_loss_perfect_prediction(self):
        p_pred = torch.tensor([0.9, 0.1])
        true_p = torch.tensor([0.9, 0.1])
        loss = nn.functional.mse_loss(p_pred, true_p)
        assert abs(loss.item()) < 1e-9

    def test_brier_loss_worst_prediction(self):
        p_pred = torch.tensor([0.0, 1.0])
        true_p = torch.tensor([1.0, 0.0])
        loss = nn.functional.mse_loss(p_pred, true_p)
        assert loss.item() == 1.0

    def test_sigma_target_is_squared_error(self):
        p_pred = torch.tensor([0.8])
        true_p = torch.tensor([0.6])
        sigma_target = (p_pred.detach() - true_p) ** 2
        expected = (0.8 - 0.6) ** 2
        assert abs(sigma_target.item() - expected) < 1e-6

    def test_sigma_target_zero_when_perfect(self):
        p_pred = torch.tensor([0.7])
        true_p = torch.tensor([0.7])
        sigma_target = (p_pred.detach() - true_p) ** 2
        assert abs(sigma_target.item()) < 1e-9

    def test_sigma_target_in_range_zero_one(self):
        # p_pred and true_p both in [0,1] -> sigma_target in [0,1]
        p_pred = torch.tensor([0.0])
        true_p = torch.tensor([1.0])
        sigma_target = (p_pred.detach() - true_p) ** 2
        assert 0.0 <= sigma_target.item() <= 1.0

    def test_sigma_detached_from_p_grad(self):
        # Ensure detach prevents double backprop
        p_pred = torch.tensor([0.8], requires_grad=True)
        true_p = torch.tensor([0.6])
        sigma_target = (p_pred.detach() - true_p) ** 2
        assert not sigma_target.requires_grad


if __name__ == "__main__":
    pytest.main([__file__, "-v"])