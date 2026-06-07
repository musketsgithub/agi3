"""
SFT Training Pipeline for PNSR.

Two training jobs:
  1. Policy SFT — train on (formatted_input, output_line) pairs
  2. Probability SFT — train on (formatted_input, probability) pairs
                       with Brier loss for P head and variance head

Data format (jsonl):
  Policy:      {"input": "<formatted prompt>", "output": "<one line of formal language>"}
  Probability: {"input": "<formatted prompt>", "probability": 0.87}

Assumes base model already fine-tuned to understand PNSR formal language.
Probability model trained with crowdsourced binary judgment data.
"""
from __future__ import annotations
import json
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from typing import Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class SFTConfig:
    # Policy SFT
    policy_lr: float = 2e-5
    policy_epochs: int = 3
    policy_batch_size: int = 8
    policy_max_length: int = 2048

    # Probability SFT
    prob_lr: float = 2e-5
    prob_epochs: int = 3
    prob_batch_size: int = 16
    prob_max_length: int = 2048

    # Shared
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    save_every_n_steps: int = 500
    checkpoint_dir: str = "checkpoints/"


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class PolicySFTDataset(Dataset):
    """
    Each example: {"input": "<formatted prompt>", "output": "<formal language line>"}
    Formatted input already includes system prompt + WM + goal.
    """

    def __init__(self, path: str, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        # Concatenate input and output — train on output tokens only (input is masked)
        full_text = ex["input"] + ex["output"]
        input_text = ex["input"]

        full_enc = self.tokenizer(
            full_text, max_length=self.max_length,
            truncation=True, return_tensors="pt"
        )
        input_enc = self.tokenizer(
            input_text, max_length=self.max_length,
            truncation=True, return_tensors="pt"
        )

        input_ids = full_enc["input_ids"].squeeze()
        labels = input_ids.clone()

        # Mask input tokens — only compute loss on output tokens
        input_len = input_enc["input_ids"].shape[1]
        labels[:input_len] = -100

        # Guard: if output was fully truncated, all labels are -100
        # Return None to signal collate to skip (handled by filtering in DataLoader)
        if (labels != -100).sum() == 0:
            labels[input_len-1] = input_ids[input_len-1]  # keep at least last token

        return {"input_ids": input_ids, "labels": labels}


class ProbabilitySFTDataset(Dataset):
    """
    Each example: {"input": "<formatted prompt>", "probability": 0.87}
    Input is WM + candidate, already formatted.
    Probability is the target P (aggregate of binary human judgments).
    """

    def __init__(self, path: str, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        enc = self.tokenizer(
            ex["input"], max_length=self.max_length,
            truncation=True, return_tensors="pt"
        )
        # Clamp probability to [0, 1] to guard against malformed data
        prob = max(0.0, min(1.0, float(ex["probability"])))
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "probability": torch.tensor(prob, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Collate functions
# ---------------------------------------------------------------------------

def policy_collate(batch, pad_token_id):
    max_len = max(b["input_ids"].shape[0] for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, b in enumerate(batch):
        l = b["input_ids"].shape[0]
        input_ids[i, :l] = b["input_ids"]
        labels[i, :l] = b["labels"]
    return {"input_ids": input_ids, "labels": labels}


def prob_collate(batch, pad_token_id):
    max_len = max(b["input_ids"].shape[0] for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)
    probs = torch.stack([b["probability"] for b in batch])
    for i, b in enumerate(batch):
        l = b["input_ids"].shape[0]
        input_ids[i, :l] = b["input_ids"]
        attention_mask[i, :l] = b["attention_mask"]
    return {"input_ids": input_ids, "attention_mask": attention_mask, "probability": probs}


# ---------------------------------------------------------------------------
# Policy SFT trainer
# ---------------------------------------------------------------------------

class PolicySFTTrainer:
    """
    Standard causal LM fine-tuning on (input, output) pairs.
    Loss computed only on output tokens.
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        config: SFTConfig,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

    def train(self, data_path: str):
        dataset = PolicySFTDataset(data_path, self.tokenizer, self.config.policy_max_length)
        loader = DataLoader(
            dataset,
            batch_size=self.config.policy_batch_size,
            shuffle=True,
            collate_fn=lambda b: policy_collate(b, self.tokenizer.pad_token_id),
        )

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.policy_lr)
        total_steps = len(loader) * self.config.policy_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, self.config.warmup_steps, total_steps
        )

        self.model.train()
        global_step = 0

        for epoch in range(self.config.policy_epochs):
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(input_ids=input_ids, labels=labels)
                loss = outputs.loss

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 100 == 0:
                    print(f"Policy SFT | epoch={epoch+1} step={global_step} loss={loss.item():.4f}")

                if global_step % self.config.save_every_n_steps == 0:
                    self._save(global_step)

        self._save("final")

    def _save(self, tag):
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.config.checkpoint_dir, f"policy_sft_{tag}.pt")
        torch.save(self.model.state_dict(), path)
        print(f"Saved policy SFT checkpoint: {path}")


# ---------------------------------------------------------------------------
# Probability SFT trainer
# ---------------------------------------------------------------------------

# INSIGHT: After pretraining probability model on unbiased human judgments,
# fine-tune ONLY the sigma head on domain-specific or biased data.
# Zero out Brier loss, train only sigma MSE loss.
# This teaches the model better second-order uncertainty in specialized domains
# without the P head absorbing biased signals.
# The sigma head can be updated periodically as the world changes without
# retraining the full P head. Infrastructure already supports this —
# just set brier_loss = 0 in the training loop.
class ProbabilitySFTTrainer:
    """
    Trains the probability model's P head and variance (sigma) head.

    P head: Brier loss against aggregate human probability labels.
    Sigma head: trained to predict squared error of P against true label.
      sigma_target = (p_predicted - true_label)^2
      This makes sigma reflect actual calibration error — high sigma when
      the model's P estimate is far from the true probability.
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        p_head: nn.Linear,
        sigma_head: nn.Linear,
        tokenizer: AutoTokenizer,
        config: SFTConfig,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.p_head = p_head.to(device)
        self.sigma_head = sigma_head.to(device)
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

    def train(self, data_path: str):
        dataset = ProbabilitySFTDataset(data_path, self.tokenizer, self.config.prob_max_length)
        loader = DataLoader(
            dataset,
            batch_size=self.config.prob_batch_size,
            shuffle=True,
            collate_fn=lambda b: prob_collate(b, self.tokenizer.pad_token_id),
        )

        params = (
            list(self.model.parameters()) +
            list(self.p_head.parameters()) +
            list(self.sigma_head.parameters())
        )
        optimizer = torch.optim.AdamW(params, lr=self.config.prob_lr)
        total_steps = len(loader) * self.config.prob_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, self.config.warmup_steps, total_steps
        )

        self.model.train()
        global_step = 0

        for epoch in range(self.config.prob_epochs):
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                true_p = batch["probability"].to(self.device).clamp(0.0, 1.0)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
                last_hidden = outputs.hidden_states[-1][:, -1, :]

                # P head — Brier loss
                p_pred = torch.sigmoid(self.p_head(last_hidden)).squeeze(-1)
                brier_loss = nn.functional.mse_loss(p_pred, true_p)

                # Sigma head — predict squared error of P
                # sigma_target = (p_pred - true_label)^2, detached so we don't
                # backprop through p_pred twice
                sigma_target = (p_pred.detach() - true_p) ** 2
                sigma_pred = torch.sigmoid(self.sigma_head(last_hidden)).squeeze(-1)
                sigma_loss = nn.functional.mse_loss(sigma_pred, sigma_target)

                loss = brier_loss + sigma_loss

                loss.backward()
                nn.utils.clip_grad_norm_(params, self.config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 100 == 0:
                    print(f"Prob SFT | epoch={epoch+1} step={global_step} "
                          f"brier={brier_loss.item():.4f} sigma={sigma_loss.item():.4f}")

                if global_step % self.config.save_every_n_steps == 0:
                    self._save(global_step)

        self._save("final")

    def _save(self, tag):
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        torch.save(self.model.state_dict(),
                   os.path.join(self.config.checkpoint_dir, f"prob_model_{tag}.pt"))
        torch.save(self.p_head.state_dict(),
                   os.path.join(self.config.checkpoint_dir, f"prob_p_head_{tag}.pt"))
        torch.save(self.sigma_head.state_dict(),
                   os.path.join(self.config.checkpoint_dir, f"prob_sigma_head_{tag}.pt"))
        print(f"Saved probability SFT checkpoint: {tag}")


# ---------------------------------------------------------------------------
# Sigma-only fine-tuner
# ---------------------------------------------------------------------------

class SigmaFineTuner:
    """
    Fine-tunes ONLY the sigma head on domain-specific or biased data.

    After pretraining on unbiased human judgments, use this to improve
    second-order uncertainty in specialized domains without letting the
    P head absorb biased signals. Can be run periodically as world changes.

    Data format (jsonl): same as ProbabilitySFTDataset
      {"input": "<formatted prompt>", "probability": 0.87}
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        p_head: nn.Linear,
        sigma_head: nn.Linear,
        tokenizer: AutoTokenizer,
        config: SFTConfig,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.p_head = p_head.to(device)
        self.sigma_head = sigma_head.to(device)
        self.tokenizer = tokenizer
        self.config = config
        self.device = device

        # Freeze trunk and P head — only sigma head trains
        for param in self.model.parameters():
            param.requires_grad_(False)
        for param in self.p_head.parameters():
            param.requires_grad_(False)

    def train(self, data_path: str):
        dataset = ProbabilitySFTDataset(data_path, self.tokenizer, self.config.prob_max_length)
        loader = DataLoader(
            dataset,
            batch_size=self.config.prob_batch_size,
            shuffle=True,
            collate_fn=lambda b: prob_collate(b, self.tokenizer.pad_token_id),
        )

        optimizer = torch.optim.AdamW(
            self.sigma_head.parameters(), lr=self.config.prob_lr
        )
        total_steps = len(loader) * self.config.prob_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, min(self.config.warmup_steps, total_steps), total_steps
        )

        self.model.eval()
        self.sigma_head.train()
        global_step = 0

        for epoch in range(self.config.prob_epochs):
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                true_p = batch["probability"].to(self.device).clamp(0.0, 1.0)

                with torch.no_grad():
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                    )
                    last_hidden = outputs.hidden_states[-1][:, -1, :]
                    p_pred = torch.sigmoid(self.p_head(last_hidden)).squeeze(-1)

                # Sigma target: squared error of P against true label
                sigma_target = (p_pred - true_p) ** 2

                sigma_pred = torch.sigmoid(self.sigma_head(last_hidden)).squeeze(-1)
                loss = nn.functional.mse_loss(sigma_pred, sigma_target)

                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.sigma_head.parameters(), self.config.max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 100 == 0:
                    print(f"Sigma FT | epoch={epoch+1} step={global_step} "
                          f"sigma_loss={loss.item():.4f}")

                if global_step % self.config.save_every_n_steps == 0:
                    self._save(global_step)

        self._save("final")

    def _save(self, tag):
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.config.checkpoint_dir, f"sigma_head_{tag}.pt")
        torch.save(self.sigma_head.state_dict(), path)
        print(f"Saved sigma fine-tune checkpoint: {path}")