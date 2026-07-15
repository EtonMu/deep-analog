"""
train.py — Training Script for Deep Analog Style Encoder + LUT Generator

Designed for Google Colab compatibility:
  - Automatic mixed precision (AMP) for T4/A100 GPUs
  - Periodic checkpoint saving to Google Drive
  - TensorBoard logging
  - Gradient accumulation for effective larger batch sizes
  - Learning rate warmup + cosine decay

Usage (Colab):
    !python train.py --config colab_default --data_root /content/data/processed

Usage (Local):
    python train.py --config full --data_root data/processed --gpus 1

Training Phases (following proposal schedule):
  Phase 1: Train LUT branch only (style_dim conditioning)
  Phase 2: Add Film Physics Module (future)
  Phase 3: End-to-end fine-tuning (future)
"""

import os
import sys
import time
import json
import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast

# Add models directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deep_analog_model import DeepAnalog, DeepAnalogLoss, build_deep_analog


# ============================================================
# Dataset (lightweight, compatible with data pipeline output)
# ============================================================

class LUTTrainingDataset(Dataset):
    """
    Dataset for LUT branch training.

    Loads input-target pairs where:
      - Input: original digital photo
      - Target: expert-retouched photo (color grading target)
      - Reference: the target itself is used as style reference during
                   training (self-supervised style extraction)

    Note: During training, we use the target as the style reference so
    the encoder learns to extract the style that, when applied via the
    LUT, reproduces the target. At inference, the reference will be a
    different film photo chosen by the user.
    """

    def __init__(self, data_root: str, split: str = "train",
                 input_size: int = 480, ref_size: int = 224):
        self.data_root = data_root
        self.input_size = input_size
        self.ref_size = ref_size

        self.input_dir = os.path.join(data_root, "input")
        self.target_dir = os.path.join(data_root, "target_lut")

        # Load split file
        splits_dir = os.path.join(os.path.dirname(data_root), "splits")
        split_file = os.path.join(splits_dir, f"{split}.txt")

        if os.path.exists(split_file):
            with open(split_file) as f:
                self.image_ids = [l.strip() for l in f if l.strip()]
        else:
            # Fallback: use all available files
            self.image_ids = sorted([
                os.path.splitext(f)[0]
                for f in os.listdir(self.input_dir)
                if f.lower().endswith(('.jpg', '.png'))
            ])

        # Filter to existing pairs
        self.image_ids = [
            img_id for img_id in self.image_ids
            if self._find(self.input_dir, img_id) and self._find(self.target_dir, img_id)
        ]

        print(f"  [{split}] Loaded {len(self.image_ids)} image pairs")

    def _find(self, directory, img_id):
        for ext in ['.jpg', '.png']:
            if os.path.exists(os.path.join(directory, img_id + ext)):
                return os.path.join(directory, img_id + ext)
        return None

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        from PIL import Image
        import torchvision.transforms as T
        import torchvision.transforms.functional as TF
        import random

        img_id = self.image_ids[idx]
        input_path = self._find(self.input_dir, img_id)
        target_path = self._find(self.target_dir, img_id)

        input_img = Image.open(input_path).convert("RGB")
        target_img = Image.open(target_path).convert("RGB")

        # Ensure same size
        if input_img.size != target_img.size:
            target_img = target_img.resize(input_img.size, Image.LANCZOS)

        # Random horizontal flip (applied identically to both)
        if random.random() > 0.5:
            input_img = TF.hflip(input_img)
            target_img = TF.hflip(target_img)

        # Random crop to input_size
        i, j, h, w = T.RandomCrop.get_params(
            input_img, output_size=(self.input_size, self.input_size)
        )
        input_img = TF.crop(input_img, i, j, h, w)
        target_img = TF.crop(target_img, i, j, h, w)

        # Convert to tensors [0, 1]
        input_tensor = TF.to_tensor(input_img)
        target_tensor = TF.to_tensor(target_img)

        # Reference: resize target for style encoder input
        ref_tensor = TF.to_tensor(
            TF.resize(target_img, [self.ref_size, self.ref_size])
        )

        return {
            "input": input_tensor,
            "target": target_tensor,
            "reference": ref_tensor,
            "img_id": img_id,
        }


# ============================================================
# Training Loop
# ============================================================

class Trainer:
    """
    Training manager for Deep Analog.

    Handles:
      - Mixed precision training
      - Gradient accumulation
      - LR scheduling (warmup + cosine decay)
      - Checkpointing
      - Logging
    """

    def __init__(self, model, criterion, optimizer, scheduler,
                 train_loader, val_loader, config, device):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        self.scaler = GradScaler(enabled=config.get("amp", True))
        self.grad_accum_steps = config.get("grad_accum_steps", 1)

        self.best_psnr = 0.0
        self.global_step = 0
        self.epoch = 0

        # Logging
        self.log_dir = config.get("log_dir", "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.train_log = []

        # Checkpoints
        self.ckpt_dir = config.get("ckpt_dir", "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def train_epoch(self):
        self.model.train()
        epoch_losses = {"total": 0, "l1": 0, "psnr": 0, "smooth": 0, "monotone": 0}
        num_batches = 0

        self.optimizer.zero_grad()

        for batch_idx, batch in enumerate(self.train_loader):
            source = batch["input"].to(self.device)
            target = batch["target"].to(self.device)
            reference = batch["reference"].to(self.device)

            # Forward pass with mixed precision
            with autocast(enabled=self.config.get("amp", True)):
                output = self.model(source, reference)
                losses = self.criterion(output, target)
                loss = losses["total"] / self.grad_accum_steps

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.grad_accum_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                if self.scheduler is not None:
                    self.scheduler.step()

                self.global_step += 1

            # Accumulate metrics
            for k, v in losses.items():
                if k in epoch_losses:
                    epoch_losses[k] += v.item()
            num_batches += 1

            # Log periodically
            if (batch_idx + 1) % max(1, len(self.train_loader) // 10) == 0:
                avg_psnr = epoch_losses["psnr"] / num_batches
                avg_l1 = epoch_losses["l1"] / num_batches
                lr = self.optimizer.param_groups[0]["lr"]
                print(f"    Batch {batch_idx+1}/{len(self.train_loader)} | "
                      f"L1: {avg_l1:.4f} | PSNR: {avg_psnr:.2f} dB | "
                      f"LR: {lr:.2e}")

        # Average losses
        for k in epoch_losses:
            epoch_losses[k] /= max(num_batches, 1)

        return epoch_losses

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        val_losses = {"total": 0, "l1": 0, "psnr": 0}
        num_batches = 0

        for batch in self.val_loader:
            source = batch["input"].to(self.device)
            target = batch["target"].to(self.device)
            reference = batch["reference"].to(self.device)

            with autocast(enabled=self.config.get("amp", True)):
                output = self.model(source, reference)
                losses = self.criterion(output, target)

            for k in val_losses:
                if k in losses:
                    val_losses[k] += losses[k].item()
            num_batches += 1

        for k in val_losses:
            val_losses[k] /= max(num_batches, 1)

        return val_losses

    def save_checkpoint(self, tag: str = "latest"):
        ckpt = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_psnr": self.best_psnr,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "config": self.config,
        }
        if self.scheduler:
            ckpt["scheduler_state_dict"] = self.scheduler.state_dict()

        path = os.path.join(self.ckpt_dir, f"checkpoint_{tag}.pt")
        torch.save(ckpt, path)
        return path

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.epoch = ckpt["epoch"]
        self.global_step = ckpt["global_step"]
        self.best_psnr = ckpt["best_psnr"]
        if self.scheduler and "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        print(f"  Loaded checkpoint from epoch {self.epoch}, PSNR {self.best_psnr:.2f}")

    def train(self, num_epochs: int):
        print(f"\n{'='*60}")
        print(f"  Deep Analog Training — LUT Branch")
        print(f"  Device: {self.device}")
        print(f"  Epochs: {num_epochs}")
        print(f"  Effective batch size: {self.config['batch_size'] * self.grad_accum_steps}")
        print(f"{'='*60}\n")

        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()

            print(f"  Epoch {epoch+1}/{num_epochs}")

            # Train
            train_losses = self.train_epoch()
            epoch_time = time.time() - epoch_start

            # Validate
            val_losses = self.validate()

            # Log
            log_entry = {
                "epoch": epoch + 1,
                "train": train_losses,
                "val": val_losses,
                "lr": self.optimizer.param_groups[0]["lr"],
                "time": epoch_time,
            }
            self.train_log.append(log_entry)

            print(f"  [Train] L1: {train_losses['l1']:.4f} | PSNR: {train_losses['psnr']:.2f} dB")
            print(f"  [Val]   L1: {val_losses['l1']:.4f} | PSNR: {val_losses['psnr']:.2f} dB")
            print(f"  Time: {epoch_time:.1f}s\n")

            # Save checkpoints
            self.save_checkpoint("latest")

            if val_losses["psnr"] > self.best_psnr:
                self.best_psnr = val_losses["psnr"]
                self.save_checkpoint("best")
                print(f"  >>> New best PSNR: {self.best_psnr:.2f} dB\n")

            # Periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"epoch_{epoch+1}")

        # Save final training log
        log_path = os.path.join(self.log_dir, "training_log.json")
        with open(log_path, "w") as f:
            json.dump(self.train_log, f, indent=2)

        print(f"\n  Training complete! Best PSNR: {self.best_psnr:.2f} dB")
        print(f"  Log: {log_path}")
        return self.train_log


# ============================================================
# Learning Rate Scheduler with Warmup
# ============================================================

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """Cosine decay with linear warmup, following Swin Transformer training recipe."""

    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=1e-6):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_steps:
            # Linear warmup
            scale = step / max(1, self.warmup_steps)
        else:
            # Cosine decay
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            scale = 0.5 * (1.0 + math.cos(math.pi * progress))

        return [max(self.min_lr, base_lr * scale) for base_lr in self.base_lrs]


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Train Deep Analog")
    parser.add_argument("--config", type=str, default="colab_default",
                        choices=["colab_default", "full", "debug"])
    parser.add_argument("--data_root", type=str, default="data/processed")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_dir", type=str, default="logs")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--input_size", type=int, default=256)
    parser.add_argument("--ref_size", type=int, default=224)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n  Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

    # Build model
    model, criterion = build_deep_analog(args.config)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Model: {args.config}")
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable:    {trainable_params:,}")
    print(f"  Style Encoder: {model.style_encoder.summary()}")

    # Datasets
    train_dataset = LUTTrainingDataset(
        args.data_root, split="train",
        input_size=args.input_size, ref_size=args.ref_size
    )
    val_dataset = LUTTrainingDataset(
        args.data_root, split="val",
        input_size=args.input_size, ref_size=args.ref_size
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # Optimizer (AdamW following Swin paper)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )

    # LR Scheduler
    total_steps = len(train_loader) * args.num_epochs // args.grad_accum_steps
    warmup_steps = len(train_loader) * args.warmup_epochs // args.grad_accum_steps
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=warmup_steps, total_steps=total_steps
    )

    # Training config
    config = vars(args)
    config["total_steps"] = total_steps
    config["warmup_steps"] = warmup_steps

    # Trainer
    trainer = Trainer(
        model, criterion, optimizer, scheduler,
        train_loader, val_loader, config, device
    )

    # Resume from checkpoint
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train(args.num_epochs)


if __name__ == "__main__":
    main()
