"""
training/train.py
=================
DDP-compatible training loop.

Supports single-GPU and multi-GPU (torchrun) with no code changes.
Auto-detects WORLD_SIZE from environment — if >1, initialises DDP.

Key features:
  - Gradient accumulation for large effective batch sizes
  - BF16 automatic mixed precision (no loss scaler needed)
  - FlashAttention via PyTorch SDPA
  - Cosine LR schedule with linear warmup
  - DistributedSampler for correct multi-GPU validation
  - TensorBoard logging (rank-0 only)
  - Checkpoint every N steps with auto-resume
  - SIGTERM handler for graceful preemption (cloud spot instances)
  - Training stability monitoring (NaN, grad spikes, loss spikes)
  - Per-position loss snapshots at steps 100, 1000, 5000

Usage:
  # Single GPU
  python training/train.py --config configs/single_gpu.json

  # Multi-GPU (DDP)
  torchrun --nproc_per_node=2 training/train.py --config configs/multi_gpu.json

  # Resume from checkpoint
  torchrun --nproc_per_node=2 training/train.py \\
      --config configs/multi_gpu.json --resume auto
"""

import argparse
import contextlib
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.dataset import get_train_dataloader, get_val_dataset
from model.gpt import GPT, GPTConfig
from training.lr_schedule import get_lr
from training.monitor import (
    GPU_TFLOPS,
    PositionLossTracker,
    StabilityDetector,
    compute_mfu,
    log_cost_entry,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

_PREEMPTED = False


def _sigterm_handler(signum, frame):
    """Catch cloud spot preemption signal — save checkpoint then exit cleanly."""
    global _PREEMPTED
    _PREEMPTED = True
    log.warning("SIGTERM received — will checkpoint and exit after this step.")


signal.signal(signal.SIGTERM, _sigterm_handler)


# ── DDP ───────────────────────────────────────────────────────────────────────

def setup_ddp() -> tuple[int, int, int]:
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup_ddp() -> None:
    dist.destroy_process_group()


# ── Checkpoints ───────────────────────────────────────────────────────────────

def save_checkpoint(
    model:     nn.Module,
    optimizer: AdamW,
    step:      int,
    val_loss:  float,
    cfg:       dict,
    ckpt_dir:  Path,
    tag:       str = "",
) -> Path:
    path = ckpt_dir / f"ckpt_step{step:07d}{'_' + tag if tag else ''}.pt"
    torch.save({
        "step":      step,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "val_loss":  val_loss,
        "config":    cfg,
    }, path)
    log.info(f"Checkpoint → {path}")
    return path


def load_checkpoint(
    path:      str,
    model:     nn.Module,
    optimizer: AdamW,
    device:    torch.device,
) -> int:
    log.info(f"Resuming from: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    raw  = model.module if hasattr(model, "module") else model
    raw.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    step = ckpt.get("step", 0)
    log.info(f"  Resumed at step={step}  val_loss={ckpt.get('val_loss', '?'):.4f}")
    return step


def find_latest_checkpoint(ckpt_dir: Path) -> Optional[str]:
    ckpts = sorted(ckpt_dir.glob("ckpt_step[0-9]*.pt"))
    return str(ckpts[-1]) if ckpts else None


def prune_checkpoints(ckpt_dir: Path, keep: int = 3) -> None:
    """Keep only the N most recent regular checkpoints."""
    regular = sorted(ckpt_dir.glob("ckpt_step[0-9]??????.pt"))
    for old in regular[:-keep]:
        old.unlink(missing_ok=True)
        log.debug(f"Pruned: {old.name}")


# ── Validation ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_ddp(
    model:       nn.Module,
    val_dataset,
    batch_size:  int,
    rank:        int,
    world_size:  int,
    device:      torch.device,
    n_batches:   int = 80,
) -> float:
    """
    All ranks evaluate their shard; loss is all_reduced to rank-0.
    Uses DistributedSampler for correct, non-overlapping evaluation.
    """
    model.eval()
    sampler = DistributedSampler(
        val_dataset, num_replicas=world_size, rank=rank,
        shuffle=False, drop_last=False,
    )
    loader = DataLoader(val_dataset, batch_size=batch_size, sampler=sampler,
                        num_workers=2, pin_memory=True)

    total = torch.tensor(0.0, device=device)
    count = torch.tensor(0,   device=device)

    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss
        count += 1

    if world_size > 1:
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        dist.all_reduce(count, op=dist.ReduceOp.SUM)

    model.train()
    return (total / count.clamp(min=1)).item()


# ── Training ──────────────────────────────────────────────────────────────────
