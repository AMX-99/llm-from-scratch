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

def train(cfg: dict, resume_path: Optional[str] = None) -> None:
    global _PREEMPTED

    # Reduce CUDA memory fragmentation (critical on shared GPU environments)
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128"
    )

    # ── DDP / device ──────────────────────────────────────────────────────────
    use_ddp = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
    if use_ddp:
        rank, world_size, local_rank = setup_ddp()
        device = torch.device(f"cuda:{local_rank}")
    else:
        rank, world_size, local_rank = 0, 1, 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_main = rank == 0

    # Clear any stale CUDA state from previous runs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if is_main:
            free, total = torch.cuda.mem_get_info()
            log.info(f"VRAM free at startup: {free/1e9:.1f}GB / {total/1e9:.1f}GB")

    # ── Paths ─────────────────────────────────────────────────────────────────
    log_dir  = Path(cfg.get("log_dir",        "./logs"))
    ckpt_dir = Path(cfg.get("checkpoint_dir", "./checkpoints"))
    if is_main:
        for d in [log_dir, ckpt_dir, log_dir / "tb", log_dir / "position_loss"]:
            d.mkdir(parents=True, exist_ok=True)
    if use_ddp:
        dist.barrier()

    if is_main:
        log.info("=" * 66)
        log.info(f"  {cfg.get('run_name', 'train')}  |  {datetime.now().isoformat()}")
        log.info(f"  DDP: {use_ddp}  world_size={world_size}  device={device}")
        log.info(f"  Resume: {resume_path or 'None'}")
        log.info("=" * 66)

    writer = SummaryWriter(log_dir=str(log_dir / "tb")) if is_main else None

    # ── Model ─────────────────────────────────────────────────────────────────
    model_cfg = GPTConfig(
        n_layers    = cfg["n_layers"],
        d_model     = cfg["d_model"],
        n_heads     = cfg["n_heads"],
        n_kv_heads  = cfg["n_kv_heads"],
        d_head      = cfg["d_head"],
        ffn_hidden  = cfg["ffn_hidden"],
        context_len = cfg["context_len"],
        vocab_size  = cfg["vocab_size"],
    )
    model = GPT(model_cfg).to(device)
    if is_main:
        p = model.count_parameters()
        log.info(f"Model: {p['total']/1e6:.1f}M parameters")

    if use_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    raw_model = model.module if use_ddp else model

    # ── Optimizer (no weight decay on 1-D params) ──────────────────────────
    decay   = [p for n, p in raw_model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n, p in raw_model.named_parameters() if p.dim() <  2]
    optimizer = AdamW(
        [{"params": decay,   "weight_decay": cfg["weight_decay"]},
         {"params": nodecay, "weight_decay": 0.0}],
        lr    = cfg["lr_max"],
        betas = (cfg["beta1"], cfg["beta2"]),
        eps   = cfg["eps"],
        fused = torch.cuda.is_available(),
    )

    # ── Resume ────────────────────────────────────────────────────────────────
    start_step = 0
    if resume_path:
        start_step = load_checkpoint(resume_path, model, optimizer, device)
    if use_ddp:
        dist.barrier()

    # ── Batch / schedule ──────────────────────────────────────────────────────
    ctx         = cfg["context_len"]
    accum       = cfg.get("grad_accum_steps", 8)
    micro_bs    = max(1, cfg["batch_tokens"] // (world_size * ctx * accum))
    actual_tps  = micro_bs * world_size * ctx * accum
    total_steps = cfg["total_tokens"] // actual_tps
    warmup      = max(1, int(total_steps * 0.02))

    if is_main:
        log.info(f"Batch: micro_bs={micro_bs} × {world_size}GPU × ctx={ctx} × accum={accum}"
                 f" = {actual_tps:,} tok/step")
        log.info(f"Steps: {total_steps:,} total | warmup={warmup} | start={start_step}")
        log.info(f"LR:    {cfg['lr_max']:.1e} → {cfg['lr_min']:.1e}")

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader = get_train_dataloader(
        shard_dir=cfg["data_dir"], context_len=ctx,
        batch_size=micro_bs, rank=rank, world_size=world_size,
        seed=cfg.get("seed", 42), num_workers=cfg.get("num_workers", 4),
    )
    val_dataset = get_val_dataset(shard_dir=cfg["data_dir"], context_len=ctx)

    # ── Instrumentation ───────────────────────────────────────────────────────
    stability   = StabilityDetector()
    pos_tracker = PositionLossTracker(ctx, out_dir=log_dir / "position_loss")
    gpu_tflops  = GPU_TFLOPS.get(cfg.get("gpu_type", "RTX6000Pro"), 250.0)

    # ── Training loop ─────────────────────────────────────────────────────────
    model.train()
    train_iter    = iter(train_loader)
    step          = start_step
    tokens_so_far = start_step * actual_tps
    last_val_loss = float("nan")
    val_losses:   list[tuple[int, float]] = []
    t_start       = time.time()
    t_step        = time.time()

    log.info(f"[Rank {rank}] Training from step {step} → {total_steps}")

    while step < total_steps:
        if _PREEMPTED:
            log.warning(f"Preempting at step {step} — saving checkpoint.")
            if is_main:
                save_checkpoint(raw_model, optimizer, step, last_val_loss,
                                cfg, ckpt_dir, tag="preempted")
            if use_ddp:
                dist.barrier()
            break

        # LR update
        lr = get_lr(step, warmup, total_steps, cfg["lr_max"], cfg["lr_min"])
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        step_loss  = 0.0
        last_batch = None

        for micro_step in range(accum):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            last_batch = (x, y)

            sync_ctx = (
                model.no_sync()
                if use_ddp and micro_step < accum - 1
                else contextlib.nullcontext()
            )
            with sync_ctx:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                    loss    = loss / accum
                loss.backward()
                step_loss += loss.item()

        gnorm = nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()

        tokens_so_far += actual_tps
        step_time      = time.time() - t_step
        t_step         = time.time()

        if is_main and last_batch is not None:
            pos_tracker.record(step, model, last_batch, device)

        if is_main:
            flag = stability.check(step, step_loss, gnorm.item(), lr,
                                   is_warmup=(step < warmup))
            if flag == "NaN_LOSS":
                save_checkpoint(raw_model, optimizer, step, float("nan"),
                                cfg, ckpt_dir, tag="nan_halt")
                break

        # Logging
        if is_main and step % cfg.get("log_interval", 10) == 0:
            mfu   = compute_mfu(raw_model.count_parameters()["total"],
                                actual_tps, step_time, gpu_tflops, world_size)
            tok_s = actual_tps / max(step_time, 1e-6)
            eta_h = (total_steps - step) * step_time / 3600
            log.info(
                f"step={step:5d}/{total_steps} ({100*step/total_steps:4.1f}%) | "
                f"loss={step_loss:.4f} | lr={lr:.2e} | gnorm={gnorm:.3f} | "
                f"tok/s={tok_s:,.0f} | MFU={mfu:.3f} | ETA={eta_h:.1f}h"
            )
            if writer:
                for k, v in [("train/loss", step_loss), ("train/lr", lr),
                              ("train/grad_norm", gnorm.item()), ("train/mfu", mfu),
                              ("train/tok_per_sec", tok_s),
                              ("train/tokens_B", tokens_so_far / 1e9)]:
                    writer.add_scalar(k, v, step)

        # Validation
        val_interval = cfg.get("val_interval", 250)
        if step % val_interval == 0 and step > start_step:
            val_loss = evaluate_ddp(
                model, val_dataset, micro_bs, rank, world_size, device)
            last_val_loss = val_loss
            if is_main:
                val_losses.append((step, val_loss))
                log.info(f"  ╔══ VAL step={step} | val_loss={val_loss:.4f} ══╗")
                if writer:
                    writer.add_scalar("val/loss", val_loss, step)
            if use_ddp:
                dist.barrier()

        # Checkpoint
        ckpt_interval = cfg.get("ckpt_interval", 250)
        if is_main and step % ckpt_interval == 0 and step > start_step:
            save_checkpoint(raw_model, optimizer, step, last_val_loss, cfg, ckpt_dir)
            prune_checkpoints(ckpt_dir, keep=3)

        step += 1

    # ── End of training ───────────────────────────────────────────────────────
    if is_main:
        elapsed   = time.time() - t_start
        final_val = evaluate_ddp(model, val_dataset, micro_bs, rank, world_size, device,
                                 n_batches=200)
        log.info(f"Training complete | time={elapsed/3600:.2f}h | final_val={final_val:.4f}")

        save_checkpoint(raw_model, optimizer, step, final_val, cfg, ckpt_dir, tag="final")

        if writer:
            writer.add_scalar("val/final_loss", final_val, step)
            writer.add_hparams(
                {k: v for k, v in cfg.items()
                 if not k.startswith("_") and isinstance(v, (int, float, str, bool))},
                {"hparam/final_val_loss": final_val},
            )
            writer.close()

        stability.save_warmup_plot_data(log_dir)
        stability.save_stability_report(log_dir)

        (log_dir / "training_history.json").write_text(json.dumps({
            "run_name":       cfg.get("run_name"),
            "val_losses":     val_losses,
            "final_val_loss": final_val,
            "total_tokens":   tokens_so_far,
            "total_steps":    step,
            "total_time_h":   round(elapsed / 3600, 3),
        }, indent=2))

        log_cost_entry(
            run_name       = cfg.get("run_name", "train"),
            gpu_type       = cfg.get("gpu_type", "unknown"),
            n_gpus         = world_size,
            estimated_cost = cfg.get("estimated_cost_usd", 0.0),
            actual_cost    = 0.0,
            mfu            = compute_mfu(
                raw_model.count_parameters()["total"], actual_tps,
                elapsed / max(step - start_step, 1), gpu_tflops, world_size
            ),
            final_val_loss = final_val,
            log_dir        = log_dir,
        )

    if use_ddp:
        cleanup_ddp()


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to JSON config file")
    parser.add_argument("--resume", default=None,
                        help="Checkpoint path, or 'auto' to find latest")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    resume = args.resume
    if resume == "auto":
        ckpt_dir = Path(cfg.get("checkpoint_dir", "./checkpoints"))
        resume   = find_latest_checkpoint(ckpt_dir)
        log.info(f"Auto-resume: {'found ' + resume if resume else 'no checkpoint, starting fresh'}")

    train(cfg, resume_path=resume)
