"""
scripts/lr_range_test.py
========================
LR range test to verify LR_max before full training.

Trains for n_steps with exponentially increasing LR.
Plot loss vs LR — optimal LR_max is ~10× below the LR where loss diverges.

Usage:
  python scripts/lr_range_test.py --config configs/single_gpu.json
  python scripts/lr_range_test.py --config configs/single_gpu.json --n_steps 100

Result: logs/lr_range_test.json  (step, lr, loss for each step)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.dataset import get_train_dataloader
from model.gpt import GPT, GPTConfig
from training.lr_schedule import lr_range_test_schedule

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(args: argparse.Namespace) -> None:
    with open(args.config) as f:
        cfg = json.load(f)

    model_cfg = GPTConfig(**{k: cfg[k] for k in GPTConfig.__dataclass_fields__ if k in cfg})
    model     = GPT(model_cfg).to(DEVICE)
    log.info(f"Model: {model.count_parameters()['total']/1e6:.1f}M params")

    lrs       = lr_range_test_schedule(args.n_steps)
    optimizer = AdamW(model.parameters(), lr=lrs[0], betas=(0.9, 0.95), weight_decay=0.1)

    loader = get_train_dataloader(
        shard_dir=cfg["data_dir"], context_len=cfg["context_len"],
        batch_size=4, num_workers=0,
    )
    data_iter = iter(loader)
    results   = []
    model.train()

    for step, lr in enumerate(lrs):
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        try:
            x, y = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, y = next(data_iter)

        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        results.append({"step": step, "lr": lr, "loss": loss_val})
        log.info(f"step={step:3d} | lr={lr:.2e} | loss={loss_val:.4f}")

        if loss_val > 10.0 or loss_val != loss_val:
            log.warning(f"Loss diverged at lr={lr:.2e} — stopping.")
            break

    Path("logs").mkdir(exist_ok=True)
    out = Path("logs/lr_range_test.json")
    out.write_text(json.dumps(results, indent=2))

    losses    = [r["loss"] for r in results]
    lrs_used  = [r["lr"]   for r in results]
    min_idx   = int(np.argmin(losses))
    opt_lr    = lrs_used[min_idx] / 10.0
    verdict   = "CONFIRMED" if 1e-4 < opt_lr < 1e-3 else "REVIEW NEEDED"

    log.info(f"\nMin loss {losses[min_idx]:.4f} at lr={lrs_used[min_idx]:.2e}")
    log.info(f"Suggested LR_max : {opt_lr:.2e}")
    log.info(f"Spec LR_max 3e-4 : {verdict}")
    log.info(f"Results → {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  required=True)
    parser.add_argument("--n_steps", type=int, default=80)
    main(parser.parse_args())
