"""
training/lr_schedule.py
=======================
Learning rate schedule: linear warmup → cosine decay.

  LR_max at end of warmup (step = warmup_steps)
  LR_min at end of training (step = total_steps)
  Linear interpolation during warmup, cosine curve after.
"""

import math


def get_lr(
    step:         int,
    warmup_steps: int,
    total_steps:  int,
    lr_max:       float,
    lr_min:       float,
) -> float:
    if step < warmup_steps:
        return lr_max * (step + 1) / warmup_steps
    if step >= total_steps:
        return lr_min
    decay_ratio = (step - warmup_steps) / (total_steps - warmup_steps)
    coeff       = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return lr_min + coeff * (lr_max - lr_min)


def lr_range_test_schedule(
    n_steps: int,
    min_lr:  float = 1e-6,
    max_lr:  float = 1e-2,
) -> list[float]:
    """Exponential LR range test. Use loss vs LR plot to find LR_max."""
    factor = (max_lr / min_lr) ** (1 / max(n_steps - 1, 1))
    return [min_lr * (factor ** i) for i in range(n_steps)]
