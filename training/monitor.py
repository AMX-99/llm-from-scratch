"""
training/monitor.py
===================
Training instrumentation for the four capstone deliverables.

  StabilityDetector     Deliverable 2 — timestamped instability log
  PositionLossTracker   Deliverable 2 — per-position loss at steps 100/1000/5000
  log_cost_entry        Deliverable 1 — cost ledger (one row per run)
  compute_mfu           Model FLOPs Utilization
"""

import csv
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

# Peak BF16 tensor core TFLOPS per GPU (verified from vendor specs)
GPU_TFLOPS: dict[str, float] = {
    "T4":          65.0,    # NVIDIA T4
    "RTX6000Pro": 250.0,    # RTX PRO 6000 Blackwell (250 TFLOPS BF16 per GPU)
    "A100":       312.0,
    "H100":       989.0,
}


# ── Deliverable 1: Cost Ledger ─────────────────────────────────────────────

_LEDGER_FIELDS = [
    "date", "run_name", "gpu_type", "n_gpus",
    "estimated_cost", "actual_cost", "estimation_error_pct",
    "mfu", "final_val_loss",
]


def log_cost_entry(
    run_name:       str,
    gpu_type:       str,
    n_gpus:         int,
    estimated_cost: float,
    actual_cost:    float,
    mfu:            float,
    final_val_loss: float,
    log_dir:        Path = Path("./logs"),
) -> None:
    """Append one row to logs/cost_ledger.csv."""
    path = log_dir / "cost_ledger.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    err = (
        abs(actual_cost - estimated_cost) / max(abs(estimated_cost), 1e-9) * 100
        if estimated_cost > 0 else 0.0
    )
    row = {
        "date":                  datetime.now().strftime("%Y-%m-%d %H:%M"),
        "run_name":              run_name,
        "gpu_type":              gpu_type,
        "n_gpus":                n_gpus,
        "estimated_cost":        round(estimated_cost, 2),
        "actual_cost":           round(actual_cost, 2),
        "estimation_error_pct":  round(err, 1),
        "mfu":                   round(mfu, 4),
        "final_val_loss":        round(final_val_loss, 4),
    }
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_LEDGER_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    log.info(f"Cost ledger updated → {path}")


def compute_mfu(
    model_params:    int,
    batch_tokens:    int,
    elapsed_seconds: float,
    gpu_tflops:      float,
    n_gpus:          int = 1,
) -> float:
    """
    Model FLOPs Utilization = actual_FLOPs / peak_FLOPs.
    Training FLOPs ≈ 6 × params × tokens (forward + backward).
    """
    if elapsed_seconds <= 0:
        return 0.0
    actual = 6 * model_params * batch_tokens / elapsed_seconds
    peak   = gpu_tflops * 1e12 * n_gpus
    return actual / peak


# ── Deliverable 2: Stability Log ───────────────────────────────────────────

@dataclass
class InstabilityEvent:
    timestamp:   str
    step:        int
    metric_sig:  str
    diagnosis:   str
    change_made: str
    outcome:     str


class StabilityDetector:
    """
    Called every step on rank-0. Detects:
      - NaN loss (model diverged)
      - Gradient norm spike (pre-clip norm > 5.0)
      - Loss spike (sudden increase > 0.3 vs previous step)

    All events are timestamped and written to logs/stability_report.json.
    """

    GRAD_NORM_SPIKE  = 5.0
    LOSS_SPIKE_DELTA = 0.30

    def __init__(self):
        self.prev_loss:  Optional[float]        = None
        self.warmup_lrs: list[tuple[int, float]] = []
        self.events:     list[InstabilityEvent]  = []

    def check(
        self,
        step:      int,
        loss:      float,
        grad_norm: float,
        lr:        float,
        is_warmup: bool = False,
    ) -> Optional[str]:
        if is_warmup:
            self.warmup_lrs.append((step, lr))

        if loss != loss:
            return self._record(step, f"loss=NaN  gnorm={grad_norm:.3f}",
                "NaN loss — BF16 overflow or exploding gradients before clipping",
                "HALTED — emergency checkpoint saved", "PENDING", "NaN_LOSS")

        if grad_norm > self.GRAD_NORM_SPIKE:
            return self._record(step, f"gnorm={grad_norm:.3f} > {self.GRAD_NORM_SPIKE}",
                "Gradient spike — clip at 1.0 is engaged; check LR or data quality",
                "Clipping active; monitoring for recurrence", "MONITORING", "GRAD_SPIKE")

        if self.prev_loss is not None:
            delta = loss - self.prev_loss
            if delta > self.LOSS_SPIKE_DELTA:
                return self._record(step,
                    f"loss_delta=+{delta:.3f}  prev={self.prev_loss:.4f}  now={loss:.4f}",
                    "Loss spike — check warmup/cosine transition or bad data batch",
                    "Logged; will reduce LR 20% if persists >10 steps", "MONITORING", "LOSS_SPIKE")

        self.prev_loss = loss
        return None

    def _record(self, step, metric_sig, diagnosis, change_made, outcome, flag):
        ev = InstabilityEvent(
            timestamp=datetime.now().isoformat(), step=step,
            metric_sig=metric_sig, diagnosis=diagnosis,
            change_made=change_made, outcome=outcome,
        )
        self.events.append(ev)
        log.warning(f"[INSTABILITY @ step {step}] {metric_sig}")
        return flag

    def save_warmup_plot_data(self, log_dir: Path) -> None:
        if self.warmup_lrs:
            (log_dir / "warmup_lr.json").write_text(json.dumps(self.warmup_lrs, indent=2))

    def save_stability_report(self, log_dir: Path) -> None:
        data = {
            "n_events": len(self.events),
            "events":   [asdict(e) for e in self.events],
        }
        if not self.events:
            data["note"] = (
                "Zero instabilities. Per capstone spec: re-run at 2× batch "
                "size and document what breaks."
            )
        (log_dir / "stability_report.json").write_text(json.dumps(data, indent=2))
        log.info(f"Stability report → {log_dir / 'stability_report.json'} ({len(self.events)} events)")


# ── Deliverable 2: Per-Position Loss ──────────────────────────────────────

class PositionLossTracker:
    """
    Records mean per-position cross-entropy loss at steps 100, 1000, and 5000.
    Useful for diagnosing attention sink, position bias, and context utilisation.
    Only runs on rank-0.
    """

    TRACK_STEPS = {100, 1000, 5000}

    def __init__(self, context_len: int, out_dir: Path):
        self.context_len = context_len
        self.out_dir     = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def record(
        self,
        step:   int,
        model:  torch.nn.Module,
        batch:  tuple[torch.Tensor, torch.Tensor],
        device: torch.device,
    ) -> None:
        if step not in self.TRACK_STEPS:
            return

        x, y    = batch[0].to(device), batch[1].to(device)
        raw     = model.module if hasattr(model, "module") else model
        was_training = raw.training
        raw.eval()

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = raw(x)

        B, T, V = logits.shape
        loss_per_pos = (
            F.cross_entropy(logits.view(B * T, V), y.view(B * T), reduction="none")
            .view(B, T).mean(0)
            .float().cpu().numpy()
        )

        out = self.out_dir / f"step_{step:06d}.json"
        out.write_text(json.dumps({
            "step":          step,
            "mean_loss":     float(loss_per_pos.mean()),
            "position_loss": loss_per_pos.tolist(),
        }, indent=2))
        log.info(f"[PosLoss @ step {step}] mean={loss_per_pos.mean():.4f} → {out}")

        if was_training:
            raw.train()
