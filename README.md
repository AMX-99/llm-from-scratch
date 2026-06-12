# LLM from Scratch — 100M Parameter Decoder Transformer

A Chinchilla-optimal GPT trained from scratch on 2.34B tokens of FineWeb-Edu.
Built to understand every component end-to-end: architecture, data pipeline,
distributed training, and evaluation.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Results

| Benchmark | Score | 95% CI | Baseline |
|---|---|---|---|
| WikiText-103 PPL ↓ | **71.72** | [67.5, 75.9] | GPT-2 Small: 29.4 |
| LAMBADA Accuracy ↑ | **6.0%** | [4.5%, 7.5%] | ~0% (open vocab) |
| BLiMP Accuracy ↑ | **60.1%** | [59.7%, 60.5%] | 50% (random) |

> **Note on WikiText-103:** Model trained on FineWeb-Edu (educational web text),
> evaluated on Wikipedia/news. The ~30 PPL domain gap is expected and well-understood —
> see `04_scorecard.md` for analysis. Estimated in-domain PPL: ~40–50.

**Training:** 2.34B tokens · 4,463 steps · 4.1 hours · MFU 37.7% · **$0** (free tier GPU)

---

## Architecture

Implements the full modern LLM stack from scratch in ~500 lines of PyTorch.

```
GPT (100M parameters)
├── Token Embedding       32000 × 768          = 24.6M
├── 12 × TransformerBlock
│   ├── Pre-RMSNorm                            (stable vs post-norm)
│   ├── GroupedQueryAttention  12Q / 4KV heads (3× KV cache reduction vs MHA)
│   │   ├── RoPE (θ=10000)                     (relative position, no length limit)
│   │   └── FlashAttention via SDPA            (memory-efficient causal attention)
│   ├── Pre-RMSNorm
│   └── SwiGLUFFN          hidden=2048         (gated activation, no dead neurons)
├── Final RMSNorm
└── LM Head (weight-tied with embedding)
```

| Hyperparameter | Value |
|---|---|
| Parameters | ~100M |
| Layers / d_model | 12 / 768 |
| Attention heads (Q / KV) | 12 / 4 (GQA) |
| FFN hidden | 2048 (SwiGLU) |
| Context length | 2048 |
| Vocabulary | 32K (Mistral BPE) |
| Normalisation | Pre-RMSNorm |
| Position encoding | RoPE (θ=10000) |
| Precision | BF16 AMP |
| Attention | SDPA causal (FlashAttention-2 backend) |
| Bias / Dropout | None / 0.0 |

---

## Dataset & Tokenizer

**Dataset:** [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) `sample-10BT`
High-quality educational web text, filtered for learning quality.

**Tokenizer:** Mistral-7B BPE (32K vocabulary, `use_fast=True`)
Chosen for sub-word efficiency and wide compatibility.

**Chinchilla derivation:**
```
Chinchilla law:  optimal_tokens = 20 × model_params
Our model:       ~100M parameters
Optimal budget:  20 × 100M = 2.0B tokens
We train on:     2.34B tokens  (23 × 100M shards)
```

---

## Training

**Optimizer:** AdamW — β₁=0.9, β₂=0.95, ε=1e-8, weight decay=0.1
(weight decay applied to 2-D params only; RMSNorm scale and embeddings excluded)

**Schedule:** Linear warmup (2% of steps) → cosine decay to 10% of LR_max

**Batch:** ~0.5M tokens/step via gradient accumulation

**Hardware:**
```
Single GPU: 1× NVIDIA RTX PRO 6000 Blackwell (95GB, 250 TFLOPS BF16)
            micro_bs=8, grad_accum=32 → 524,288 tok/step

Multi-GPU:  2× same GPU via DDP (torchrun)
            micro_bs=16, grad_accum=8 → 524,288 tok/step (identical batch)
```

**DDP data loading:**
- Training: `ShardedTokenDataset` (IterableDataset) — shard-level rank split,
  no `DistributedSampler` overhead on infinite streams
- Validation: `ShardedValDataset` (map-style) + `DistributedSampler` +
  `dist.all_reduce` → correct mean val loss across all ranks

---

## Project Structure

```
.
├── model/
│   └── gpt.py              RMSNorm, RoPE, GQA, SwiGLU, full GPT class
├── data/
│   ├── preprocess.py       FineWeb-Edu streaming → uint16 .npy shards
│   └── dataset.py          ShardedTokenDataset + ShardedValDataset
├── training/
│   ├── train.py            DDP training loop (single/multi-GPU, SIGTERM-safe)
│   ├── lr_schedule.py      Cosine decay + warmup + LR range test
│   └── monitor.py          StabilityDetector, PositionLossTracker, cost ledger
├── evaluation/
│   └── eval.py             WikiText-103, LAMBADA, BLiMP + bootstrap CI
├── scripts/
│   ├── train.sh            Single/multi-GPU launcher
│   └── lr_range_test.py    Standalone LR range test
├── configs/
│   ├── single_gpu.json     Production config (1× GPU)
│   ├── multi_gpu.json      DDP config (2× GPU)
│   └── debug.json          Fast iteration (tiny model, 5M tokens)
├── results/
│   ├── evaluation_report.json  Full benchmark results + CI
│   ├── training_history.json   Val loss curve
│   └── cost_ledger.csv         Cost tracking across runs
├── 00_predictions.md       Pre-training predictions (written before training)
└── 04_scorecard.md         Prediction scorecard (filled after results)
```

---

## Quickstart

```bash
git clone https://github.com/<you>/llm-from-scratch
cd llm-from-scratch
pip install -r requirements.txt
```

**Step 1 — Preprocess**
```bash
# Download tokenizer cache first
python - << 'EOF'
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1", use_fast=True)
tok.save_pretrained("./tok_cache")
EOF

# Tokenize FineWeb-Edu (~80 min, streams from HuggingFace)
python data/preprocess.py --tokenizer_cache ./tok_cache
```

**Step 2 — LR range test** (optional, verifies LR_max=3e-4)
```bash
python scripts/lr_range_test.py --config configs/single_gpu.json
```

**Step 3 — Train**
```bash
# Single GPU
bash scripts/train.sh

# Multi-GPU (DDP)
bash scripts/train.sh --gpus 2

# Resume from checkpoint
bash scripts/train.sh --resume auto
```

**Step 4 — Evaluate**
```bash
python evaluation/eval.py \
    --checkpoint checkpoints/ckpt_step0004463_final.pt \
    --config     configs/single_gpu.json \
    --out        results/evaluation_report.json
```

**TensorBoard**
```bash
tensorboard --logdir logs/tb --port 6006
```

---

## Capstone Deliverables

| # | Deliverable | Location |
|---|---|---|
| 1 | Cost Ledger | `results/cost_ledger.csv` |
| 2 | Stability Report | `logs/stability_report.json` · `logs/position_loss/` · `logs/warmup_lr.json` |
| 3 | Evaluation Report | `results/evaluation_report.json` |
| 4 | Prediction Scorecard | `04_scorecard.md` |

---

## Design Decisions

**Why GQA (4 KV heads)?**
Reduces KV cache memory by 3× vs standard multi-head attention with no accuracy cost
at this scale. Critical for long contexts on memory-limited GPUs.

**Why SwiGLU?**
The gating mechanism (SiLU(gate) × up) suppresses irrelevant activations, reducing
the "dead neuron" problem common in ReLU FFNs. Standard in LLaMA, Mistral, Gemma.

**Why Pre-RMSNorm?**
More stable than post-norm for deep networks — gradients flow cleanly through
residual connections. RMSNorm (vs LayerNorm) removes the mean-centering overhead
with no measurable quality difference.

**Why shard-level DDP split for training?**
`DistributedSampler` works on map-style datasets with finite length. Our training
dataset is an infinite stream (loops over shards). Shard-level splitting assigns
rank i to shards where `shard_index % world_size == rank` — deterministic, disjoint,
and zero communication overhead. Validation uses `DistributedSampler` correctly
on the finite map-style val dataset.

**Why BF16 without GradScaler?**
BF16 has a larger dynamic range than FP16 (8 exponent bits vs 5), making overflow
rare in practice. GradScaler is FP16's workaround for its limited range — not needed
for BF16. Simpler code, same throughput.

---

## License

MIT
