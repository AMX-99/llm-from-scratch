"""
data/preprocess.py
==================
Tokenize FineWeb-Edu and write to sharded uint16 .npy files.

Pipeline:
  1. Stream HuggingFaceFW/fineweb-edu (sample-10BT) via datasets
  2. Tokenize with Mistral-7B BPE (32K vocab, use_fast=True)
  3. Hash-based contamination check against benchmark corpora
  4. Write 100M-token shards: first complete shard → val/, rest → train/
  5. Log Chinchilla derivation

Single-process tokenization — avoids PyGILState crash from Pool + streaming.
Bottleneck is network I/O (~500K tok/s), not CPU.

Usage:
  python data/preprocess.py --out_dir ./data/processed
  python data/preprocess.py --out_dir ./data/processed --max_tokens 10_000_000  # dry run
"""

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

TOKENIZER_ID  = "mistralai/Mistral-7B-v0.1"
DATASET_ID    = "HuggingFaceFW/fineweb-edu"
DATASET_NAME  = "sample-10BT"
SHARD_SIZE    = 100_000_000       # tokens per shard
TARGET_TOKENS = 2_340_000_000     # Chinchilla-optimal for ~100M params

# SHA-256 hashes of benchmark examples (populated by load_benchmark_hashes)
_BENCHMARK_HASHES: set[str] = set()


def load_benchmark_hashes(benchmark_dir: Path) -> None:
    """Load hashes of benchmark examples for contamination detection."""
    global _BENCHMARK_HASHES
    for path in benchmark_dir.glob("*.txt"):
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                h = hashlib.sha256(line[:256].lower().encode()).hexdigest()
                _BENCHMARK_HASHES.add(h)
    if _BENCHMARK_HASHES:
        log.info(f"Loaded {len(_BENCHMARK_HASHES):,} benchmark hashes for contamination check.")


def is_contaminated(text: str) -> bool:
    h = hashlib.sha256(text[:256].lower().strip().encode()).hexdigest()
    return h in _BENCHMARK_HASHES


def write_shard(tokens: list[int], shard_idx: int, split: str, out_dir: Path) -> Path:
    (out_dir / split).mkdir(parents=True, exist_ok=True)
    path = out_dir / split / f"shard_{shard_idx:04d}.npy"
    np.save(path, np.array(tokens, dtype=np.uint16))
    log.info(f"  → {split}/shard_{shard_idx:04d}.npy  "
             f"({len(tokens):,} tokens, {path.stat().st_size/1e6:.0f} MB)")
    return path
