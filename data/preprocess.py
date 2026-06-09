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


def main(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    benchmark_dir = Path(args.benchmark_dir)
    if benchmark_dir.exists():
        load_benchmark_hashes(benchmark_dir)

    # Load tokenizer from local cache if provided
    tok_src = args.tokenizer_cache if args.tokenizer_cache else TOKENIZER_ID
    log.info(f"Loading tokenizer: {tok_src}")
    tok = AutoTokenizer.from_pretrained(tok_src, use_fast=True)
    tok.model_max_length = 10 ** 9
    log.info(f"  Vocab size : {tok.vocab_size:,}  |  EOS id : {tok.eos_token_id}")

    log.info(f"Streaming dataset: {DATASET_ID} / {DATASET_NAME}")
    ds = load_dataset(DATASET_ID, name=DATASET_NAME, split="train", streaming=True)

    total_tokens  = 0
    shard_buffer: list[int] = []
    shard_idx     = 0
    val_written   = False
    docs_seen     = 0
    shard_paths:  list[str] = []
    t0 = t_log = time.time()

    for doc in ds:
        text = doc.get("text", "")
        if len(text) < 50 or is_contaminated(text):
            continue

        ids = tok.encode(text, add_special_tokens=False)
        ids.append(tok.eos_token_id)
        shard_buffer.extend(ids)
        total_tokens += len(ids)
        docs_seen    += 1

        # Flush complete shards
        while len(shard_buffer) >= SHARD_SIZE:
            data         = shard_buffer[:SHARD_SIZE]
            shard_buffer = shard_buffer[SHARD_SIZE:]
            split        = "val" if not val_written else "train"
            val_written  = True
            path         = write_shard(data, shard_idx, split, out_dir)
            shard_paths.append(str(path))
            shard_idx += 1

        if time.time() - t_log > 30:
            elapsed = time.time() - t0
            log.info(
                f"{total_tokens / 1e9:.3f}B / {args.max_tokens / 1e9:.2f}B tokens  |  "
                f"{total_tokens / elapsed / 1e3:.0f}K tok/s  |  "
                f"{shard_idx} shards  |  "
                f"ETA {(args.max_tokens - total_tokens) / (total_tokens / elapsed) / 3600:.1f}h"
            )
            t_log = time.time()

        if total_tokens >= args.max_tokens:
            break

    # Flush remainder
    if shard_buffer:
        split = "val" if not val_written else "train"
        path  = write_shard(shard_buffer, shard_idx, split, out_dir)
        shard_paths.append(str(path))
        shard_idx += 1

    # Synthetic val shard for dry runs (no full 100M shard flushed)
    if not val_written:
        val_path = out_dir / "val" / "shard_0000.npy"
        val_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(val_path, np.array([tok.eos_token_id] * 50_000, dtype=np.uint16))
        log.info("Wrote synthetic val shard (dry run — no full shard flushed)")

    elapsed = time.time() - t0

    # ── Chinchilla derivation ──────────────────────────────────────────────────
    chinchilla_N  = total_tokens / 20          # optimal params for this token budget
    our_N         = 117_000_000
    optimal_D     = 20 * our_N                 # optimal tokens for our param count

    stats = {
        "total_tokens":           total_tokens,
        "total_tokens_B":         round(total_tokens / 1e9, 4),
        "docs_processed":         docs_seen,
        "shard_count":            shard_idx,
        "tok_per_sec":            round(total_tokens / max(elapsed, 1)),
        "elapsed_minutes":        round(elapsed / 60, 1),
        "tokenizer":              TOKENIZER_ID,
        "chinchilla": {
            "our_model_params":          our_N,
            "optimal_tokens_for_ours":   optimal_D,
            "optimal_N_for_this_budget": int(chinchilla_N),
            "note": (
                f"Chinchilla law: optimal_tokens = 20 × params. "
                f"Our {our_N/1e6:.0f}M model → {optimal_D/1e9:.2f}B tokens. "
                f"This budget ({total_tokens/1e9:.2f}B) is Chinchilla-optimal for "
                f"{chinchilla_N/1e6:.0f}M params."
            ),
        },
    }
    stats_path = out_dir / "corpus_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))

    log.info("=" * 62)
    log.info("PREPROCESSING COMPLETE")
    log.info(f"  Tokens    : {total_tokens / 1e9:.4f}B")
    log.info(f"  Docs      : {docs_seen:,}")
    log.info(f"  Shards    : {shard_idx}  (val=1, train={max(0, shard_idx-1)})")
    log.info(f"  Throughput: {total_tokens / max(elapsed, 1) / 1e3:.0f}K tok/s")
    log.info(f"  Elapsed   : {elapsed / 60:.1f} min")
    log.info(f"  Stats     : {stats_path}")
    log.info("=" * 62)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tokenize FineWeb-Edu into sharded .npy files")
    parser.add_argument("--out_dir",         default="./data/processed")
    parser.add_argument("--max_tokens",      type=int, default=TARGET_TOKENS)
    parser.add_argument("--tokenizer_cache", default=None,
                        help="Path to locally saved tokenizer (avoids re-downloading)")
    parser.add_argument("--benchmark_dir",   default="./data/benchmarks",
                        help="Directory of .txt files for contamination hashing")
    main(parser.parse_args())
