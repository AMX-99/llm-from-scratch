"""
data/dataset.py
===============
Two dataset classes with clean DDP semantics.

ShardedTokenDataset  (IterableDataset — training)
  Each rank owns a deterministic, disjoint subset of shards.
  Shard-level DDP split avoids DistributedSampler overhead on iterable streams.
  Shuffles shard order per epoch; loops indefinitely.

ShardedValDataset    (Dataset — validation)
  All ranks load the same val shard(s) into memory.
  Use with DistributedSampler + DataLoader for distributed validation.
  dist.all_reduce across ranks gives the true mean val loss.
"""

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader

import logging
log = logging.getLogger(__name__)


class ShardedTokenDataset(IterableDataset):
    """
    Streams uint16 .npy token shards for training.

    DDP: rank i owns shards where (shard_index % world_size == rank).
    This is equivalent to DistributedSampler but works on IterableDataset
    and avoids any cross-rank communication overhead during data loading.
    """

    def __init__(
        self,
        shard_dir:   Path,
        context_len: int = 2048,
        rank:        int = 0,
        world_size:  int = 1,
        seed:        int = 42,
    ):
        super().__init__()
        self.shard_dir   = shard_dir
        self.context_len = context_len
        self.rank        = rank
        self.world_size  = world_size
        self.seed        = seed

        all_shards = sorted(shard_dir.glob("shard_*.npy"))
        if not all_shards:
            raise FileNotFoundError(
                f"No shards found in {shard_dir}. Run data/preprocess.py first."
            )

        self.local_shards = [
            s for i, s in enumerate(all_shards) if i % world_size == rank
        ]
        if not self.local_shards:
            raise RuntimeError(
                f"Rank {rank} has no shards (total={len(all_shards)}, "
                f"world_size={world_size}). Reduce world_size or add shards."
            )
        log.info(f"[Rank {rank}] {len(self.local_shards)}/{len(all_shards)} train shards")

    def __iter__(self):
        epoch = 0
        while True:
            rng    = random.Random(self.seed + epoch * 1000 + self.rank)
            shards = self.local_shards.copy()
            rng.shuffle(shards)

            for path in shards:
                tokens = np.load(path).astype(np.int64)
                for start in range(0, len(tokens) - self.context_len - 1, self.context_len):
                    x = tokens[start           : start + self.context_len]
                    y = tokens[start + 1       : start + self.context_len + 1]
                    yield torch.from_numpy(x).long(), torch.from_numpy(y).long()
            epoch += 1


class ShardedValDataset(Dataset):
    """
    Map-style validation dataset backed by val shards.

    All ranks load the same data; DistributedSampler in the DataLoader
    assigns each rank a disjoint slice. After eval, all_reduce(loss)
    gives the true mean across all ranks.

    Val shards are small enough to hold in CPU RAM (100M tokens = ~200MB uint16).
    """

    def __init__(self, shard_dir: Path, context_len: int = 2048):
        super().__init__()
        shards = sorted(shard_dir.glob("shard_*.npy"))
        if not shards:
            raise FileNotFoundError(f"No val shards found in {shard_dir}")

        tokens = np.concatenate([np.load(s).astype(np.int64) for s in shards])
        n      = len(tokens)
        n_seqs = (n - 1) // context_len

        self.x = np.lib.stride_tricks.as_strided(
            tokens,
            shape=(n_seqs, context_len),
            strides=(tokens.itemsize * context_len, tokens.itemsize),
        ).copy()
        self.y = np.lib.stride_tricks.as_strided(
            tokens[1:],
            shape=(n_seqs, context_len),
            strides=(tokens.itemsize * context_len, tokens.itemsize),
        ).copy()
        log.info(f"Val dataset: {len(shards)} shard(s), {len(self):,} sequences")

    def __len__(self) -> int:
        return min(len(self.x), 50_000)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.x[idx]).long(), torch.from_numpy(self.y[idx]).long()


# ── Factory functions ─────────────────────────────────────────────────────────

def get_train_dataloader(
    shard_dir:   str | Path,
    context_len: int,
    batch_size:  int,
    rank:        int = 0,
    world_size:  int = 1,
    seed:        int = 42,
    num_workers: int = 2,
) -> DataLoader:
    ds = ShardedTokenDataset(
        shard_dir   = Path(shard_dir) / "train",
        context_len = context_len,
        rank        = rank,
        world_size  = world_size,
        seed        = seed,
    )
    return DataLoader(
        ds,
        batch_size         = batch_size,
        num_workers        = num_workers,
        pin_memory         = True,
        prefetch_factor    = 2 if num_workers > 0 else None,
        persistent_workers = num_workers > 0,
    )


def get_val_dataset(shard_dir: str | Path, context_len: int) -> ShardedValDataset:
    """Returns the map-style val dataset. Wrap with DistributedSampler for DDP eval."""
    return ShardedValDataset(Path(shard_dir) / "val", context_len)
