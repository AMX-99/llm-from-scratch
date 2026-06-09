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
