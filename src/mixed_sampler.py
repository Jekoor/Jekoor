"""Deterministic source-interleaved sampling over packed shards.

The data pipeline tags new shards with their source in shards.jsonl and writes
source-contiguous shards. This module builds contiguous index ranges per source
and yields a weighted interleaving. Old shards without source tags fall back to
one sequential group so old manifests/shards remain readable without rewriting.
"""

from __future__ import annotations

import heapq
import json
import os
import random
from dataclasses import dataclass

from torch.utils.data import Sampler


@dataclass(frozen=True)
class SourceGroup:
    name: str
    start: int
    count: int
    weight: float


def _read_shard_records(data_dir: str) -> list[dict]:
    path = os.path.join(data_dir, "shards.jsonl")
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def build_source_groups(manifest: dict | None, data_dir: str, default_seq_len: int = 2048) -> list[SourceGroup]:
    """Build contiguous source groups from shards.jsonl.

    A group is only used when all rows for that source are contiguous in the
    sorted shard order. Otherwise one mixed group is returned (old bundles).
    """
    records = _read_shard_records(data_dir)
    if not records:
        return []
    seq_len = int((manifest or {}).get("seq_len") or default_seq_len)
    rows: list[tuple[str, int]] = []
    for rec in records:
        tokens = int(rec.get("tokens", 0))
        source = rec.get("source")
        if not source:
            source = "__mixed__"
        rows.append((str(source), max(0, tokens // seq_len)))
    total = sum(n for _, n in rows)
    if total == 0:
        return []

    # Source rows must be contiguous; otherwise fall back to one mixed group.
    ranges: dict[str, tuple[int, int]] = {}
    start = 0
    for source, n in rows:
        if source in ranges:
            prev_start, prev_end = ranges[source]
            if prev_end != start:
                return [SourceGroup("__mixed__", 0, total, 1.0)]
            ranges[source] = (prev_start, start + n)
        else:
            ranges[source] = (start, start + n)
        start += n

    quotas = (manifest or {}).get("quotas") or {}
    actuals = (manifest or {}).get("actual_shares") or {}
    weights: dict[str, float] = {}
    for source, _ in ranges.items():
        if source == "__mixed__":
            weights[source] = 1.0
        elif source in quotas:
            weights[source] = float(quotas[source])
        elif source in actuals:
            weights[source] = float(actuals[source])
        else:
            weights[source] = 1.0
    total_weight = sum(max(0.0, w) for w in weights.values()) or 1.0
    groups = []
    for source, (start_idx, end_idx) in ranges.items():
        count = end_idx - start_idx
        if count <= 0:
            continue
        groups.append(SourceGroup(source, start_idx, count, max(0.0, weights.get(source, 1.0)) / total_weight))
    return groups


class WeightedInterleavedSampler(Sampler):
    """Deterministic weighted interleaving without replacement.

    Each group has a contiguous index range and a relative weight. A deterministic
    weighted fair queue picks the next group; each group's indices are yielded in
    order. `start` skips exactly the first `start` samples, so resume can use
    start_step * batch_size * grad_accum without repeating or skipping samples.
    """

    def __init__(self, groups: list[SourceGroup], start: int = 0, seed: int = 42):
        if not groups:
            raise ValueError("groups must not be empty")
        self.total = sum(g.count for g in groups)
        self.start = max(0, min(int(start), self.total))
        self.groups = list(groups)
        self.seed = int(seed)
        order = list(range(len(self.groups)))
        random.Random(self.seed).shuffle(order)
        self._order = order

    def __len__(self) -> int:
        return self.total - self.start

    def _generate(self):
        cursors = [g.start for g in self.groups]
        remaining = [g.count for g in self.groups]
        next_time = [0.0 for _ in self.groups]
        # Weighted fair queue: next pickup time increments by 1/weight, so a
        # larger weight is picked more often. Heap ties are deterministic.
        heap: list[tuple[float, int, int]] = []
        for seq, idx in enumerate(self._order):
            if self.groups[idx].count > 0:
                heapq.heappush(heap, (0.0, seq, idx))
        seq_counter = len(self._order)

        def pop_next():
            nonlocal seq_counter
            while heap:
                _, _, idx = heapq.heappop(heap)
                if remaining[idx] <= 0:
                    continue
                cursors[idx] += 1
                remaining[idx] -= 1
                if remaining[idx] > 0:
                    g = self.groups[idx]
                    increment = 1.0 / g.weight if g.weight > 0 else 1.0
                    next_time[idx] += increment
                    heapq.heappush(heap, (next_time[idx], seq_counter, idx))
                    seq_counter += 1
                return cursors[idx] - 1
            return None

        for _ in range(self.start):
            if pop_next() is None:
                break
        while True:
            idx = pop_next()
            if idx is None:
                break
            yield idx

    def __iter__(self):
        return self._generate()