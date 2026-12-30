import json
import os

from src.mixed_sampler import (
    SourceGroup,
    WeightedInterleavedSampler,
    build_source_groups,
)


def test_weighted_sampler_is_complete_deterministic_and_skips_exactly():
    groups = [
        SourceGroup("fineweb2_hq", 0, 550, 0.55),
        SourceGroup("common_corpus", 550, 250, 0.25),
        SourceGroup("hplt3", 800, 150, 0.15),
        SourceGroup("wikidata", 950, 50, 0.05),
    ]
    seq = list(WeightedInterleavedSampler(groups, start=0, seed=42))
    assert len(seq) == 1000
    assert sorted(seq) == list(range(1000))
    assert list(WeightedInterleavedSampler(groups, start=0, seed=42)) == seq
    resumed = list(WeightedInterleavedSampler(groups, start=100, seed=42))
    assert resumed == seq[100:]
    assert len(resumed) == 900

    def source(i):
        if i < 550:
            return "fineweb2_hq"
        if i < 800:
            return "common_corpus"
        if i < 950:
            return "hplt3"
        return "wikidata"

    from collections import Counter

    first100 = Counter(source(i) for i in seq[:100])
    assert first100["fineweb2_hq"] == 55
    assert first100["common_corpus"] == 25
    assert first100["hplt3"] == 15
    assert first100["wikidata"] == 5
    # Sources interleave; no single source dominates a 100-sample window.
    assert max(Counter(source(i) for i in seq[:200]).values()) < 120


def test_build_source_groups_uses_quotas_and_contiguous_sources(tmp_path):
    records = []
    expected = 0
    for name, rows in [("fineweb2_hq", 3), ("common_corpus", 2), ("hplt3", 1)]:
        for _ in range(rows):
            records.append({"shard_idx": expected, "tokens": 2048, "seq_len": 2048, "source": name})
            expected += 1
    (tmp_path / "shards.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    manifest = {
        "seq_len": 2048,
        "quotas": {"fineweb2_hq": 6144, "common_corpus": 4096, "hplt3": 2048},
    }
    groups = build_source_groups(manifest, str(tmp_path))
    assert [g.name for g in groups] == ["fineweb2_hq", "common_corpus", "hplt3"]
    assert [g.count for g in groups] == [3, 2, 1]
    assert [g.start for g in groups] == [0, 3, 5]
    assert abs(sum(g.weight for g in groups) - 1.0) < 1e-9


def test_build_source_groups_falls_back_for_old_shards(tmp_path):
    records = [
        {"shard_idx": 0, "tokens": 2048, "seq_len": 2048},
        {"shard_idx": 1, "tokens": 2048, "seq_len": 2048},
    ]
    (tmp_path / "shards.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    groups = build_source_groups({"seq_len": 2048, "quotas": {"fineweb2_hq": 4096}}, str(tmp_path))
    assert len(groups) == 1
    assert groups[0].name == "__mixed__"
    assert groups[0].count == 2

def test_dataloader_batches_follow_sampler_order():
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    groups = [SourceGroup("a", 0, 55, 0.55), SourceGroup("b", 55, 25, 0.25), SourceGroup("c", 80, 15, 0.15), SourceGroup("d", 95, 5, 0.05)]
    sampler = WeightedInterleavedSampler(groups, start=0, seed=7)
    ds = TensorDataset(torch.arange(100))
    batches = [b[0].tolist() for b in DataLoader(ds, batch_size=8, sampler=sampler)]
    flat = [i for batch in batches for i in batch]
    assert flat == list(sampler)
