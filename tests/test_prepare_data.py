import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scripts.prepare_data as pd


TEXTS = [
    "Jakarta adalah ibu kota Indonesia. Kota ini terletak di Pulau Jawa.",
    "Indonesia memiliki banyak budaya dan bahasa daerah.",
    "Jakarta adalah ibu kota Indonesia. Kota ini terletak di Pulau Jawa.",
    "Sekolah dasar mengajukan bacah kepada siswa.",
    "Pesisir Indonesia memiliki banyak pantai.",
    "Budaya Jawa memiliki tari dan wayang.",
    "Indonesia adalah negara kepulauan.",
    "Bahasa Indonesia digunakan di banyak wilayah.",
]


def _run(tmp_path, extra=(), allow=True):
    argv = [
        "prepare_data.py",
        "--out-dir", str(tmp_path / "data"),
        "--tokenizer-dir", str(tmp_path / "data/tokenizer"),
        "--target-tokens", "2000",
        "--max-docs", "1000",
        "--seq-len", "16",
        "--vocab-size", "64",
        "--tokenizer-sample-docs", "10",
        "--limit-per-source", "50",
        "--min-chars", "0",
        "--min-words", "0",
        *extra,
    ]
    if allow:
        argv.append("--allow-under-target")
    old = sys.argv
    sys.argv = argv
    try:
        pd.main()
    finally:
        sys.argv = old


def test_prepare_data_dedups_and_manifests(monkeypatch, tmp_path):
    monkeypatch.setattr(pd.ds, "iter_fineweb2_hq", lambda limit: iter(TEXTS[:limit]))
    monkeypatch.setattr(pd.ds, "iter_common_corpus", lambda limit: iter(TEXTS[2:6]))
    monkeypatch.setattr(pd.ds, "iter_hplt", lambda limit, max_shards=20: iter(TEXTS[4:8]))
    monkeypatch.setattr(pd.ds, "iter_wikidata", lambda limit: iter(TEXTS[6:]))
    _run(tmp_path)
    data = tmp_path / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    assert manifest["tokens"] > 0
    assert manifest["sources"]["fineweb2_hq"]["texts"] == 7  # one exact duplicate removed
    assert (data / "dedup" / "index.pkl").exists()
    assert (data / "data_card.md").exists()
    assert sum(manifest["quotas"].values()) == 2000
    assert abs(sum(manifest["actual_shares"].values()) - 1.0) < 1e-9
    assert "holdout_dropped_dup" in manifest
    shard_records = [json.loads(line) for line in (data / "shards.jsonl").read_text().splitlines() if line.strip()]
    assert shard_records and all("source" in rec for rec in shard_records)


def test_prepare_data_resume_is_stable(monkeypatch, tmp_path):
    monkeypatch.setattr(pd.ds, "iter_fineweb2_hq", lambda limit: iter(TEXTS[:limit]))
    monkeypatch.setattr(pd.ds, "iter_common_corpus", lambda limit: iter(TEXTS[2:6]))
    monkeypatch.setattr(pd.ds, "iter_hplt", lambda limit, max_shards=20: iter(TEXTS[4:8]))
    monkeypatch.setattr(pd.ds, "iter_wikidata", lambda limit: iter(TEXTS[6:]))
    _run(tmp_path)
    first = json.loads((tmp_path / "data/manifest.json").read_text())
    _run(tmp_path, extra=("--resume-data",))
    second = json.loads((tmp_path / "data/manifest.json").read_text())
    assert second["tokens"] == first["tokens"]

def test_prepare_data_fails_when_sources_under_target(monkeypatch, tmp_path):
    monkeypatch.setattr(pd.ds, "iter_fineweb2_hq", lambda limit: iter(TEXTS[:limit]))
    monkeypatch.setattr(pd.ds, "iter_common_corpus", lambda limit: iter(TEXTS[2:6]))
    monkeypatch.setattr(pd.ds, "iter_hplt", lambda limit, max_shards=20: iter(TEXTS[4:8]))
    monkeypatch.setattr(pd.ds, "iter_wikidata", lambda limit: iter(TEXTS[6:]))
    with pytest.raises(RuntimeError, match="source budget exhausted"):
        _run(tmp_path, allow=False)

def test_prepare_resume_without_dedup_index_preserves_shards(monkeypatch, tmp_path):
    monkeypatch.setattr(pd.ds, "iter_fineweb2_hq", lambda limit: iter(TEXTS[:limit]))
    monkeypatch.setattr(pd.ds, "iter_common_corpus", lambda limit: iter(TEXTS[2:6]))
    monkeypatch.setattr(pd.ds, "iter_hplt", lambda limit, max_shards=20: iter(TEXTS[4:8]))
    monkeypatch.setattr(pd.ds, "iter_wikidata", lambda limit: iter(TEXTS[6:]))
    _run(tmp_path)
    data = tmp_path / "data"
    first = json.loads((data / "manifest.json").read_text())
    shard_count = len(list((data / "train").glob("*.npy")))
    (data / "dedup" / "index.pkl").unlink()
    _run(tmp_path, extra=("--resume-data",))
    second = json.loads((data / "manifest.json").read_text())
    assert len(list((data / "train").glob("*.npy"))) >= shard_count
    assert second["tokens"] > 0
    assert "quotas" in second and "actual_shares" in second

def test_prepare_data_weights_cli_override(monkeypatch, tmp_path):
    monkeypatch.setattr(pd.ds, "iter_fineweb2_hq", lambda limit: iter(TEXTS[:limit]))
    monkeypatch.setattr(pd.ds, "iter_common_corpus", lambda limit: iter(TEXTS[2:6]))
    monkeypatch.setattr(pd.ds, "iter_hplt", lambda limit, max_shards=20: iter(TEXTS[4:8]))
    monkeypatch.setattr(pd.ds, "iter_wikidata", lambda limit: iter(TEXTS[6:]))
    weights = {"fineweb2_hq": 0.8, "common_corpus": 0.2, "hplt3": 0.0, "wikidata": 0.0}
    _run(tmp_path, extra=("--weights", json.dumps(weights)))
    manifest = json.loads((tmp_path / "data/manifest.json").read_text())
    assert manifest["quotas"]["fineweb2_hq"] == 1600
    assert manifest["quotas"]["common_corpus"] == 400
    assert manifest["quotas"]["hplt3"] == 0
    assert manifest["quotas"]["wikidata"] == 0
    assert sum(manifest["quotas"].values()) == 2000
