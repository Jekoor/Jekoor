import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dedup import DedupIndex


def test_dedup_is_across_calls_and_persists(tmp_path):
    idx = DedupIndex(threshold=0.8, num_perm=64, ngram=3)
    assert idx.add("kota jakarta adalah ibu kota indonesia")
    assert not idx.add("kota jakarta adalah ibu kota indonesia")
    assert idx.add("teks yang cukup berbeda untuk minhash")
    path = tmp_path / "index.pkl"
    idx.save(path)
    loaded = DedupIndex.load(path)
    assert not loaded.add("kota jakarta adalah ibu kota indonesia")
