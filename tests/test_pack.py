import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.pack import TokenPacker
from src.tokenizer import train_tokenizer


def _make_tok(tmp_path):
    tok_dir = tmp_path / "tokenizer"
    train_tokenizer(
        ["satu dua tiga empat lima enam tujuh delapan sembilan sepuluh"],
        vocab_size=64,
        out_dir=str(tok_dir),
    )
    return tok_dir / "tokenizer.json"


def test_add_many_does_not_flush_per_document(tmp_path):
    tok = _make_tok(tmp_path)
    packer = TokenPacker(str(tok), seq_len=4, out_dir=str(tmp_path / "train"),
                        manifest_path=str(tmp_path / "shards.jsonl"))
    packer.add_many(["satu dua tiga empat", "lima enam tujuh delapan", "sembilan sepuluh"])
    packer.finish()
    assert len(packer.paths) == 1, packer.paths
    lines = [json.loads(x) for x in (tmp_path / "shards.jsonl").read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["tokens"] > 0


def test_resume_appends_and_manifest_total_matches(tmp_path):
    tok = _make_tok(tmp_path)
    manifest = tmp_path / "shards.jsonl"
    p = TokenPacker(str(tok), 8, str(tmp_path / "train"), manifest_path=str(manifest))
    p.add_many(["a b c d e f g h"])
    p.finish()
    total1 = sum(json.loads(x)["tokens"] for x in manifest.read_text().splitlines())
    p2 = TokenPacker(str(tok), 8, str(tmp_path / "train"), manifest_path=str(manifest), resume=True)
    p2.add_many(["i j k l m n o p"])
    p2.finish()
    total2 = sum(json.loads(x)["tokens"] for x in manifest.read_text().splitlines())
    assert total2 > total1
    expected = sum(int(x.size) for f in glob.glob(str(tmp_path / "train" / "*.npy")) for x in [np.load(f)])
    assert total2 == expected
