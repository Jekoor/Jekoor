import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_sources import _wikidata_parts
from src.evaluate import cloze_accuracy, evaluate_bpb
from src.pack import TokenPacker
from src.tokenizer import train_tokenizer


def _tok(tmp_path):
    tok_dir = tmp_path / "tokenizer"
    train_tokenizer(
        ["satu dua tiga empat lima enam tujuh delapan sembilan sepuluh"],
        vocab_size=64,
        out_dir=str(tok_dir),
    )
    return tok_dir / "tokenizer.json"


def test_tokenizer_roundtrip_spaces(tmp_path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(_tok(tmp_path)))
    text = "satu dua tiga"
    assert tok.decode(tok.encode(text).ids) == text


def test_pack_flush_keeps_remainder(tmp_path):
    tok = _tok(tmp_path)
    p = TokenPacker(str(tok), seq_len=8, out_dir=str(tmp_path / "train"),
                   manifest_path=str(tmp_path / "shards.jsonl"))
    p.buf = list(range(1, 18))
    p._flush()
    assert p.buf == [17]
    arr = np.load(p.paths[0])
    assert arr.size == 16


def test_pack_no_double_eos(tmp_path):
    tok = _tok(tmp_path)
    p = TokenPacker(str(tok), seq_len=16, out_dir=str(tmp_path / "train"),
                   manifest_path=str(tmp_path / "shards.jsonl"))
    texts = [
        "satu dua tiga",
        "empat lima enam",
        "tujuh delapan sembilan",
        "sepuluh sebelas dua belas",
    ]
    p.add_many(texts)
    p.finish()
    assert p.paths
    ids = np.concatenate([np.load(f).reshape(-1) for f in p.paths])
    eos_id = int(p.tok.token_to_id("<eos>"))
    assert np.any(ids == eos_id)
    assert not np.any((ids[:-1] == eos_id) & (ids[1:] == eos_id))


def test_wikidata_uses_localized_labels():
    row = {
        "label": {"value": "Jakarta"},
        "p31": {"value": "http://www.wikidata.org/entity/Q1077315"},
        "p31Label": {"value": "provinsi"},
        "p17": {"value": "http://www.wikidata.org/entity/Q252"},
        "p17Label": {"value": "Indonesia"},
    }
    text = " ".join(_wikidata_parts(row))
    assert "provinsi" in text
    assert "Indonesia" in text
    assert "http://www.wikidata.org/entity" not in text


class _DummyBPB:
    def __init__(self):
        self.p = np.zeros(1)

    def eval(self):
        return self

    def parameters(self):
        return iter([np.zeros(1)])

    def __call__(self, input_ids, labels):
        class Out:
            loss = np.float64(2.0)
        return Out()


def test_evaluate_bpb_uses_shifted_token_count(tmp_path):
    shard = tmp_path / "shard.npy"
    np.save(shard, np.zeros((1, 4), dtype=np.uint16))
    # HF loss is mean over N-1 shifted targets; with N=4 it is 3 tokens.
    expected = 2.0 * 3 / np.log(2) / 1.0
    got = evaluate_bpb(_DummyBPB(), [str(shard)], tokenizer=None)
    assert got == pytest.approx(expected)


class _ClozeModel:
    def eval(self):
        return self

    def parameters(self):
        return iter([np.zeros(1)])

    def __call__(self, input_ids):
        class Out:
            logits = np.zeros((1, 20, 64))
        return Out()


def test_cloze_accuracy_skips_length_20_without_crash(tmp_path):
    shard = tmp_path / "shard.npy"
    np.save(shard, np.zeros((1, 20), dtype=np.uint16))
    assert cloze_accuracy(_ClozeModel(), [str(shard)]) == 0.0