import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.tokenizer import train_tokenizer
from src.pack import TokenPacker
from src.train import train


def _make_dataset(tmp_path):
    tok_dir = tmp_path / "tokenizer"
    train_tokenizer(["satu dua tiga empat lima", "enam tujuh delapan sembilan sepuluh"], vocab_size=64, out_dir=str(tok_dir))
    tokenizer_path = os.path.join(tok_dir, "tokenizer.json")
    p = TokenPacker(tokenizer_path, 16, str(tmp_path / "train"), manifest_path=str(tmp_path / "shards.jsonl"))
    for i in range(30):
        p.add(f"dokumen ke-{i} dengan cukup kata untuk pengujian pelatihan")
    p.finish()
    return tok_dir


def _config(tmp_path, grad_accum=2, max_steps=3):
    return {
        "model": {"vocab_size": 64, "d_model": 32, "n_layers": 1, "n_heads": 2, "n_kv_heads": 2, "ffn_dim": 64, "seq_len": 16},
        "train": {"batch_size": 2, "grad_accum": grad_accum, "fp16": False, "log_every": 1, "save_every_steps": 1,
                  "save_every_seconds": 3600, "token_save_threshold": 10**9, "max_steps": max_steps, "lr": 1e-4},
    }


def test_train_grad_accum_resume(tmp_path):
    tok = _make_dataset(tmp_path)
    out = tmp_path / "out"
    cfg = _config(tmp_path)
    train(cfg, str(tmp_path / "train"), str(out), max_tokens=10**9, resume=False, tokenizer_dir=str(tok))
    p1 = json.loads((out / "progress.json").read_text())
    assert p1["step"] == 3
    assert p1["tokens_seen"] > 0
    assert (out / "model.safetensors").exists()
    # Resume for two more optimizer steps using a fresh max_steps window.
    cfg2 = _config(tmp_path, max_steps=2)
    train(cfg2, str(tmp_path / "train"), str(out), max_tokens=10**9, resume=True, tokenizer_dir=str(tok))
    p2 = json.loads((out / "progress.json").read_text())
    assert p2["step"] == 5

def test_train_max_steps_minus_one_is_unbounded_not_immediate_stop(tmp_path):
    tok = _make_dataset(tmp_path)
    out = tmp_path / "out"
    cfg = _config(tmp_path, max_steps=-1)
    train(cfg, str(tmp_path / "train"), str(out), max_tokens=1000, resume=False, tokenizer_dir=str(tok))
    p = json.loads((out / "progress.json").read_text())
    assert p["step"] > 1, p["step"]
