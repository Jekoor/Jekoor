#!/usr/bin/env python3
"""Fast CI smoke: tokenizer/pack/resume/train/resume/eval + exact param count."""
import os, sys, json, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

def main():
    from jekoor_80m.tokenizer import train_tokenizer, export_fast_tokenizer, load_fast_tokenizer, vocab_size
    from jekoor_80m.pack import TokenPacker
    from jekoor_80m.hf_model import build_model, build_config, count_params
    from jekoor_80m.train import train
    from jekoor_80m.evaluate import evaluate_bpb

    root = tempfile.mkdtemp(prefix="jekoor_ci_")
    try:
        tok_dir = os.path.join(root, "tokenizer")
        texts = [f"Contoh kalimat bahasa Indonesia ke-{i} tentang kota dan budaya." for i in range(400)]
        train_tokenizer(texts, vocab_size=256, out_dir=tok_dir)
        export_fast_tokenizer(os.path.join(tok_dir, "tokenizer.json"), tok_dir)
        tok = load_fast_tokenizer(tok_dir)
        assert vocab_size(tok) == 256, vocab_size(tok)

        train_dir = os.path.join(root, "train")
        p = TokenPacker(os.path.join(tok_dir, "tokenizer.json"), 32, train_dir, manifest_path=os.path.join(root, "shards.jsonl"))
        for i in range(60):
            p.add(texts[i % len(texts)])
        p.finish()
        assert len(p.paths) >= 1
        # resume packer appends a new shard
        p2 = TokenPacker(os.path.join(tok_dir, "tokenizer.json"), 32, train_dir, manifest_path=os.path.join(root, "shards.jsonl"), resume=True)
        for _ in range(200):
            p2.add(texts[_ % len(texts)])
        p2.add("Lanjutan data untuk menguji manifest per shard.")
        p2.finish()
        lines = [json.loads(x) for x in open(os.path.join(root, "shards.jsonl"), encoding="utf-8")]
        assert len(lines) >= 2 and lines[-1]["shard_idx"] > lines[0]["shard_idx"]

        hold_dir = os.path.join(root, "holdout")
        hp = TokenPacker(os.path.join(tok_dir, "tokenizer.json"), 32, hold_dir)
        for i in range(10):
            hp.add(texts[(i + 17) % len(texts)])
        hp.finish()

        tiny = {"vocab_size": 256, "d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 4,
                "ffn_dim": 128, "seq_len": 2048, "rope_theta": 10000.0, "rms_norm_eps": 1e-5,
                "tie_embeddings": True}
        cfg = {"model": tiny, "train": {"batch_size": 2, "max_steps": 5, "log_every": 1,
              "save_every_steps": 2, "save_every_seconds": 3600, "token_save_threshold": 10**18,
              "fp16": False, "lr": 1e-3, "weight_decay": 0.01, "betas": [0.9, 0.95], "grad_clip": 1.0}}
        out = os.path.join(root, "ckpt")
        train(cfg, train_dir, out, max_tokens=None, resume=False, tokenizer_dir=tok_dir)
        assert os.path.exists(os.path.join(out, "model.safetensors"))
        assert os.path.exists(os.path.join(out, "latest", "progress.json"))
        # resume a little further
        cfg2 = json.loads(json.dumps(cfg))
        cfg2["train"]["max_steps"] = 8
        train(cfg2, train_dir, out, max_tokens=None, resume=True, tokenizer_dir=tok_dir)
        st = json.load(open(os.path.join(out, "latest", "progress.json")))
        assert st["step"] > 5, st

        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(out)
        shards = sorted([os.path.join(hold_dir, x) for x in os.listdir(hold_dir) if x.endswith(".npy")])
        bpb = evaluate_bpb(model, shards, tok, max_batches=2)
        assert np.isfinite(bpb) and bpb > 0, bpb
        print(f"smoke OK: params={count_params(build_model(build_config(tiny, 256), 256))} bpb={bpb:.4f}")

        full = {"vocab_size": 16384, "d_model": 768, "n_layers": 12, "n_heads": 12, "n_kv_heads": 12,
                "ffn_dim": 1408, "seq_len": 2048, "rope_theta": 10000.0, "rms_norm_eps": 1e-5, "tie_embeddings": True}
        n = count_params(build_model(build_config(full, 16384), 16384))
        assert n == 79_842_048, n
        print(f"full params OK: {n}")
    finally:
        shutil.rmtree(root, ignore_errors=True)

if __name__ == "__main__":
    main()
