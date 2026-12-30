#!/usr/bin/env python3
import argparse
import json
import os
import sys
import torch
import glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from src.evaluate import evaluate_bpb, cloze_accuracy, generation_samples

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="eval.json")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--max-batches", type=int, default=20)
    args = ap.parse_args()
    tok_path = args.tokenizer or args.model
    tok = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
    from src.tokenizer import vocab_size as _vs
    _vocab = _vs(tok)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    except Exception:
        from src.hf_model import build_model
        cfg = AutoConfig.from_pretrained(args.model).to_dict() if os.path.exists(os.path.join(args.model, "config.json")) else None
        if cfg is None:
            cfg = {"vocab_size": _vocab, "hidden_size": 768, "intermediate_size": 1408,
                   "num_hidden_layers": 12, "num_attention_heads": 12, "num_key_value_heads": 12,
                   "max_position_embeddings": 2048, "tie_word_embeddings": True}
        model = build_model(cfg, _vocab)
        from safetensors.torch import load_file
        state = None
        for f in ["model.safetensors", "model.pt"]:
            p = os.path.join(args.model, f)
            if os.path.exists(p):
                state = load_file(p) if f.endswith(".safetensors") else torch.load(p, map_location="cpu")["model"]
                break
        if state is not None:
            model.load_state_dict(state, strict=False)
    model = model.cuda() if torch.cuda.is_available() else model
    shards = sorted(glob.glob(os.path.join(args.data, "**", "shard_*.npy"), recursive=True))
    out = {"bpb": evaluate_bpb(model, shards[:20], tok, args.max_batches),
           "cloze": cloze_accuracy(model, shards[:10], 200)}
    prompts = ["Jelaskan secara singkat tentang bahasa Indonesia.", "Apa ibu kota Indonesia?", "Bahan bakar mobil berbahan bakar apa?"]
    out["samples"] = generation_samples(model, tok, prompts, max_new_tokens=32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2)[:3000], flush=True)

if __name__ == "__main__":
    main()
