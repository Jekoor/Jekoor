#!/usr/bin/env python3
import argparse, json, os, sys, torch, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jekoor_80m.model import LM
from jekoor_80m.tokenizer import load_tokenizer
from jekoor_80m.evaluate import evaluate_bpb, cloze_accuracy, generation_samples

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="eval.json")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--max-batches", type=int, default=20)
    args = ap.parse_args()
    base = args.model if os.path.isdir(args.model) else os.path.dirname(args.model)
    cands = [os.path.join(base, "tokenizer.json"),
             os.path.join(os.path.dirname(base), "tokenizer", "tokenizer.json"),
             os.path.join(os.path.dirname(os.path.dirname(base)), "tokenizer", "tokenizer.json")]
    tokpath = next((p for p in cands if os.path.exists(p)), cands[-1])
    tok = load_tokenizer(tokpath)
    cfg = dict(vocab_size=tok.get_vocab_size(), d_model=64, n_layers=2, n_heads=4, ffn_dim=128, seq_len=2048, tie_embeddings=True) if args.tiny else dict(vocab_size=tok.vocab_size, d_model=768, n_layers=12, n_heads=12, ffn_dim=1792, seq_len=2048, tie_embeddings=True)
    m = LM(**cfg)
    state = None
    for f in ["model.safetensors", "model.pt"]:
        p = os.path.join(args.model, f)
        if os.path.exists(p):
            if f.endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(p)
            else:
                state = torch.load(p, map_location="cpu")["model"]
            break
    if state is not None:
        m.load_state_dict(state, strict=False)
    m = m.cuda() if torch.cuda.is_available() else m
    shards = sorted(glob.glob(os.path.join(args.data, "**", "shard_*.npy"), recursive=True))
    out = {"bpb_or_nats": evaluate_bpb(m, shards[:20], 2048, args.max_batches), "cloze": cloze_accuracy(m, shards[:10], 2048, 200)}
    prompts = ["Jelaskan secara singkat tentang bahasa Indonesia.", "Apa ibu kota Indonesia?", "Bahan bakar mobil berbahan bakar apa?"]
    out["samples"] = generation_samples(m, tok, prompts, max_new_tokens=32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2)[:3000], flush=True)

if __name__ == "__main__":
    main()
