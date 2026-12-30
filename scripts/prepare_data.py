#!/usr/bin/env python3
import argparse, json, os, sys, time, hashlib
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jekoor_80m.text import normalize_text
from jekoor_80m.filters import filter_iter, passes_filters
from jekoor_80m.dedup import dedupe_texts
from jekoor_80m.tokenizer import train_tokenizer
from jekoor_80m.pack import TokenPacker
from jekoor_80m import data_sources as ds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/kaggle/working/jekoor80m/data")
    ap.add_argument("--tokenizer-dir", default="/kaggle/working/jekoor80m/tokenizer")
    ap.add_argument("--target-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--max-docs", type=int, default=2_000_000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--tokenizer-sample-docs", type=int, default=5000)
    ap.add_argument("--limit-per-source", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-data", action="store_true", help="append to existing shards/shards.jsonl instead of starting over")
    ap.add_argument("--skip-tokenizer", action="store_true", help="reuse existing tokenizer dir")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.tokenizer_dir, exist_ok=True)

    tokenizer_path = os.path.join(args.tokenizer_dir, "tokenizer.json")
    if args.skip_tokenizer and os.path.exists(tokenizer_path):
        print("reusing tokenizer at", args.tokenizer_dir, flush=True)
    else:
        print("collecting tokenizer sample...", flush=True)
        tokenizer_texts = []
    try:
        for i, t in enumerate(ds.iter_fineweb2_hq(args.tokenizer_sample_docs)):
            tokenizer_texts.append(normalize_text(t))
            if len(tokenizer_texts) >= args.tokenizer_sample_docs: break
    except Exception as e:
        print("fineweb2 tokenizer sample failed:", e, flush=True)
    try:
        for i, t in enumerate(ds.iter_wikidata(200)):
            tokenizer_texts.append(normalize_text(t))
    except Exception as e:
        print("wikidata tokenizer sample failed:", e, flush=True)
    if not args.skip_tokenizer or not os.path.exists(tokenizer_path):
        if not tokenizer_texts:
            tokenizer_texts = ["Ini adalah contoh teks bahasa Indonesia untuk pelatihan tokenizer." * 10]
        train_tokenizer(tokenizer_texts, vocab_size=args.vocab_size, out_dir=args.tokenizer_dir)
    try:
        from jekoor_80m.tokenizer import export_fast_tokenizer
        export_fast_tokenizer(os.path.join(args.tokenizer_dir, "tokenizer.json"), args.tokenizer_dir)
    except Exception as e:
        print("fast tokenizer export failed:", e, flush=True)
    print("tokenizer saved to", args.tokenizer_dir, flush=True)

    shards_path = os.path.join(args.out_dir, "shards.jsonl")
    packer = TokenPacker(os.path.join(args.tokenizer_dir, "tokenizer.json"), args.seq_len, os.path.join(args.out_dir, "train"),
                        manifest_path=shards_path, resume=bool(args.resume_data))
    manifest = {"seed": args.seed, "target_tokens": args.target_tokens, "seq_len": args.seq_len,
               "sources": {}, "filters": {"dropped_pii": 0, "dropped_toxic": 0, "dropped_quality": 0, "dropped_duplicate": 0},
               "shards_manifest": shards_path, "resumed": bool(args.resume_data)}
    if args.resume_data and os.path.exists(os.path.join(args.out_dir, "manifest.json")):
        old = json.load(open(os.path.join(args.out_dir, "manifest.json"), encoding="utf-8"))
        manifest["sources"] = old.get("sources", {})
        manifest["filters"] = old.get("filters", manifest["filters"])
    counts = Counter()
    seen_tokens = packer.n_tokens
    start = time.time()

    def add_source(name, iter_func, limit=None):
        nonlocal seen_tokens
        if args.resume_data and name in manifest.get("sources", {}):
            print(f"{name}: skipped (already in manifest)", flush=True)
            return
        docs = 0
        texts = 0
        try:
            for t in iter_func(limit):
                docs += 1
                if args.max_docs and docs > args.max_docs:
                    break
                if not passes_filters(t):
                    counts[name + "_dropped"] += 1
                    continue
                texts += 1
                for d in dedupe_texts([normalize_text(t)], threshold=0.75, num_perm=128, ngram=5):
                    packer.add(d)
                    seen_tokens += len(d)
                    if seen_tokens >= args.target_tokens:
                        return
        except Exception as e:
            print(f"{name} iterator failed: {e}", flush=True)
        manifest["sources"][name] = {"docs": docs, "texts": texts}
        print(f"{name}: docs={docs} texts={texts} tokens={seen_tokens} elapsed={time.time()-start:.0f}s", flush=True)

    # source order: FineWeb2-HQ, Common Corpus, HPLT, Wikidata
    add_source("fineweb2_hq", lambda limit: ds.iter_fineweb2_hq(limit))
    if seen_tokens < args.target_tokens:
        add_source("common_corpus", lambda limit: ds.iter_common_corpus(limit))
    if seen_tokens < args.target_tokens:
        add_source("hplt3", lambda limit: ds.iter_hplt(limit, max_shards=20))
    if seen_tokens < args.target_tokens:
        add_source("wikidata", lambda limit: ds.iter_wikidata(limit))

    packer.finish()
    # holdout: create from a small separate sample (approx 1% of target)
    holdout_packer = TokenPacker(os.path.join(args.tokenizer_dir, "tokenizer.json"), args.seq_len, os.path.join(args.out_dir, "holdout"))
    try:
        for t in ds.iter_fineweb2_hq(200):
            holdout_packer.add(normalize_text(t))
        holdout_packer.finish()
    except Exception as e:
        print("holdout failed:", e, flush=True)
    manifest["holdout"] = holdout_packer.finish()
    manifest["tokens"] = packer.finish()["tokens"]
    manifest["shard_count"] = len(packer.paths)
    manifest["elapsed_s"] = round(time.time() - start, 1)
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2)[:4000], flush=True)

if __name__ == "__main__":
    main()
