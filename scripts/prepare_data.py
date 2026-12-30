#!/usr/bin/env python3
import argparse, json, os, sys, time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.text import normalize_text
from src.filters import filter_iter, passes_filters
from src.dedup import dedupe_texts
from src.tokenizer import train_tokenizer, export_fast_tokenizer
from src.pack import TokenPacker
from src import data_sources as ds


def _hf_token(args):
    if getattr(args, "hf_token", None):
        return args.hf_token
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from src.creds import load_kaggle_hf_token
        return load_kaggle_hf_token()
    except Exception:
        return None


def _upload(repo, local_dir, token, patterns, message):
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=local_dir, repo_id=repo, repo_type="dataset",
                     commit_message=message, allow_patterns=patterns)


def _restore(repo, local_dir, token):
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=local_dir,
                     allow_patterns=["manifest.json", "shards.jsonl", "tokenizer/**", "train/**", "holdout/**"],
                     token=token)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/kaggle/working/outputs/data")
    ap.add_argument("--tokenizer-dir", default="/kaggle/working/outputs/data/tokenizer")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--upload-every-source", action="store_true")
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
    token = _hf_token(args)
    if args.hf_repo and not token:
        raise SystemExit(
            "HF token missing for --hf-repo; check /kaggle/input/jekoor-creds/hf.env "
            "or set HF_TOKEN. Refusing to upload without credentials."
        )
    if args.hf_repo and args.resume_data:
        try:
            from huggingface_hub import HfApi
            exists = HfApi(token=token).repo_exists(args.hf_repo, repo_type="dataset")
        except Exception as e:
            print("could not check dataset repo; starting fresh:", e, flush=True)
            exists = False
        if exists:
            print("restoring dataset manifest/shards/tokenizer from", args.hf_repo, flush=True)
            _restore(args.hf_repo, args.out_dir, token)
        else:
            print("dataset repo not found; starting fresh:", args.hf_repo, flush=True)

    tokenizer_path = os.path.join(args.tokenizer_dir, "tokenizer.json")
    tokenizer_texts = []
    if args.skip_tokenizer and os.path.exists(tokenizer_path):
        print("reusing tokenizer at", args.tokenizer_dir, flush=True)
    else:
        print("collecting tokenizer sample...", flush=True)
    try:
        for i, t in enumerate(ds.iter_fineweb2_hq(args.tokenizer_sample_docs)):
            tokenizer_texts.append(normalize_text(t))
            if len(tokenizer_texts) >= args.tokenizer_sample_docs:
                break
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
    export_fast_tokenizer(os.path.join(args.tokenizer_dir, "tokenizer.json"), args.tokenizer_dir)
    print("tokenizer saved to", args.tokenizer_dir, flush=True)

    upload_patterns = ["tokenizer/**", "train/**", "holdout/**", "shards.jsonl", "manifest.json"]
    if args.hf_repo:
        try:
            _upload(args.hf_repo, args.tokenizer_dir, token, ["tokenizer/**"], "tokenizer")
        except Exception as e:
            print("initial tokenizer upload failed:", e, flush=True)

    shards_path = os.path.join(args.out_dir, "shards.jsonl")
    packer = TokenPacker(os.path.join(args.tokenizer_dir, "tokenizer.json"), args.seq_len, os.path.join(args.out_dir, "train"),
                        manifest_path=shards_path, resume=bool(args.resume_data))
    manifest = {"seed": args.seed, "target_tokens": args.target_tokens, "seq_len": args.seq_len,
               "sources": {}, "filters": {"dropped_pii": 0, "dropped_toxic": 0, "dropped_quality": 0, "dropped_duplicate": 0},
               "shards_manifest": shards_path, "resumed": bool(args.resume_data),
               "hf_repo": args.hf_repo}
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
                    seen_tokens += packer.add(d)
                    if seen_tokens >= args.target_tokens:
                        manifest["sources"][name] = {"docs": docs, "texts": texts}
                        return
        except Exception as e:
            print(f"{name} iterator failed: {e}", flush=True)
        manifest["sources"][name] = {"docs": docs, "texts": texts}
        print(f"{name}: docs={docs} texts={texts} tokens={seen_tokens} elapsed={time.time()-start:.0f}s", flush=True)
        if args.hf_repo and args.upload_every_source:
            try:
                _upload(args.hf_repo, args.out_dir, token, ["tokenizer/**", "train/**", "shards.jsonl"],
                        f"data update after {name} ({seen_tokens} tokens)")
            except Exception as e:
                print(f"periodic upload after {name} failed:", e, flush=True)

    # source order: FineWeb2-HQ, Common Corpus, HPLT, Wikidata
    add_source("fineweb2_hq", lambda limit: ds.iter_fineweb2_hq(limit))
    if seen_tokens < args.target_tokens:
        add_source("common_corpus", lambda limit: ds.iter_common_corpus(limit))
    if seen_tokens < args.target_tokens:
        add_source("hplt3", lambda limit: ds.iter_hplt(limit, max_shards=20))
    if seen_tokens < args.target_tokens:
        add_source("wikidata", lambda limit: ds.iter_wikidata(limit))

    final_train = packer.finish()
    if final_train["tokens"] == 0:
        raise RuntimeError("prepare_data produced zero training tokens; refusing silent empty dataset")
    # holdout: create from a small separate sample (approx 1% of target)
    holdout_packer = TokenPacker(os.path.join(args.tokenizer_dir, "tokenizer.json"), args.seq_len, os.path.join(args.out_dir, "holdout"))
    try:
        for t in ds.iter_fineweb2_hq(200):
            holdout_packer.add(normalize_text(t))
        holdout_packer.finish()
    except Exception as e:
        print("holdout failed:", e, flush=True)
    manifest["holdout"] = holdout_packer.finish()
    manifest["tokens"] = final_train["tokens"]
    manifest["shard_count"] = len(packer.paths)
    manifest["elapsed_s"] = round(time.time() - start, 1)
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2)[:4000], flush=True)

    if args.hf_repo:
        print("uploading final dataset shards/manifest/tokenizer to", args.hf_repo, flush=True)
        _upload(args.hf_repo, args.out_dir, token, upload_patterns, "final dataset + manifest + tokenizer")


if __name__ == "__main__":
    main()
