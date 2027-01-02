#!/usr/bin/env python3
"""Prepare a Jekoor data bundle: filter -> dedup -> tokenize -> pack -> holdout.

The pipeline is resumable. Resume requires the same dataset repo and tokenizer;
the dedup index is part of the bundle so duplicates from earlier sessions are
not reintroduced.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.text import normalize_text
from src.filters import passes_filters
from src.tokenizer import train_tokenizer, export_fast_tokenizer
from src.pack import TokenPacker
from src.dedup import DedupIndex
from src import data_sources as ds
from src.mixing import (DEFAULT_WEIGHTS, FALLBACK_ORDER, PRIORITY_ORDER, allocate_quotas,
                        normalize_weights, plan_source_needs, source_actual_tokens)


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
    import time
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    last_exc = None
    for attempt in range(3):
        try:
            api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True)
            api.upload_folder(folder_path=local_dir, repo_id=repo, repo_type="dataset",
                             commit_message=message, allow_patterns=patterns)
            return
        except Exception as e:  # transient 429/5xx: back off and retry
            last_exc = e
            wait = (attempt + 1) * 60
            print(f"upload attempt {attempt + 1}/3 failed ({e}); retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise last_exc


def _commit_additions(repo, local_dir, token, rel_files, message):
    """Additive-only commit: upload exactly the listed files, nothing else.

    upload_folder() on a big folder produces extra commits and (observed in
    production) dead LFS revisions of unchanged files; HF storage bills every
    revision forever. This helper never touches files that are not listed.
    """
    import time
    from huggingface_hub import CommitOperationAdd, HfApi

    if not rel_files:
        return
    api = HfApi(token=token)
    api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True)
    # huggingface_hub on the Kaggle image predates multi_commits; batch the
    # ops ourselves. Every batch carries only listed (new) files, so the repo
    # history stays purely additive.
    BATCH = 20
    import threading

    def _bounded_commit(ops, timeout_s=900):
        """create_commit has no effective transport timeout; a dead connection
        hangs the whole pipeline (observed: chunk 12 stuck >1h with the local
        buffer full). Run it in a daemon thread and enforce a deadline."""
        outcome = {}

        def run():
            try:
                api.create_commit(repo_id=repo, repo_type="dataset", operations=ops,
                                  commit_message=message)
            except Exception as e:  # noqa: BLE001 - re-raised below
                outcome["err"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(timeout_s)
        if t.is_alive():
            raise TimeoutError(f"create_commit exceeded {timeout_s}s; connection abandoned")
        if "err" in outcome:
            raise outcome["err"]

    for i in range(0, len(rel_files), BATCH):
        batch = rel_files[i:i + BATCH]
        last_exc = None
        for attempt in range(4):
            try:
                ops = [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=os.path.join(local_dir, rel))
                       for rel in batch]
                _bounded_commit(ops)
                last_exc = None
                break
            except Exception as e:  # transient 429/5xx/timeout: back off and retry
                last_exc = e
                wait = (attempt + 1) * 90
                print(f"commit attempt {attempt + 1}/4 failed ({e}); retrying in {wait}s", flush=True)
                time.sleep(wait)
        if last_exc is not None:
            # Cool down so a hard rate limit is not hammered per document.
            time.sleep(300)
            raise last_exc


def _restore(repo, local_dir, token, dedup_repo=None):
    from huggingface_hub import snapshot_download

    # dedup/index.pkl is rewritten every chunk and HF keeps every LFS revision,
    # so a single repo accumulates tens of GB of dead history (observed ~100GB).
    # The index therefore lives in a disposable checkpoint repo; the main data
    # repo stays lean (additive shards + small text files only).
    snapshot_download(
        repo_id=repo,
        repo_type="dataset",
        local_dir=local_dir,
        allow_patterns=["manifest.json", "shards.jsonl", "uploaded.jsonl", "tokenizer/**", "train/**", "holdout/**"],
        token=token,
        max_workers=16,
    )
    if dedup_repo:
        try:
            snapshot_download(
                repo_id=dedup_repo,
                repo_type="dataset",
                local_dir=local_dir,
                allow_patterns=["dedup/**"],
                token=token,
                max_workers=8,
            )
        except Exception as e:
            print(f"dedup checkpoint restore failed ({dedup_repo}): {e}", flush=True)


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

def _write_data_card(path, manifest, args):
    sources = manifest.get("sources", {})
    lines = [
        "# Jekoor data card",
        "",
        f"- target_tokens: {manifest.get('target_tokens')}",
        f"- tokens: {manifest.get('tokens')}",
        f"- seq_len: {manifest.get('seq_len')}",
        f"- vocab_size: {manifest.get('vocab_size')}",
        f"- resumed: {manifest.get('resumed')}",
        "",
        "## Sources",
        "",
        "| source | docs | texts | tokens | quota | overflow | share |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    quotas = manifest.get("quotas") or {}
    shares = manifest.get("actual_shares") or {}
    for name, rec in sources.items():
        lines.append(
            f"| {name} | {rec.get('docs', 0)} | {rec.get('texts', 0)} | "
            f"{rec.get('tokens', 0)} | {quotas.get(name, '')} | "
            f"{rec.get('overflow_tokens', 0)} | {shares.get(name, 0):.3f} |"
        )
    lines += [
        "",
        "## Filters",
        "",
        "```json",
        json.dumps(manifest.get("filters", {}), ensure_ascii=False, indent=2),
        "```",
        "",
        "## License / provenance",
        "",
        "FineWeb2-HQ: ODC-By 1.0 plus Common Crawl terms. Common Corpus: per-document",
        "license; this pipeline filters to permissive licenses. HPLT v3.0 ind_Latn: CC0.",
        "Wikidata: structured data CC0; only Indonesian labels/properties are verbalized.",
        "CC BY-SA and non-commercial sources are excluded.",
        "",
        "Reproduce with `scripts/prepare_data.py --resume-data` or the `data` Kaggle stage.",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/kaggle/working/outputs/data")
    ap.add_argument("--tokenizer-dir", default="/kaggle/working/outputs/data/tokenizer")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--upload-every-source", action="store_true")
    ap.add_argument("--target-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--weights", default=None, help="JSON object of source token weights")
    ap.add_argument("--fill-shortfall", dest="fill_shortfall", action="store_true", default=True)
    ap.add_argument("--no-fill-shortfall", dest="fill_shortfall", action="store_false")
    ap.add_argument("--chunk-tokens", type=int, default=200_000_000)
    ap.add_argument("--max-docs", type=int, default=2_000_000)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--tokenizer-sample-docs", type=int, default=2000)
    ap.add_argument("--limit-per-source", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-data", action="store_true")
    ap.add_argument("--skip-tokenizer", action="store_true")
    ap.add_argument("--retrain-tokenizer", action="store_true")
    ap.add_argument("--dedup-index", default=None)
    ap.add_argument("--dedup-hf-repo", default=None)
    ap.add_argument("--dedup-threshold", type=float, default=0.75)
    ap.add_argument("--dedup-num-perm", type=int, default=128)
    ap.add_argument("--dedup-ngram", type=int, default=5)
    ap.add_argument("--allow-under-target", action="store_true")
    ap.add_argument("--data-card", default=None)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--min-words", type=int, default=40)
    args = ap.parse_args()
    weights_raw = json.loads(args.weights) if args.weights else dict(DEFAULT_WEIGHTS)
    weights = normalize_weights(weights_raw)
    quotas = allocate_quotas(args.target_tokens, weights)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.tokenizer_dir, exist_ok=True)
    token = _hf_token(args)
    if args.hf_repo and not token:
        raise SystemExit(
            "HF token missing for --hf-repo; check /kaggle/input/jekoor-creds/hf.env "
            "or set HF_TOKEN. Refusing to upload without credentials."
        )

    shards_path = os.path.join(args.out_dir, "shards.jsonl")
    manifest_path = os.path.join(args.out_dir, "manifest.json")
    local_manifest_exists = os.path.exists(manifest_path)
    old = {}
    if args.resume_data and local_manifest_exists:
        old = json.load(open(manifest_path, encoding="utf-8"))
    if args.hf_repo and args.resume_data:
        try:
            from huggingface_hub import HfApi
            exists = HfApi(token=token).repo_exists(args.hf_repo, repo_type="dataset")
        except Exception as e:
            print("could not check dataset repo; starting fresh:", e, flush=True)
            exists = False
        if exists:
            print("restoring dataset manifest/shards/tokenizer/dedup from", args.hf_repo, flush=True)
            _restore(args.hf_repo, args.out_dir, token, dedup_repo=args.dedup_hf_repo)
            if not local_manifest_exists and os.path.exists(manifest_path):
                # Fresh Kaggle workspace: local manifest was empty/absent, but
                # HF restored the authoritative manifest.
                old = json.load(open(manifest_path, encoding="utf-8"))
        else:
            print("dataset repo not found; starting fresh:", args.hf_repo, flush=True)

        # An empty/partially uploaded HF repo can restore zero files. If the
        # manifest is gone and no shards exist, treat this as a fresh data
        # build instead of failing on the missing tokenizer; never do that
        # when shards are present, because overwriting them would lose data.
        if args.resume_data and not os.path.exists(manifest_path):
            if os.path.exists(shards_path):
                raise SystemExit(
                    "resume-data restored no manifest but found shards; refusing to "
                    "overwrite a partially restored dataset. Run a fresh data stage "
                    "or repair the HF repo first."
                )
            print("no manifest found after restore; starting fresh data build", flush=True)
            args.resume_data = False
            old = {}

    tokenizer_path = os.path.join(args.tokenizer_dir, "tokenizer.json")
    tokenizer_exists = os.path.exists(tokenizer_path)
    if args.resume_data and not tokenizer_exists:
        raise SystemExit(
            "--resume-data requires an existing tokenizer; refusing to silently change "
            "tokenizer identity on a packed dataset. Run a fresh data stage (without "
            "--resume-data) if the tokenizer must change."
        )
    if args.resume_data and args.retrain_tokenizer:
        raise SystemExit(
            "--retrain-tokenizer with --resume-data is unsafe (old shards would use a "
            "different tokenizer). Run a fresh data stage instead."
        )
    if args.resume_data and tokenizer_exists and not args.retrain_tokenizer:
        print("reusing tokenizer at", args.tokenizer_dir, flush=True)
    elif args.skip_tokenizer and not tokenizer_exists:
        raise SystemExit("--skip-tokenizer requested but tokenizer is missing")
    elif not args.resume_data or not tokenizer_exists:
        print("collecting tokenizer sample...", flush=True)
        tokenizer_texts = []
        try:
            for i, t in enumerate(ds.iter_fineweb2_hq(args.tokenizer_sample_docs)):
                tokenizer_texts.append(normalize_text(t))
                if len(tokenizer_texts) >= args.tokenizer_sample_docs:
                    break
        except Exception as e:
            print("fineweb2 tokenizer sample failed:", e, flush=True)
        try:
            for t in ds.iter_wikidata(200):
                tokenizer_texts.append(normalize_text(t))
        except Exception as e:
            print("wikidata tokenizer sample failed:", e, flush=True)
        if not tokenizer_texts:
            raise RuntimeError("no tokenizer samples collected; refusing dummy tokenizer")
        train_tokenizer(tokenizer_texts, vocab_size=args.vocab_size, out_dir=args.tokenizer_dir)
        export_fast_tokenizer(tokenizer_path, args.tokenizer_dir)
    print("tokenizer ready at", args.tokenizer_dir, flush=True)

    # dedup/** intentionally excluded from periodic main-repo uploads: index.pkl
    # is rewritten every chunk and HF keeps every LFS revision, which previously
    # bloated a repo to ~100GB of dead history. Periodic chunks carry no dedup;
    # the index goes to --dedup-hf-repo (disposable checkpoint) and lands on the
    # main repo only once, in the final upload.
    upload_patterns = ["tokenizer/**", "train/**", "holdout/**", "shards.jsonl", "manifest.json", "dedup/**", "data_card.md"]
    if args.hf_repo:
        try:
            _upload(args.hf_repo, args.tokenizer_dir, token, ["tokenizer/**"], "tokenizer")
        except Exception as e:
            print("initial tokenizer upload failed:", e, flush=True)

    dedup_path = args.dedup_index or os.path.join(args.out_dir, "dedup", "index.pkl")
    if args.resume_data:
        if os.path.exists(dedup_path):
            dedup = DedupIndex.load(dedup_path)
        else:
            # Old bundles may predate a dedup index. Preserve their shards and
            # start a fresh dedup index; this avoids refusing a resumable
            # manifest while still not deleting old shards.
            print(f"WARNING: dedup index missing at {dedup_path}; starting fresh dedup for resume", flush=True)
            dedup = DedupIndex(threshold=args.dedup_threshold, num_perm=args.dedup_num_perm, ngram=args.dedup_ngram)
    else:
        dedup = DedupIndex(threshold=args.dedup_threshold, num_perm=args.dedup_num_perm, ngram=args.dedup_ngram)

    packer = TokenPacker(tokenizer_path, args.seq_len, os.path.join(args.out_dir, "train"),
                        manifest_path=shards_path, resume=bool(args.resume_data))
    manifest = {
        "seed": args.seed,
        "target_tokens": args.target_tokens,
        "seq_len": args.seq_len,
        "vocab_size": args.vocab_size,
        "sources": old.get("sources", {}),
        "filters": dict(old.get("filters", {"dropped_pii": 0, "dropped_toxic": 0, "dropped_quality": 0, "dropped_duplicate": 0})),
        "dedup": {"path": dedup_path, "threshold": args.dedup_threshold, "num_perm": args.dedup_num_perm, "ngram": args.dedup_ngram},
        "shards_manifest": shards_path,
        "resumed": bool(args.resume_data),
        "hf_repo": args.hf_repo,
        "weights": weights,
        "quotas": quotas,
        "fill_shortfall": bool(args.fill_shortfall),
        "chunk_tokens": int(args.chunk_tokens),
    }
    uploaded_ledger = os.path.join(args.out_dir, "uploaded.jsonl")
    uploaded: set[str] = set()
    if os.path.exists(uploaded_ledger):
        with open(uploaded_ledger, encoding="utf-8") as f:
            for line in f:
                try:
                    uploaded.add(json.loads(line)["path"])
                except Exception:
                    pass
    elif bool(args.resume_data):
        # No ledger but we restored shards from HF: everything packer holds was
        # already uploaded; only files created this session need committing.
        uploaded.update(packer.paths)

    def persist(message: str) -> None:
        manifest["tokens"] = packer.n_tokens
        manifest["target_met"] = packer.n_tokens >= args.target_tokens
        manifest["shard_count"] = len(packer.paths)
        manifest["filters"].update({k: v for k, v in counts.items() if k.endswith("_dropped")})
        manifest["elapsed_s"] = round(time.time() - start, 1)
        _write_json(manifest_path, manifest)
        if args.hf_repo and args.upload_every_source:
            try:
                # Additive-only: commit new shards + the small rewritten files.
                # NEVER re-upload unchanged shards (every LFS revision bills
                # forever; re-uploads caused ~100GB dead storage in production).
                new_shards = [p for p in packer.paths if p not in uploaded]
                rels = []
                for p in new_shards:
                    rels.append(os.path.relpath(p, args.out_dir))
                for name in ("shards.jsonl", "manifest.json", "data_card.md", "uploaded.jsonl"):
                    p = os.path.join(args.out_dir, name)
                    if os.path.exists(p):
                        rels.append(name)
                _commit_additions(args.hf_repo, args.out_dir, token, rels, message)
                with open(uploaded_ledger, "a", encoding="utf-8") as f:
                    for p in new_shards:
                        f.write(json.dumps({"path": p}) + "\n")
                uploaded.update(new_shards)
            except Exception as e:
                print(f"periodic commit failed ({message}): {e}", flush=True)
        if args.dedup_hf_repo:
            try:
                # Disposable checkpoint repo: absorbs index.pkl churn so the
                # main repo never accumulates dead LFS revisions.
                _commit_additions(args.dedup_hf_repo, args.out_dir, token, ["dedup/index.pkl"], message)
            except Exception as e:
                print(f"dedup checkpoint upload failed ({message}): {e}", flush=True)

    counts = Counter()
    docs_seen = 0
    start = time.time()
    per_source_limit = args.limit_per_source or args.max_docs

    def _shard_actuals(shards_path: str, quotas: dict[str, int]) -> dict[str, int] | None:
        """Derive per-source token counts from shards.jsonl, ignoring manifest drift."""
        if not os.path.exists(shards_path):
            return None
        counts_src = {name: 0 for name in quotas}
        rows = 0
        try:
            with open(shards_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    rows += 1
                    src = rec.get("source")
                    if src in counts_src:
                        counts_src[src] += int(rec.get("tokens", 0) or 0)
        except OSError:
            return None
        return counts_src if rows else {name: 0 for name in quotas}

    shard_counts = _shard_actuals(shards_path, quotas)
    actuals = shard_counts if shard_counts is not None else {
        name: source_actual_tokens(old, name) for name in quotas
    }
    needs = plan_source_needs(
        args.target_tokens, quotas, actuals, bool(args.fill_shortfall),
        PRIORITY_ORDER, FALLBACK_ORDER,
    )
    print("data quotas:", json.dumps(quotas, sort_keys=True), flush=True)
    print("data actuals:", json.dumps(actuals, sort_keys=True), flush=True)
    print("data needs:", json.dumps(needs, sort_keys=True), flush=True)

    source_iterators = {
        "fineweb2_hq": lambda limit: ds.iter_fineweb2_hq(limit),
        "common_corpus": lambda limit: ds.iter_common_corpus(limit),
        "hplt3": lambda limit: ds.iter_hplt(limit, max_shards=20),
        "wikidata": lambda limit: ds.iter_wikidata(limit),
    }

    def _record_source(name: str, added: int, docs: int, texts: int, exhausted: bool = False):
        old_rec = dict(manifest.get("sources", {}).get(name) or {})
        # Trust the source's own actual_tokens, not a stale aggregate/tokens
        # field from an old manifest. Falling back to aggregate totals is what
        # let a corrupt common_corpus entry leak 12B tokens into the 200M plan.
        old_tokens = int(actuals.get(name, 0) or 0)
        actual = old_tokens + int(added)
        quota = int(quotas.get(name, 0))
        rec = dict(old_rec)
        rec.update({
            "quota": quota,
            "actual_tokens": actual,
            "tokens": actual,
            "overflow_tokens": max(0, actual - quota),
            "exhausted": bool(exhausted),
            "docs": int(old_rec.get("docs", 0) or 0) + int(docs),
            "texts": int(old_rec.get("texts", 0) or 0) + int(texts),
        })
        manifest["sources"][name] = rec
        actuals[name] = actual
        return rec

    def consume_source(name: str, need: int) -> tuple[int, bool]:
        """Consume up to `need` new tokens from one source.

        Completed chunks are flushed, dedup-saved, manifest-updated and uploaded
        before the next chunk. If the process dies mid-chunk, completed chunks
        survive; the source is re-read from its beginning on resume and dedup
        skips already-counted texts.
        """
        if need <= 0:
            return 0, True
        nonlocal docs_seen
        packer.set_source(name)
        iterator = source_iterators[name](per_source_limit)
        added_total = 0
        since_commit = 0
        docs_total = 0
        texts_total = 0
        try:
            for t in iterator:
                if args.max_docs and docs_seen >= args.max_docs:
                    break
                docs_seen += 1
                docs_total += 1
                if args.limit_per_source and docs_total >= args.limit_per_source:
                    break
                if not passes_filters(t, min_chars=args.min_chars, min_words=args.min_words):
                    counts[name + "_dropped"] += 1
                    continue
                text = normalize_text(t)
                if not dedup.add(text):
                    counts[name + "_dropped"] += 1
                    continue
                texts_total += 1
                # Count tokens from n_tokens (updated per add), not the
                # return value; this keeps manifest actuals equal to shards.
                before_tokens = packer.n_tokens
                packer.add(text)
                added_total += packer.n_tokens - before_tokens
                since_commit += packer.n_tokens - before_tokens
                # Commit at most once per chunk_tokens: without this gate the
                # boundary condition stays true for every following document,
                # spamming HF with hundreds of full commits (observed 316
                # commits / ~54GB of dedup index revisions).
                if since_commit >= args.chunk_tokens or added_total >= need:
                    packer.flush()
                    _record_source(name, added_total, docs_total, texts_total)
                    dedup.save(dedup_path)
                    persist(f"{name}: chunk {added_total} tokens (need {need})")
                    since_commit = 0
                    if added_total >= need:
                        return added_total, False
        except Exception as e:
            print(f"{name} iterator failed after {added_total} tokens: {e}", flush=True)
            _record_source(name, added_total, docs_total, texts_total, exhausted=True)
            dedup.save(dedup_path)
            persist(f"{name} iterator failed; kept {added_total} tokens")
            return added_total, True
        _record_source(name, added_total, docs_total, texts_total, exhausted=True)
        dedup.save(dedup_path)
        persist(f"{name}: exhausted with {added_total} tokens")
        return added_total, True

    # Fill quota deficits first, then any remaining budget via fallback sources.
    pending = dict(needs)
    exhausted_sources: set[str] = set()
    for _pass in range(3):
        if packer.n_tokens >= args.target_tokens:
            break
        progressed = False
        order = [s for s in PRIORITY_ORDER if s in quotas]
        if _pass > 0:
            order = [s for s in FALLBACK_ORDER if s in quotas]
        for name in order:
            if packer.n_tokens >= args.target_tokens:
                break
            need = int(pending.get(name, 0))
            if need <= 0:
                continue
            added, exhausted = consume_source(name, min(need, args.target_tokens - packer.n_tokens))
            print(f"{name}: added={added} exhausted={exhausted} total={packer.n_tokens}", flush=True)
            import gc
            gc.collect()
            progressed = True
            pending[name] = 0
            if exhausted and added < need:
                exhausted_sources.add(name)
            if packer.n_tokens >= args.target_tokens:
                break
        if packer.n_tokens >= args.target_tokens:
            break
        if not args.fill_shortfall or not progressed:
            break
        # Recompute after any exhaustion/over-quota actuals; this assigns the
        # remaining budget to fallback sources (possibly above nominal quota).
        pending = plan_source_needs(
            args.target_tokens, quotas, actuals, True, PRIORITY_ORDER, FALLBACK_ORDER,
            exhausted_sources,
        )

    # Finalize quota/actual/share metadata without deleting old shards/records.
    # Flush and resync from shards so buffered/never-written tokens cannot
    # make manifest tokens drift above the uploaded shard total.
    packer.flush()
    final_shards = _shard_actuals(shards_path, quotas)
    if final_shards is not None:
        actuals = final_shards
    for name in quotas:
        rec = manifest.get("sources", {}).get(name) or {}
        # Use the running counters, which were seeded from shards.jsonl, so a
        # corrupt manifest actual_tokens (e.g. a char count) cannot leak in.
        actual = int(actuals.get(name, 0) or 0)
        quota = int(quotas.get(name, 0))
        rec.update({
            "quota": quota,
            "actual_tokens": actual,
            "tokens": actual,
            "overflow_tokens": max(0, actual - quota),
        })
        manifest["sources"][name] = rec
    total_actual = sum(int(actuals.get(name, 0) or 0) for name in quotas)
    if total_actual <= 0:
        total_actual = packer.n_tokens or 1
    manifest["tokens"] = total_actual
    manifest["target_met"] = total_actual >= args.target_tokens
    manifest["shard_count"] = len(packer.paths)
    manifest["actual_shares"] = {
        n: (int(actuals.get(n, 0) or 0)) / total_actual
        for n in quotas
    }
    manifest["weights"] = weights
    manifest["quotas"] = quotas
    manifest["fill_shortfall"] = bool(args.fill_shortfall)
    manifest["chunk_tokens"] = int(args.chunk_tokens)

    if total_actual < args.target_tokens and not args.allow_under_target:
        raise RuntimeError(
            f"source budget exhausted: {packer.n_tokens} tokens < target "
            f"{args.target_tokens}. Add permissive Indonesian sources, raise "
            "--max-docs, or rerun with a lower target/--allow-under-target for a pilot. "
            "Refusing to publish an under-target dataset as if it met the target."
        )
    if total_actual < args.target_tokens:
        print(f"WARNING: under target ({total_actual}/{args.target_tokens}); "
              "continuing because --allow-under-target was set", flush=True)

    dedup.save(dedup_path)
    manifest["filters"].update({k: v for k, v in counts.items() if k.endswith("_dropped")})
    final_train = packer.finish()
    if final_train["tokens"] == 0:
        raise RuntimeError("prepare_data produced zero training tokens; refusing silent empty dataset")

    holdout_dir = os.path.join(args.out_dir, "holdout")
    holdout_path = os.path.join(holdout_dir, "shard_00000.npy")
    if args.resume_data and os.path.exists(holdout_path) and old.get("holdout"):
        print("reusing existing holdout", flush=True)
        holdout_manifest = old["holdout"]
        holdout_dropped_dup = int(old.get("holdout_dropped_dup", 0) or 0)
    else:
        holdout_packer = TokenPacker(tokenizer_path, args.seq_len, holdout_dir)
        holdout_dropped_dup = 0
        try:
            for t in ds.iter_fineweb2_hq(200):
                t = normalize_text(t)
                if dedup.add(t):
                    holdout_packer.add(t)
                else:
                    holdout_dropped_dup += 1
            holdout_manifest = holdout_packer.finish()
        except Exception as e:
            print("holdout failed:", e, flush=True)
            raise
    manifest["holdout"] = holdout_manifest
    manifest["holdout_dropped_dup"] = holdout_dropped_dup
    manifest["tokens"] = total_actual
    manifest["target_met"] = total_actual >= args.target_tokens
    manifest["shard_count"] = len(packer.paths)
    manifest["elapsed_s"] = round(time.time() - start, 1)
    manifest["data_card"] = "data_card.md"
    card_path = args.data_card or os.path.join(args.out_dir, "data_card.md")
    _write_data_card(card_path, manifest, args)
    _write_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2)[:4000], flush=True)

    if args.hf_repo:
        print("uploading final dataset shards/manifest/tokenizer/dedup to", args.hf_repo, flush=True)
        try:
            _upload(args.hf_repo, args.out_dir, token, upload_patterns, "final dataset + manifest + tokenizer + dedup + data card")
            if args.dedup_hf_repo:
                _upload(args.dedup_hf_repo, args.out_dir, token, ["dedup/**"], "final dedup index")
        except Exception as e:
            raise RuntimeError(f"final dataset upload to {args.hf_repo} failed: {e}") from e


if __name__ == "__main__":
    main()
