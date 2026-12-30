#!/usr/bin/env python3
"""Fetch a prepared data bundle from the Hub into a fresh Kaggle workspace.

This is used by train/eval stages so stage-to-stage state travels through the
Hub instead of relying on /kaggle/working from a previous kernel.
"""
import argparse
import os
import sys


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="HF dataset repo id")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--token", default=None)
    args = ap.parse_args()
    token = args.token or os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN missing for data fetch; set HF_TOKEN or mount jekoor-creds")
    from huggingface_hub import snapshot_download

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"fetching dataset {args.repo} -> {args.out_dir}", flush=True)
    snapshot_download(
        repo_id=args.repo,
        repo_type="dataset",
        local_dir=args.out_dir,
        allow_patterns=["manifest.json", "shards.jsonl", "tokenizer/**", "train/**", "holdout/**"],
        token=token,
    )
    print("data fetch done", flush=True)


if __name__ == "__main__":
    main()
