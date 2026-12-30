#!/usr/bin/env python3
"""Run one isolated Kaggle stage.

Stage separation is enforced in src/orchestrator.py: each stage gets its own
config, local output path, and target HF repos. Smoke never points at the
production data/base/checkpoint repos.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.orchestrator import build_plan  # noqa: E402


def run(cmd, env=None):
    print("+" + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "smoke", "train-2b", "sft", "eval"], default="smoke")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--target-tokens", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--tokenizer-vocab", type=int, default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--sft-dir", default=None)
    ap.add_argument("--hf-repo", default=None, help="override data/train HF repo")
    ap.add_argument("--hf-checkpoints", default=None, help="override checkpoint repo")
    ap.add_argument("--sft-repo", default=None, help="override SFT repo")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--upload-every-source", action="store_true")
    ap.add_argument("--weights", default=None, help="JSON object of source token weights")
    ap.add_argument("--fill-shortfall", dest="fill_shortfall", action="store_true", default=True)
    ap.add_argument("--no-fill-shortfall", dest="fill_shortfall", action="store_false")
    ap.add_argument("--chunk-tokens", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.python = sys.executable

    if args.smoke:
        args.stage = "smoke"

    if not args.dry_run:
        from src.creds import load_kaggle_hf_token

        try:
            load_kaggle_hf_token()
        except Exception as e:
            print("creds loader unavailable:", e, flush=True)

    plan = build_plan(args.stage, args)
    print("EXECUTION_MODE:", plan["mode"], flush=True)
    print("STAGE:", plan["stage"], flush=True)
    for i, cmd in enumerate(plan["commands"], 1):
        print(f"COMMAND {i}:", " ".join(cmd), flush=True)
    if args.dry_run:
        return
    for cmd in plan["commands"]:
        run(cmd)
    print("DONE", plan["stage"], flush=True)


if __name__ == "__main__":
    main()
