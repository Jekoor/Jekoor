#!/usr/bin/env python3
"""Update managed README/status blocks without touching manual prose.

The workflow opens a PR, so branch protection on main stays intact. Use --check
in CI/dry runs to verify that committed READMEs match the status source.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from pathlib import Path

STAGES = ["data", "smoke", "train-2b", "sft", "eval"]
START = "<!-- jekoor:status:start -->"
END = "<!-- jekoor:status:end -->"


def _status_map(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    stages = data.get("stages", {})
    return stages if isinstance(stages, dict) else {}


def _stage_status(stages: dict, stage: str) -> dict:
    value = stages.get(stage, {})
    return value if isinstance(value, dict) else {"status": str(value)}


def _root_block(stages: dict) -> str:
    lines = [
        "| stage | status | evidence / current facts |",
        "|---|---|---|",
    ]
    for stage in STAGES:
        info = _stage_status(stages, stage)
        status = str(info.get("status", "not run")).replace("|", "/")
        evidence = str(info.get("evidence", "")).replace("|", "/")
        lines.append(f"| `{stage}` | {status} | {evidence} |")
    return "\n".join(lines)


def _stage_block(stages: dict, stage: str) -> str:
    info = _stage_status(stages, stage)
    status = str(info.get("status", "not run"))
    evidence = str(info.get("evidence", ""))
    metrics = info.get("metrics")
    lines = [f"- status: {status}"]
    if evidence:
        lines.append(f"- evidence: {evidence}")
    if metrics:
        lines.append(f"- metrics: {json.dumps(metrics, ensure_ascii=False, sort_keys=True)}")
    return "\n".join(lines)


def _replace(text: str, block: str) -> str:
    if START not in text or END not in text:
        raise SystemExit(f"missing status markers; expected {START!r} and {END!r}")
    pre, rest = text.split(START, 1)
    _, post = rest.split(END, 1)
    return pre + START + "\n" + block + "\n" + END + post


def update_file(path: Path, block: str, check: bool, dry_run: bool) -> bool:
    text = path.read_text(encoding="utf-8")
    try:
        new = _replace(text, block)
    except SystemExit:
        print(f"{path}: missing markers", file=sys.stderr)
        return False
    if new == text:
        return True
    if dry_run:
        print("".join(difflib.unified_diff(text.splitlines(True), new.splitlines(True), fromfile=str(path), tofile=str(path) + " (new)")))
        return False
    if check:
        print(f"{path}: status block differs", file=sys.stderr)
        return False
    path.write_text(new, encoding="utf-8")
    print(f"updated {path}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--status-json", default="status.json")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--stage-docs", default="docs/stages")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    stages = _status_map(Path(args.status_json))
    ok = True
    ok = update_file(Path(args.readme), _root_block(stages), args.check, args.dry_run) and ok
    for stage in STAGES:
        path = Path(args.stage_docs) / f"{stage}.md"
        if not path.exists():
            continue
        ok = update_file(path, _stage_block(stages, stage), args.check, args.dry_run) and ok
    if args.check and not ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
