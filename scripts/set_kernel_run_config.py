#!/usr/bin/env python3
"""Rewrite the constants in kaggle/run.py before pushing the kernel.

Kaggle uploads only the code_file, so the batch-specific stage/resume/extra
values must be embedded in run.py. The repo keeps generic defaults; the
workflow rewrites them in its ephemeral checkout.
"""
import argparse
import json
import pathlib
import re
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="kaggle/run.py")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--resume", default="true")
    ap.add_argument("--extra", default="")
    ap.add_argument("--repo-url", default="https://github.com/Jekoor/Jekoor.git")
    ap.add_argument("--ref", default="main")
    args = ap.parse_args()

    values = {
        "STAGE": args.stage,
        "RESUME": args.resume.strip().lower() not in ("false", "0", "no"),
        "EXTRA_ARGS": args.extra,
        "REPO_URL": args.repo_url,
        "REPO_REF": args.ref,
    }
    path = pathlib.Path(args.file)
    text = path.read_text(encoding="utf-8")
    for name, value in values.items():
        if isinstance(value, bool):
            literal = repr(value)
        else:
            literal = json.dumps(value)
        pattern = rf"^{name}\s*=.*$"
        text, n = re.subn(pattern, f"{name} = {literal}", text, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"could not find constant {name} in {path}")
    path.write_text(text, encoding="utf-8")
    print(f"updated {path}: stage={args.stage} resume={values['RESUME']} extra={args.extra!r}")


if __name__ == "__main__":
    main()