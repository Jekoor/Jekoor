"""Stage orchestration and command construction.

The orchestration contract is intentionally explicit: a stage run must not be
able to silently touch another stage's HF repo, local output, or kernel slug.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from typing import Any

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STAGE_CONFIGS = {
    "data": "configs/data.yaml",
    "smoke": "configs/smoke.yaml",
    "train-2b": "configs/train.yaml",
    "sft": "configs/sft.yaml",
    "eval": "configs/eval.yaml",
}


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _write_temp_config(cfg: dict, tag: str) -> str:
    fd, path = tempfile.mkstemp(prefix=f"jekoor_{tag}_", suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def _data_cmd(stage: str, args, cfg: dict, data_dir: str, resume_data: bool) -> list[str]:
    data_cfg = cfg["data"]
    tokenizer_dir = os.path.join(data_dir, "tokenizer")
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "prepare_data.py"),
        "--out-dir", data_dir,
        "--tokenizer-dir", tokenizer_dir,
        "--target-tokens", str(args.target_tokens or data_cfg["target_tokens"]),
        "--max-docs", str(data_cfg.get("max_docs", 2_000_000)),
        "--seq-len", str(data_cfg.get("seq_len", 2048)),
        "--vocab-size", str(args.tokenizer_vocab or data_cfg.get("vocab_size", 16384)),
        "--tokenizer-sample-docs", str(data_cfg.get("tokenizer_sample_docs", 2000)),
    ]
    hf_repo = getattr(args, "hf_repo", None) or data_cfg.get("hf_repo")
    if hf_repo:
        cmd += ["--hf-repo", hf_repo]
    weights = getattr(args, "weights", None) or data_cfg.get("weights")
    if weights:
        if isinstance(weights, str):
            try:
                weights = json.loads(weights)
            except Exception as e:
                raise ValueError(f"--weights must be valid JSON: {e}") from e
        cmd += ["--weights", json.dumps(weights, separators=(",", ":"), sort_keys=True)]
    fill = getattr(args, "fill_shortfall", None)
    if fill is None:
        fill = bool(data_cfg.get("fill_shortfall", True))
    cmd += ["--fill-shortfall" if fill else "--no-fill-shortfall"]
    chunk = getattr(args, "chunk_tokens", None) or data_cfg.get("chunk_tokens")
    if chunk:
        cmd += ["--chunk-tokens", str(int(chunk))]
    if getattr(args, "upload_every_source", False) or data_cfg.get("upload_every_source", False):
        cmd += ["--upload-every-source"]
    if resume_data:
        cmd += ["--resume-data"]
        if os.path.exists(os.path.join(data_dir, "tokenizer", "tokenizer.json")):
            cmd += ["--skip-tokenizer"]
    return cmd


def _fetch_cmd(repo: str, data_dir: str) -> list[str]:
    return [
        args_python(),
        os.path.join(ROOT, "scripts", "fetch_data.py"),
        "--repo", repo,
        "--out-dir", data_dir,
    ]


def args_python() -> str:
    import sys

    return sys.executable


def _train_payload(cfg: dict, stage: str, args) -> tuple[dict, dict]:
    """Build the exact payload written to the temp training config.

    `train()` expects top-level `model` and a separate `train` mapping. Keeping
    the override in the original `cfg` is a silent no-op and caused KeyError.
    """
    train_cfg = dict(cfg["train"])
    if stage == "smoke":
        model_cfg = train_cfg.pop("model")
    else:
        model_cfg = _load_yaml(os.path.join(ROOT, "configs", "model.yaml"))["model"]
    train_cfg["max_tokens"] = int(args.target_tokens or train_cfg.get("max_tokens") or 2_000_000_000)
    if args.max_steps and args.max_steps > 0:
        train_cfg["max_steps"] = int(args.max_steps)
    payload = dict(cfg)
    payload["model"] = model_cfg
    payload["train"] = train_cfg
    return payload, train_cfg


def _train_cmd(stage: str, args, cfg: dict, data_dir: str, out_dir: str, resume_train: bool) -> list[str]:
    payload, train_cfg = _train_payload(cfg, stage, args)
    cfg_path = _write_temp_config(payload, stage)
    return [
        args_python(),
        "-c",
        "import os, yaml; from src.train import train; "
        f"train(yaml.safe_load(open({cfg_path!r})), "
        f"{os.path.join(data_dir, 'train')!r}, "
        f"{os.path.join(out_dir, 'ckpt')!r}, "
        f"hf_repo={train_cfg.get('hf_repo')!r}, "
        f"hf_ckpt_repo={train_cfg.get('hf_ckpt_repo')!r}, "
        f"max_tokens={train_cfg['max_tokens']}, "
        f"resume={bool(resume_train)}, "
        f"tokenizer_dir={os.path.join(data_dir, 'tokenizer')!r}, "
        f"hf_token=os.environ.get('HF_TOKEN'))",
    ]


def _eval_cmd(stage: str, args, cfg: dict, data_dir: str) -> list[str]:
    eval_cfg = cfg["eval"]
    model = eval_cfg.get("model_dir") or eval_cfg.get("base_model")
    out = eval_cfg.get("out") or os.path.join(cfg.get("paths", {}).get("out", "/kaggle/working/outputs/eval"), "eval.json")
    tokenizer = eval_cfg.get("tokenizer_dir") or os.path.join(data_dir, "tokenizer")
    return [
        args_python(),
        os.path.join(ROOT, "scripts", "evaluate.py"),
        "--model", model,
        "--data", os.path.join(data_dir, "holdout"),
        "--out", out,
        "--tokenizer", tokenizer,
        "--max-batches", str(eval_cfg.get("max_batches", 20)),
    ]


def _sft_cmd(stage: str, args, cfg: dict, sft_dir: str) -> list[str]:
    sft_cfg = dict(cfg["sft"])
    cmd_cfg = {
        "sft": {
            **sft_cfg,
            "max_samples": sft_cfg.get("max_samples", 20000),
            "max_seq_len": sft_cfg.get("max_seq_len", 1024),
        }
    }
    cfg_path = _write_temp_config(cmd_cfg, "sft")
    return [
        args_python(),
        "-c",
        "import os, yaml; from src.sft import sft; "
        f"sft(yaml.safe_load(open({cfg_path!r})), "
        f"{sft_cfg['base_model']!r}, "
        f"{sft_dir!r}, "
        f"hf_repo={sft_cfg.get('hf_repo')!r}, "
        f"max_samples={int(sft_cfg.get('max_samples', 20000))}, "
        f"max_steps={int(args.max_steps) if args.max_steps and args.max_steps > 0 else -1}, "
        f"resume={bool(args.resume)}, "
        f"hf_token=os.environ.get('HF_TOKEN'))",
    ]


def _repo_exists(repo: str | None, token: str | None = None, repo_type: str = "dataset") -> bool:
    if not repo:
        return False
    try:
        from huggingface_hub import HfApi

        return bool(HfApi(token=token).repo_exists(repo, repo_type=repo_type))
    except Exception:
        return False


def build_plan(stage: str, args, root: str = ROOT) -> dict[str, Any]:
    """Return a stage plan with no cross-stage repo/output overlap.

    `args` is the parsed CLI namespace. Tests can pass a SimpleNamespace with
    the same fields; run_kaggle passes the real argparse namespace.
    """
    if getattr(args, "smoke", False):
        stage = "smoke"
    cfg = _load_yaml(os.path.join(root, STAGE_CONFIGS[stage]))
    paths = cfg.get("paths", {})
    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    eval_cfg = cfg.get("eval", {})
    sft_cfg = cfg.get("sft", {})

    data_dir = args.data_dir or paths.get("data", "/kaggle/working/outputs/data")
    base_dir = args.out_dir or paths.get("base", "/kaggle/working/outputs/base")
    sft_dir = args.sft_dir or paths.get("sft", "/kaggle/working/outputs/sft")
    tokenizer_dir = os.path.join(data_dir, "tokenizer")

    data_hf = args.hf_repo or data_cfg.get("hf_repo")
    train_hf = args.hf_repo or train_cfg.get("hf_repo")
    ckpt_hf = getattr(args, "hf_ckpt_repo", None) or getattr(args, "hf_checkpoints", None) or train_cfg.get("hf_ckpt_repo")
    sft_hf = args.sft_repo or sft_cfg.get("hf_repo")

    max_docs = data_cfg.get("max_docs", 2_000_000)
    target_tokens = int(args.target_tokens or data_cfg.get("target_tokens", 2_000_000_000))
    vocab = int(args.tokenizer_vocab or data_cfg.get("vocab_size", 16384))

    # Only resume when the local manifest or the Hub dataset exists; a first
    # clean run must not pass --resume-data/--skip-tokenizer.
    data_hf_token = os.environ.get("HF_TOKEN")
    # Resume only from a Hub dataset that actually exists. A local manifest
    # alone is not enough: if the repo was deleted/recreated, resuming would
    # point at old shards without the current dedup index. A missing repo is a
    # fresh run; _upload() creates it under the same name.
    data_repo_ready = bool(data_hf) and _repo_exists(data_hf, data_hf_token)
    resume_data = bool(args.resume) and data_repo_ready
    data_cmd = _data_cmd(stage, args, cfg, data_dir, resume_data) if stage in ("data", "smoke") else None
    # Training/SFT resume only when a checkpoint/HF repo actually exists; a
    # first production run must not fail because the checkpoint repo is absent.
    train_out = train_cfg.get("output_dir") or os.path.join(base_dir, "ckpt")
    train_resume = bool(args.resume) and (
        os.path.isdir(os.path.join(train_out, "latest"))
        or _repo_exists(ckpt_hf, os.environ.get("HF_TOKEN"), repo_type="model")
    )
    commands: list[list[str]] = []

    if stage == "data":
        commands.append(data_cmd)
    elif stage == "smoke":
        commands.extend([data_cmd, _train_cmd(stage, args, cfg, data_dir, base_dir, train_resume),
                        _eval_cmd(stage, args, cfg, data_dir)])
    elif stage == "train-2b":
        commands.extend([_fetch_cmd(data_hf, data_dir), _train_cmd(stage, args, cfg, data_dir, base_dir, train_resume)])
    elif stage == "sft":
        commands.append(_sft_cmd(stage, args, cfg, sft_dir))
    elif stage == "eval":
        commands.extend([_fetch_cmd(eval_cfg.get("data_repo", data_hf), data_dir),
                        _eval_cmd(stage, args, cfg, data_dir)])
    else:
        raise ValueError(f"unknown stage: {stage}")

    return {
        "stage": stage,
        "mode": str(cfg.get("mode", "cpu" if stage in ("data", "smoke") else "t4")).upper(),
        "commands": commands,
        "config": os.path.join(root, STAGE_CONFIGS[stage]),
        "paths": {"data": data_dir, "base": base_dir, "sft": sft_dir},
        "hf": {
            "data": data_hf,
            "train": train_hf,
            "checkpoints": ckpt_hf,
            "sft": sft_hf,
        },
    }
