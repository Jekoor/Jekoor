#!/usr/bin/env python3
import argparse, os, subprocess, sys, json, yaml, shlex
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def run(cmd, env=None):
    print("+" + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "smoke", "train-2b", "sft", "eval"], default="smoke")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--target-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--tokenizer-vocab", type=int, default=16384)
    ap.add_argument("--out-dir", default="/kaggle/working/jekoor80m")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--hf-checkpoints", default=None)
    ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.stage = "smoke"
        args.target_tokens = 200_000
        args.max_steps = 20
        args.tokenizer_vocab = 16384
    env = os.environ.copy()
    try:
        from jekoor_80m.creds import load_kaggle_hf_token
        load_kaggle_hf_token()
    except Exception as e:
        print("creds loader unavailable:", e, flush=True)
    data_cmd = [sys.executable, "scripts/prepare_data.py",
                "--out-dir", os.path.join(args.out_dir, "data"),
                "--tokenizer-dir", os.path.join(args.out_dir, "tokenizer"),
                "--target-tokens", str(args.target_tokens),
                "--max-docs", "2000000",
                "--seq-len", "2048",
                "--vocab-size", str(args.tokenizer_vocab),
                "--tokenizer-sample-docs", "2000"]
    if args.resume:
        data_cmd += ["--resume-data", "--skip-tokenizer"]
    model_cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/model.yaml")))["model"]
    if args.stage == "smoke":
        cfg = dict(yaml.safe_load(open(os.path.join(ROOT, "configs/train.yaml"))))
        cfg["model"] = dict(vocab_size=args.tokenizer_vocab, d_model=64, n_layers=2, n_heads=4,
                            n_kv_heads=4, ffn_dim=128, seq_len=2048, dropout=0.0,
                            tie_embeddings=True, rope_theta=10000.0, rms_norm_eps=1e-5)
        cfg["train"].update({"max_steps": args.max_steps, "fp16": False, "batch_size": 2, "log_every": 1})
        train_cfg_path = "/tmp/train_smoke.yaml"
        yaml.safe_dump(cfg, open(train_cfg_path, "w"))
    else:
        cfg = dict(yaml.safe_load(open(os.path.join(ROOT, "configs/train.yaml"))))
        cfg["model"] = model_cfg
        cfg["train"]["max_tokens"] = args.target_tokens
        if args.max_steps > 0:
            cfg["train"]["max_steps"] = args.max_steps
        train_cfg_path = "/tmp/train_full.yaml"
        yaml.safe_dump(cfg, open(train_cfg_path, "w"))
    train_cmd = [sys.executable, "-c",
        f"import yaml; from jekoor_80m.train import train; "
        f"train(yaml.safe_load(open('{train_cfg_path}')), "
        f"'{os.path.join(args.out_dir,'data','train')}', '{os.path.join(args.out_dir,'ckpt')}', "
        f"hf_repo={args.hf_repo!r}, hf_ckpt_repo={args.hf_checkpoints!r}, "
        f"max_tokens={args.target_tokens}, resume={args.resume}, "
        f"tokenizer_dir='{os.path.join(args.out_dir,'tokenizer')}')"]
    eval_cmd = [sys.executable, "scripts/evaluate.py",
                "--model", os.path.join(args.out_dir, "ckpt"),
                "--data", os.path.join(args.out_dir, "data", "holdout"),
                "--out", os.path.join(args.out_dir, "eval.json")]
    sft_cmd = [sys.executable, "-c",
        f"import yaml; from jekoor_80m.sft import sft; "
        f"sft(yaml.safe_load(open('{os.path.join(ROOT,'configs/sft.yaml')}')), "
        f"'{os.path.join(args.out_dir,'ckpt')}', '{os.path.join(args.out_dir,'sft')}', "
        f"resume={args.resume})"]
    if args.dry_run:
        print("DATA:", " ".join(data_cmd))
        print("TRAIN:", " ".join(train_cmd))
        print("SFT:", " ".join(sft_cmd))
        print("EVAL:", " ".join(eval_cmd))
        return
    os.makedirs(args.out_dir, exist_ok=True)
    if args.stage in ("data", "train-2b", "smoke"):
        run(data_cmd, env=env)
    if args.stage in ("train-2b", "sft", "smoke"):
        run(train_cmd, env=env)
    if args.stage == "sft" and not args.skip_sft:
        run(sft_cmd, env=env)
    if args.stage == "eval":
        run(eval_cmd, env=env)
    elif not args.skip_eval and args.stage in ("smoke", "train-2b"):
        run(eval_cmd, env=env)
    print("DONE", args.out_dir, flush=True)

if __name__ == "__main__":
    main()
