#!/usr/bin/env python3
import argparse, os, subprocess, sys, json, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def run(cmd, env=None):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--target-tokens", type=int, default=2_000_000_000)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--tokenizer-vocab", type=int, default=16384)
    ap.add_argument("--out-dir", default="/kaggle/working/jekoor80m")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    env = os.environ.copy()
    if args.smoke:
        args.target_tokens = 200_000
        args.max_steps = 20
        args.tokenizer_vocab = 16384
    # 1) data
    run([sys.executable, "scripts/prepare_data.py",
         "--out-dir", os.path.join(args.out_dir, "data"),
         "--tokenizer-dir", os.path.join(args.out_dir, "tokenizer"),
         "--target-tokens", str(args.target_tokens),
         "--max-docs", "2000000",
         "--seq-len", "2048",
         "--vocab-size", str(args.tokenizer_vocab),
         "--tokenizer-sample-docs", "2000"], env=env)
    # 2) train
    model_cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/model.yaml")))["model"]
    if args.smoke:
        cfg = dict(yaml.safe_load(open(os.path.join(ROOT, "configs/train.yaml"))))
        cfg["model"] = dict(vocab_size=args.tokenizer_vocab, d_model=64, n_layers=2, n_heads=4, n_kv_heads=4, ffn_dim=128, seq_len=2048, dropout=0.0, tie_embeddings=True, rope_theta=10000.0, rms_norm_eps=1e-5)
        cfg["train"].update({"max_steps": args.max_steps, "fp16": False, "batch_size": 2, "log_every": 1})
        yaml.safe_dump(cfg, open("/tmp/train_smoke.yaml", "w"))
        train_cfg_path = "/tmp/train_smoke.yaml"
    else:
        cfg = dict(yaml.safe_load(open(os.path.join(ROOT, "configs/train.yaml"))))
        cfg["model"] = model_cfg
        cfg["train"]["max_tokens"] = args.target_tokens
        if args.max_steps > 0:
            cfg["train"]["max_steps"] = args.max_steps
        yaml.safe_dump(cfg, open("/tmp/train_full.yaml", "w"))
        train_cfg_path = "/tmp/train_full.yaml"
    run([sys.executable, "-c", f"import yaml; from jekoor_80m.train import train; train(yaml.safe_load(open('{train_cfg_path}')), '{os.path.join(args.out_dir,'data','train')}', '{os.path.join(args.out_dir,'ckpt')}', hf_repo=None, max_tokens={args.target_tokens}, tokenizer_dir='{os.path.join(args.out_dir,'tokenizer')}')"], env=env)
    # 3) SFT
    if not args.skip_sft and not args.smoke:
        run([sys.executable, "-c", f"import yaml; from jekoor_80m.sft import sft; sft(yaml.safe_load(open('{os.path.join(ROOT,'configs/sft.yaml')}')), '{os.path.join(args.out_dir,'ckpt')}', '{os.path.join(args.out_dir,'sft')}')"], env=env)
    # 4) eval
    if not args.skip_eval:
        run([sys.executable, "scripts/evaluate.py", "--model", os.path.join(args.out_dir, "ckpt"), "--data", os.path.join(args.out_dir, "data", "holdout"), "--out", os.path.join(args.out_dir, "eval.json")], env=env)
    print("DONE", args.out_dir, flush=True)

if __name__ == "__main__":
    main()
