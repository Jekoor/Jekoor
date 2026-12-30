import os, math, time, json, glob, argparse
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from .model import LM

class ShardDataset(Dataset):
    def __init__(self, shard_paths, seq_len):
        self.paths = shard_paths
        self.seq_len = seq_len
        self.lengths = []
        for p in shard_paths:
            arr = np.load(p, mmap_mode="r")
            self.lengths.append(arr.shape[0])
        self.total = sum(self.lengths)
    def __len__(self):
        return self.total
    def __getitem__(self, idx):
        pos = idx
        for i, n in enumerate(self.lengths):
            if pos < n:
                arr = np.load(self.paths[i], mmap_mode="r")
                return torch.from_numpy(np.asarray(arr[pos], dtype=np.int64))
            pos -= n
        arr = np.load(self.paths[0], mmap_mode="r")
        return torch.from_numpy(np.asarray(arr[0], dtype=np.int64))

def get_shards(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "shard_*.npy")))

def build_model(config):
    m = config["model"]
    return LM(vocab_size=int(m["vocab_size"]), d_model=int(m["d_model"]), n_layers=int(m["n_layers"]),
              n_heads=int(m["n_heads"]), ffn_dim=int(m["ffn_dim"]), seq_len=int(m["seq_len"]),
              dropout=float(m.get("dropout", 0.0)), tie_embeddings=bool(m.get("tie_embeddings", True)))

def save_checkpoint(accelerator, model, optimizer, scheduler, step, tokens_seen, loss, out_dir, hf_repo=None):
    ckpt = os.path.join(out_dir, f"checkpoint_{step}")
    accelerator.save_state(ckpt)
    with open(os.path.join(ckpt, "train_state.json"), "w") as f:
        json.dump({"step": step, "tokens_seen": tokens_seen, "loss": loss}, f, indent=2)
    if hf_repo:
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            api.create_repo(hf_repo, repo_type="model", exist_ok=True)
            api.upload_folder(folder_path=ckpt, repo_id=hf_repo, commit_message=f"checkpoint step {step} tokens {tokens_seen}")
        except Exception as e:
            print("HF checkpoint upload failed:", e, flush=True)

def train(config, data_dir, output_dir, hf_repo=None, max_tokens=None, resume=True):
    cfg = config.get("train", {})
    accelerator = Accelerator(mixed_precision="fp16" if cfg.get("fp16", True) and torch.cuda.is_available() else "no")
    seq_len = int(config["model"]["seq_len"])
    shards = get_shards(data_dir)
    if not shards:
        raise RuntimeError(f"no shards in {data_dir}")
    ds = ShardDataset(shards, seq_len)
    dl = DataLoader(ds, batch_size=int(cfg.get("batch_size", 4)), shuffle=True, num_workers=0, drop_last=True)
    model = build_model(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 3e-4)),
                                 betas=tuple(cfg.get("betas", [0.9, 0.95])), weight_decay=float(cfg.get("weight_decay", 0.1)))
    model, optimizer, dl = accelerator.prepare(model, optimizer, dl)
    total_steps = max(1, len(dl) * int(cfg.get("max_steps", 0) or 1))
    warmup = max(1, int(total_steps * 0.02))
    def lr_lambda(step):
        if step < warmup: return (step + 1) / warmup
        if total_steps <= warmup: return 1.0
        p = (step - warmup) / max(1, total_steps - warmup)
        r = float(cfg.get("min_lr_ratio", 0.1))
        return r + (1 - r) * 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    model, optimizer, sched = accelerator.prepare(model, optimizer, sched)
    accelerator.print("model params:", model.num_params(), flush=True)
    accelerator.print("shards:", len(shards), "batches:", len(dl), flush=True)

    start_step = 0; start_tokens = 0
    if resume and os.path.isdir(os.path.join(output_dir, "latest")):
        try:
            accelerator.load_state(os.path.join(output_dir, "latest"))
            with open(os.path.join(output_dir, "latest", "train_state.json")) as f:
                st = json.load(f)
            start_step = int(st.get("step", 0)); start_tokens = int(st.get("tokens_seen", 0))
            accelerator.print("resumed from", start_step, start_tokens, flush=True)
        except Exception as e:
            accelerator.print("resume failed, starting fresh:", e, flush=True)
            start_step = 0; start_tokens = 0

    limit = int(max_tokens or cfg.get("max_tokens") or 0)
    step = start_step; tokens_seen = start_tokens; t0 = time.time(); last_save = time.time(); last_save_tokens = start_tokens
    loss = torch.tensor(0.0)
    while True:
        for batch in dl:
            input_ids = batch[:, :-1].contiguous(); labels = batch[:, 1:].contiguous()
            with accelerator.accumulate(model):
                logits, loss = model(input_ids, labels)
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip", 1.0)))
                optimizer.step(); sched.step(); optimizer.zero_grad(set_to_none=True)
            tokens_seen += int(input_ids.numel()); step += 1
            if step % int(cfg.get("log_every", 20)) == 0:
                accelerator.print(f"step {step} loss {float(loss.detach()):.4f} tokens {tokens_seen} lr {sched.get_last_lr()[0]:.2e} t={time.time()-t0:.0f}s", flush=True)
            if (step % int(cfg.get("save_every_steps", 1000)) == 0 or
                (time.time() - last_save >= int(cfg.get("save_every_seconds", 1800)) and tokens_seen - last_save_tokens >= 200_000_000)):
                save_checkpoint(accelerator, model, optimizer, sched, step, tokens_seen, float(loss.detach()), output_dir, hf_repo)
                # update latest symlink-ish
                os.replace(os.path.join(output_dir, f"checkpoint_{step}"), os.path.join(output_dir, "latest")) if os.path.isdir(os.path.join(output_dir, f"checkpoint_{step}")) else None
                last_save = time.time(); last_save_tokens = tokens_seen
            if limit and tokens_seen >= limit:
                break
            if cfg.get("max_steps") and step >= start_step + int(cfg["max_steps"]):
                break
        if (limit and tokens_seen >= limit) or (cfg.get("max_steps") and step >= start_step + int(cfg["max_steps"])):
            break
    save_checkpoint(accelerator, model, optimizer, sched, step, tokens_seen, float(loss.detach()), output_dir, hf_repo)
    final_state = os.path.join(output_dir, "final_state")
    accelerator.save_state(final_state)
    try:
        import shutil, glob as _glob
        for f in ["tokenizer.json", "vocab.json"]:
            src = os.path.join(os.path.dirname(data_dir), "..", "tokenizer", f)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(output_dir, f))
    except Exception:
        pass
    try:
        unwrapped = accelerator.unwrap_model(model)
        from safetensors.torch import save_model
        save_model(unwrapped, os.path.join(output_dir, "model.safetensors"))
    except Exception as e:
        accelerator.print("model.safetensors save failed:", e, flush=True)
    accelerator.print("done steps", step, "tokens", tokens_seen, "loss", float(loss.detach()), flush=True)
