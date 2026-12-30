import bisect
import glob
import json
import math
import os
import random
import shutil
import time

import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader

from .hf_model import build_model, count_params
from .mixed_sampler import SourceGroup, build_source_groups, WeightedInterleavedSampler


class ShardDataset(torch.utils.data.Dataset):
    def __init__(self, shard_paths, seq_len):
        self.paths = shard_paths
        self.seq_len = seq_len
        self.lengths = []
        for p in shard_paths:
            arr = np.load(p, mmap_mode="r")
            self.lengths.append(int(arr.shape[0]))
        self.total = sum(self.lengths)
        self._bounds = list(np.cumsum([0] + self.lengths))

    def __len__(self):
        return self.total

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.total:
            raise IndexError(idx)
        shard_idx = bisect.bisect_right(self._bounds, idx) - 1
        pos = idx - self._bounds[shard_idx]
        arr = np.load(self.paths[shard_idx], mmap_mode="r")
        row = torch.from_numpy(np.asarray(arr[pos], dtype=np.int64))
        return {"input_ids": row[:-1], "labels": row[1:]}


def get_shards(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "shard_*.npy")))


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def _config_hash(config):
    import hashlib

    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _rng_state():
    state = {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _hf_upload(folder, repo, token=None, allow_patterns=None):
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo, commit_message=f"Jekoor checkpoint {os.path.basename(folder)}", allow_patterns=allow_patterns)


def _download_latest(output_dir, repo, token=None):
    from huggingface_hub import snapshot_download

    if not repo:
        return
    snapshot_download(repo_id=repo, repo_type="model", allow_patterns=["latest/**"], local_dir=output_dir, token=token)


def save_checkpoint(accelerator, model, optimizer, scheduler, step, tokens_seen, loss, out_dir, config, hf_repo=None, hf_ckpt_repo=None, token=None, keep=2):
    if hasattr(accelerator, "is_main_process") and not accelerator.is_main_process:
        return
    ckpt = os.path.join(out_dir, f"checkpoint_{step}")
    accelerator.save_state(ckpt)
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.save_pretrained(ckpt)
    torch.save(_rng_state(), os.path.join(ckpt, "rng_state.pt"))
    progress = {
        "step": step,
        "tokens_seen": tokens_seen,
        "loss": float(loss.detach()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config_hash": _config_hash(config),
        "latest": os.path.abspath(ckpt),
    }
    _write_json(os.path.join(ckpt, "progress.json"), progress)
    _write_json(os.path.join(ckpt, "train_state.json"), {"step": step, "tokens_seen": tokens_seen, "loss": float(loss.detach())})

    latest = os.path.join(out_dir, "latest")
    if os.path.isdir(latest):
        shutil.rmtree(latest)
    os.replace(ckpt, latest)
    dirs = sorted([d for d in glob.glob(os.path.join(out_dir, "checkpoint_*")) if os.path.isdir(d)],
                  key=lambda p: int(os.path.basename(p).split("_")[-1]))
    for old in dirs[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    if hf_ckpt_repo:
        try:
            _hf_upload(latest, hf_ckpt_repo, token)
        except Exception as e:
            print("HF checkpoint upload failed:", e, flush=True)
    return latest


def _load_model_weights(model, ckpt_dir):
    from safetensors.torch import load_file

    path = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.exists(path):
        state = load_file(path)
        unwrapped = model
        if hasattr(unwrapped, "module"):
            unwrapped = unwrapped.module
        unwrapped.load_state_dict(state, strict=False)
        return
    raise FileNotFoundError(f"no model.safetensors in {ckpt_dir}")


def train(config, data_dir, output_dir, hf_repo=None, hf_ckpt_repo=None, max_tokens=None, resume=True, tokenizer_dir=None, hf_token=None):
    cfg = config.get("train", {})
    mc = config["model"]
    tokenizer_dir = tokenizer_dir or os.path.join(os.path.dirname(os.path.dirname(data_dir)), "tokenizer")
    from .tokenizer import load_fast_tokenizer, vocab_size

    tok = load_fast_tokenizer(tokenizer_dir)
    _vocab = vocab_size(tok)
    grad_accum = int(cfg.get("grad_accum", 1))
    batch_size = int(cfg.get("batch_size", 4))
    seq_len = int(mc["seq_len"])
    accelerator = Accelerator(
        mixed_precision="fp16" if cfg.get("fp16", True) and torch.cuda.is_available() else "no",
        gradient_accumulation_steps=grad_accum,
    )
    # Determine the resume offset before preparing so model/optimizer/scheduler/
    # dataloader can be prepared exactly once. Loading state before the scheduler
    # exists (or preparing twice) breaks accelerator.load_state().
    start_step, start_tokens = 0, 0
    latest = os.path.join(output_dir, "latest")
    if resume:
        if os.path.isdir(latest):
            try:
                st = json.load(open(os.path.join(latest, "progress.json")))
                start_step = int(st["step"])
                start_tokens = int(st["tokens_seen"])
            except Exception as e:
                raise RuntimeError(f"cannot read local checkpoint progress at {latest}: {e}") from e
        elif hf_ckpt_repo:
            try:
                _download_latest(output_dir, hf_ckpt_repo, hf_token)
            except Exception as e:
                print(f"no HF checkpoint in {hf_ckpt_repo} ({e}); starting fresh", flush=True)
            if os.path.isdir(latest):
                try:
                    st = json.load(open(os.path.join(latest, "progress.json")))
                    start_step = int(st["step"])
                    start_tokens = int(st["tokens_seen"])
                except Exception as e:
                    raise RuntimeError(f"cannot read HF checkpoint progress at {latest}: {e}") from e
            else:
                print(
                    f"no local/HF checkpoint at {latest}; starting fresh "
                    "(existing data shards are kept)",
                    flush=True,
                )
                start_step, start_tokens = 0, 0
        else:
            raise RuntimeError("resume=True but no local or HF checkpoint is available")

    model = build_model(mc, _vocab)
    print("HF model params:", count_params(model), flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("lr", 3e-4)),
        betas=tuple(cfg.get("betas", [0.9, 0.95])),
        weight_decay=float(cfg.get("weight_decay", 0.1)),
    )
    shards = get_shards(data_dir)
    if not shards:
        raise RuntimeError(f"no shards in {data_dir}")
    ds = ShardDataset(shards, seq_len)
    start_offset = start_step * batch_size * grad_accum
    if start_offset >= ds.total:
        raise RuntimeError(
            f"resume offset {start_offset} >= dataset size {ds.total}; "
            "cannot continue without more data or a larger max_steps budget"
        )
    manifest_path = os.path.join(data_dir, "manifest.json")
    manifest = {}
    if os.path.exists(manifest_path):
        try:
            manifest = json.load(open(manifest_path, encoding="utf-8"))
        except Exception as e:
            raise RuntimeError(f"cannot read data manifest {manifest_path}: {e}") from e
    groups = build_source_groups(manifest, data_dir, seq_len)
    if not groups or sum(g.count for g in groups) != ds.total:
        print("data: no source-tagged contiguous shards; using sequential order", flush=True)
        groups = [SourceGroup("__mixed__", 0, ds.total, 1.0)]
    sampler = WeightedInterleavedSampler(groups, start=start_offset, seed=int(cfg.get("data_seed", 42)))
    dl = DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=False)

    tokens_per_step = max(1, batch_size * grad_accum * seq_len * accelerator.num_processes)
    limit = int(max_tokens or cfg.get("max_tokens") or 0)
    max_steps = int(cfg.get("max_steps") or 0)
    if max_steps > 0:
        total_steps = start_step + max_steps
    elif limit:
        total_steps = max(1, int(math.ceil(limit / tokens_per_step)))
    else:
        total_steps = max(1, int(math.ceil(ds.total / max(1, batch_size * grad_accum))))
    warmup = max(1, int(cfg.get("warmup_tokens", 0) / tokens_per_step or 0.02 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        if total_steps <= warmup:
            return 1.0
        p = (step - warmup) / max(1, total_steps - warmup)
        r = float(cfg.get("min_lr_ratio", 0.1))
        return r + (1 - r) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # One prepare for every object that load_state/accumulate expects.
    model, optimizer, sched, dl = accelerator.prepare(model, optimizer, sched, dl)

    if resume and os.path.isdir(latest):
        try:
            accelerator.load_state(latest)
            _load_model_weights(model, latest)
            _set_rng_state(torch.load(os.path.join(latest, "rng_state.pt"), map_location="cpu", weights_only=False))
            accelerator.print("resumed:", start_step, start_tokens, flush=True)
        except Exception as e:
            raise RuntimeError(f"resume failed from {latest}: {e}") from e
    accelerator.print("shards:", len(shards), "samples:", ds.total, "start_step:", start_step, flush=True)

    step = start_step
    tokens_seen = start_tokens
    t0 = time.time()
    last_save = time.time()
    last_save_tokens = start_tokens
    loss = torch.tensor(0.0)
    save_every_steps = int(cfg.get("save_every_steps", 1000))
    save_every_seconds = int(cfg.get("save_every_seconds", 1800))
    token_save_threshold = int(cfg.get("token_save_threshold", cfg.get("save_every_tokens", 500_000_000)))
    stop = False
    while not stop:
        for batch in dl:
            input_ids = batch["input_ids"].contiguous()
            labels = batch["labels"].contiguous()
            with accelerator.accumulate(model):
                outputs = model(input_ids=input_ids, labels=labels)
                loss = outputs.loss
                accelerator.backward(loss)
                accelerator.clip_grad_norm_(model.parameters(), float(cfg.get("grad_clip", 1.0)))
                if accelerator.sync_gradients:
                    optimizer.step()
                    sched.step()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
            tokens_seen += int(input_ids.numel())
            if accelerator.sync_gradients:
                if step % int(cfg.get("log_every", 20)) == 0:
                    accelerator.print(
                        f"step {step} loss {float(loss.detach()):.4f} tokens {tokens_seen} "
                        f"lr {sched.get_last_lr()[0]:.2e} t={time.time()-t0:.0f}s",
                        flush=True,
                    )
                should_save = (
                    step % save_every_steps == 0
                    or (time.time() - last_save >= save_every_seconds)
                    or (tokens_seen - last_save_tokens >= token_save_threshold)
                )
                if should_save:
                    accelerator.wait_for_everyone()
                    save_checkpoint(accelerator, model, optimizer, sched, step, tokens_seen, loss, output_dir, config,
                                    hf_repo=hf_repo, hf_ckpt_repo=hf_ckpt_repo, token=hf_token)
                    accelerator.wait_for_everyone()
                    last_save = time.time()
                    last_save_tokens = tokens_seen
                if limit and tokens_seen >= limit:
                    stop = True
                    break
                if max_steps > 0 and step >= start_step + max_steps:
                    stop = True
                    break
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_state = os.path.join(output_dir, "final_state")
        accelerator.save_state(final_state)
        unwrapped = accelerator.unwrap_model(model)
        unwrapped.save_pretrained(output_dir)
        tok.save_pretrained(output_dir)
        progress = {
            "step": step,
            "tokens_seen": tokens_seen,
            "loss": float(loss.detach()),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config_hash": _config_hash(config),
            "status": "done",
        }
        _write_json(os.path.join(output_dir, "progress.json"), progress)
        if hf_repo:
            try:
                _hf_upload(output_dir, hf_repo, hf_token, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
            except Exception as e:
                raise RuntimeError(f"HF final upload to {hf_repo} failed: {e}") from e
        if hf_ckpt_repo:
            try:
                _hf_upload(final_state, hf_ckpt_repo, hf_token)
            except Exception as e:
                raise RuntimeError(f"HF final checkpoint upload to {hf_ckpt_repo} failed: {e}") from e
    accelerator.wait_for_everyone()
    accelerator.print("done steps", step, "tokens", tokens_seen, "loss", float(loss.detach()), flush=True)
