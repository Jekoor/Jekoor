import os, math, time, json, glob, shutil, hashlib, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from accelerate import Accelerator
from .hf_model import build_model, count_params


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
                row = torch.from_numpy(np.asarray(arr[pos], dtype=np.int64))
                return {"input_ids": row[:-1], "labels": row[1:]}
            pos -= n
        arr = np.load(self.paths[0], mmap_mode="r")
        row = torch.from_numpy(np.asarray(arr[0], dtype=np.int64))
        return {"input_ids": row[:-1], "labels": row[1:]}


class RangeSampler(Sampler):
    """Deterministic sample order so resume can skip exactly the consumed batches."""
    def __init__(self, n, start=0):
        self.n, self.start = n, max(0, start)
    def __iter__(self):
        return iter(range(self.start, self.n))
    def __len__(self):
        return max(0, self.n - self.start)


def get_shards(data_dir):
    return sorted(glob.glob(os.path.join(data_dir, "shard_*.npy")))


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def _config_hash(config):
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
    ckpt = os.path.join(out_dir, f"checkpoint_{step}")
    accelerator.save_state(ckpt)
    torch.save(_rng_state(), os.path.join(ckpt, "rng_state.pt"))
    progress = {
        "step": step, "tokens_seen": tokens_seen, "loss": float(loss.detach()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config_hash": _config_hash(config),
        "latest": os.path.abspath(ckpt),
    }
    _write_json(os.path.join(ckpt, "progress.json"), progress)
    _write_json(os.path.join(ckpt, "train_state.json"), {"step": step, "tokens_seen": tokens_seen, "loss": float(loss.detach())})
    # keep a rolling "latest" symlink-like directory
    latest = os.path.join(out_dir, "latest")
    if os.path.isdir(latest):
        shutil.rmtree(latest)
    os.replace(ckpt, latest)
    # prune old checkpoint dirs, keep latest + up to keep
    dirs = sorted([d for d in glob.glob(os.path.join(out_dir, "checkpoint_*")) if os.path.isdir(d)], key=lambda p: int(os.path.basename(p).split("_")[-1]))
    for old in dirs[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    if hf_ckpt_repo:
        try:
            _hf_upload(latest, hf_ckpt_repo, token)
        except Exception as e:
            print("HF checkpoint upload failed:", e, flush=True)
    return latest


def train(config, data_dir, output_dir, hf_repo=None, hf_ckpt_repo=None, max_tokens=None, resume=True, tokenizer_dir=None, hf_token=None):
    cfg = config.get("train", {})
    mc = config["model"]
    tokenizer_dir = tokenizer_dir or os.path.join(os.path.dirname(os.path.dirname(data_dir)), "tokenizer")
    from .tokenizer import load_fast_tokenizer, vocab_size
    tok = load_fast_tokenizer(tokenizer_dir)
    _vocab = vocab_size(tok)
    accelerator = Accelerator(mixed_precision="fp16" if cfg.get("fp16", True) and torch.cuda.is_available() else "no")
    shards = get_shards(data_dir)
    if not shards:
        raise RuntimeError(f"no shards in {data_dir}")
    ds = ShardDataset(shards, int(mc["seq_len"]))
    batch_size = int(cfg.get("batch_size", 4))
    latest = os.path.join(output_dir, "latest")
    start_step, start_tokens = 0, 0
    if resume and os.path.isdir(latest):
        try:
            accelerator.load_state(latest)
            st = json.load(open(os.path.join(latest, "progress.json")))
            start_step = int(st["step"])
            start_tokens = int(st["tokens_seen"])
            _set_rng_state(torch.load(os.path.join(latest, "rng_state.pt"), map_location="cpu", weights_only=False))
            accelerator.print("resumed local latest:", start_step, start_tokens, flush=True)
        except Exception as e:
            accelerator.print("local resume failed:", e, flush=True)
            start_step, start_tokens = 0, 0
    elif resume and hf_ckpt_repo:
        try:
            _download_latest(output_dir, hf_ckpt_repo, hf_token)
            accelerator.load_state(latest)
            st = json.load(open(os.path.join(latest, "progress.json")))
            start_step, start_tokens = int(st["step"]), int(st["tokens_seen"])
            _set_rng_state(torch.load(os.path.join(latest, "rng_state.pt"), map_location="cpu", weights_only=False))
            accelerator.print("resumed from HF:", start_step, start_tokens, flush=True)
        except Exception as e:
            accelerator.print("HF resume failed, starting fresh:", e, flush=True)
            start_step, start_tokens = 0, 0
    dl = DataLoader(ds, batch_size=batch_size, sampler=RangeSampler(ds.total, start_step * batch_size),
                    num_workers=0, drop_last=True)
    model = build_model(mc, _vocab)
    print("HF model params:", count_params(model), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 3e-4)),
                                 betas=tuple(cfg.get("betas", [0.9, 0.95])), weight_decay=float(cfg.get("weight_decay", 0.1)))
    model, optimizer, dl = accelerator.prepare(model, optimizer, dl)
    total_samples = ds.total
    total_steps = max(1, int(math.ceil(total_samples / batch_size)))
    if cfg.get("max_steps"):
        total_steps = start_step + int(cfg["max_steps"])
    warmup = max(1, int(total_steps * 0.02))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        if total_steps <= warmup:
            return 1.0
        p = (step - warmup) / max(1, total_steps - warmup)
        r = float(cfg.get("min_lr_ratio", 0.1))
        return r + (1 - r) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    model, optimizer, sched = accelerator.prepare(model, optimizer, sched)
    accelerator.print("shards:", len(shards), "samples:", total_samples, "start_step:", start_step, flush=True)

    limit = int(max_tokens or cfg.get("max_tokens") or 0)
    step = start_step
    tokens_seen = start_tokens
    t0 = time.time()
    last_save = time.time()
    last_save_tokens = start_tokens
    loss = torch.tensor(0.0)
    save_every_steps = int(cfg.get("save_every_steps", 1000))
    save_every_seconds = int(cfg.get("save_every_seconds", 1800))
    token_save_threshold = int(cfg.get("token_save_threshold", 500_000_000))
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
                optimizer.step()
                sched.step()
                optimizer.zero_grad(set_to_none=True)
            tokens_seen += int(input_ids.numel())
            step += 1
            if step % int(cfg.get("log_every", 20)) == 0:
                accelerator.print(f"step {step} loss {float(loss.detach()):.4f} tokens {tokens_seen} lr {sched.get_last_lr()[0]:.2e} t={time.time()-t0:.0f}s", flush=True)
            should_save = (step % save_every_steps == 0) or (
                (time.time() - last_save >= save_every_seconds) and (tokens_seen - last_save_tokens >= token_save_threshold)
            )
            if should_save:
                save_checkpoint(accelerator, model, optimizer, sched, step, tokens_seen, loss, output_dir, config,
                                hf_repo=hf_repo, hf_ckpt_repo=hf_ckpt_repo, token=hf_token)
                last_save = time.time()
                last_save_tokens = tokens_seen
            if limit and tokens_seen >= limit:
                stop = True
                break
            if cfg.get("max_steps") and step >= start_step + int(cfg["max_steps"]):
                stop = True
                break
    final_state = os.path.join(output_dir, "final_state")
    accelerator.save_state(final_state)
    unwrapped = accelerator.unwrap_model(model)
    unwrapped.save_pretrained(output_dir)
    tok.save_pretrained(output_dir)
    progress = {"step": step, "tokens_seen": tokens_seen, "loss": float(loss.detach()),
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "config_hash": _config_hash(config), "status": "done"}
    _write_json(os.path.join(output_dir, "progress.json"), progress)
    if hf_repo:
        try:
            _hf_upload(output_dir, hf_repo, hf_token, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"])
        except Exception as e:
            print("HF final upload failed:", e, flush=True)
    if hf_ckpt_repo:
        try:
            _hf_upload(os.path.join(output_dir, "final_state"), hf_ckpt_repo, hf_token)
        except Exception as e:
            print("HF final checkpoint upload failed:", e, flush=True)
    accelerator.print("done steps", step, "tokens", tokens_seen, "loss", float(loss.detach()), flush=True)
