import os, json, torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from .model import LM

class SFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_len=1024):
        self.rows = rows; self.tok = tokenizer; self.max_len = max_len
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows[idx]
        prompt = (r.get("instruction") or "") + "\n" + (r.get("input") or "") + "\n\nJawaban:"
        answer = (r.get("output") or "") + "<eos>"
        p = self.tok.encode(prompt, add_special_tokens=False).ids
        a = self.tok.encode(answer, add_special_tokens=False).ids
        ids = (p + a)[:self.max_len]
        labels = [-100] * min(len(p), len(ids)) + ids[len(p):]
        return torch.tensor(ids), torch.tensor(labels[:len(ids)])

def load_sft_rows(max_samples=2000):
    from datasets import load_dataset
    rows = []
    try:
        ds = load_dataset("indonlp/cendol_collection_v1", split="train", streaming=True)
        for r in ds:
            rows.append({"instruction": r.get("instruction") or r.get("input") or "", "input": r.get("input") or "", "output": r.get("output") or ""})
            if len(rows) >= max_samples: break
    except Exception as e:
        print("Cendol load failed:", e, flush=True)
    if not rows:
        rows = [{"instruction": "Jelaskan siapa presiden pertama Indonesia.", "input": "", "output": "Soekarno adalah presiden pertama Indonesia."},
                {"instruction": "Apa ibu kota Indonesia?", "input": "", "output": "Jakarta adalah ibu kota Indonesia."}]
    return rows[:max_samples]

def load_base_state(model, base_model):
    try:
        from safetensors.torch import load_file
        path = None
        if os.path.isdir(base_model) and os.path.exists(os.path.join(base_model, "model.safetensors")):
            path = os.path.join(base_model, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(base_model, "model.safetensors")
        state = load_file(path)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print("loaded base weights from", base_model, "missing", len(missing), "unexpected", len(unexpected), flush=True)
    except Exception as e:
        print("base weights not loaded (will train from current init):", e, flush=True)
    return model

def sft(config, base_model, output_dir, hf_repo=None, max_samples=2000, max_steps=-1):
    cfg = config.get("sft", {})
    tok = AutoTokenizer.from_pretrained(base_model, use_fast=False)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    rows = load_sft_rows(max_samples)
    ds = SFTDataset(rows, tok, int(cfg.get("max_seq_len", 1024)))
    dl = DataLoader(ds, batch_size=int(cfg.get("batch_size", 2)), shuffle=True, num_workers=0)
    model = LM(vocab_size=tok.get_vocab_size(), d_model=768, n_layers=12, n_heads=12, ffn_dim=1792, seq_len=int(cfg.get("max_seq_len", 1024)))
    load_base_state(model, base_model)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 5e-5)))
    device = next(model.parameters()).device
    step = 0
    for batch in dl:
        ids, labels = batch
        ids = ids.to(device); labels = labels.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits, loss = model(ids, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 10 == 0:
            print("sft step", step, "loss", float(loss.detach()), flush=True)
        if max_steps > 0 and step >= max_steps:
            break
    os.makedirs(output_dir, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": {"vocab_size": tok.get_vocab_size(), "d_model": 768, "n_layers": 12, "n_heads": 12, "ffn_dim": 1792, "seq_len": int(cfg.get("max_seq_len", 1024))}}, os.path.join(output_dir, "model.pt"))
    tok.save_pretrained(output_dir)
    print("SFT done steps", step, flush=True)
