import os, json, torch, numpy as np
from .model import LM
from .tokenizer import load_tokenizer
from .train import get_shards

@torch.no_grad()
def evaluate_bpb(model, shards, seq_len=2048, max_batches=50):
    model.eval(); device = next(model.parameters()).device
    total_nll = 0.0; total_tokens = 0
    for path in shards[:max_batches]:
        arr = np.load(path, mmap_mode="r")
        for row in arr[:max_batches]:
            chunk = torch.from_numpy(np.asarray(row, dtype=np.int64)).to(device).unsqueeze(0)
            if len(chunk[0]) < 2: continue
            logits, loss = model(chunk[:, :-1], chunk[:, 1:])
            n = chunk.shape[1] - 1
            total_nll += float(loss) * n
            total_tokens += n
    return total_nll / max(1, total_tokens)

@torch.no_grad()
def cloze_accuracy(model, shards, seq_len=2048, n=200):
    model.eval(); device = next(model.parameters()).device
    correct = 0; total = 0
    for path in shards[:10]:
        arr = np.load(path, mmap_mode="r")
        for row in arr[:2000]:
            chunk = torch.from_numpy(np.asarray(row, dtype=np.int64)).to(device).unsqueeze(0)
            if len(chunk) < 20: continue
            for _ in range(5):
                pos = int(torch.randint(10, len(chunk)-10, (1,)))
                inp = chunk.clone(); tgt = int(chunk[pos]); inp[pos] = 0
                logits, _ = model(inp[:-1])
                pred = int(logits[0, pos-1].argmax())
                correct += int(pred == tgt); total += 1
            if total >= n: return correct / max(1, total)
    return correct / max(1, total)

def generation_samples(model, tokenizer, prompts, max_new_tokens=64):
    model.eval(); out = []
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=False).ids[:512]
        x = torch.tensor([ids], device=next(model.parameters()).device)
        y = model.generate(x, max_new_tokens=max_new_tokens, greedy=True)
        out.append({"prompt": p, "text": tokenizer.decode(y[0].tolist(), skip_special_tokens=True)})
    return out
