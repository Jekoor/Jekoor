import math

import numpy as np
import torch


@torch.no_grad()
def evaluate_bpb(model, shards, tokenizer=None, max_batches=50):
    model.eval()
    device = next(model.parameters()).device
    total_nll = 0.0
    total_bytes = 0
    for path in shards[:max_batches]:
        arr = np.load(path, mmap_mode="r")
        for row in arr[:max_batches]:
            chunk = torch.from_numpy(np.asarray(row, dtype=np.int64)).to(device).unsqueeze(0)
            if chunk.shape[1] < 2:
                continue
            out = model(input_ids=chunk, labels=chunk)
            # HF causal LM predicts tokens 1..N-1 (one shifted target).
            n = chunk.shape[1] - 1
            if n <= 0:
                continue
            total_nll += float(out.loss) * n
            text = tokenizer.decode(row.tolist(), skip_special_tokens=True) if tokenizer is not None else ""
            total_bytes += max(1, len(text.encode("utf-8")))
    # bits per byte
    return (total_nll / math.log(2)) / max(1, total_bytes)


@torch.no_grad()
def cloze_accuracy(model, shards, n=200):
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    total = 0
    for path in shards[:10]:
        arr = np.load(path, mmap_mode="r")
        for row in arr[:2000]:
            chunk = torch.from_numpy(np.asarray(row, dtype=np.int64)).to(device).unsqueeze(0)
            if chunk.shape[1] <= 20:
                continue
            for _ in range(5):
                pos = int(torch.randint(10, chunk.shape[1] - 10, (1,)))
                inp = chunk.clone()
                tgt = int(chunk[0, pos])
                inp[0, pos] = 0
                logits = model(input_ids=inp).logits
                pred = int(logits[0, pos - 1].argmax())
                correct += int(pred == tgt)
                total += 1
            if total >= n:
                return correct / max(1, total)
    return correct / max(1, total)


def generation_samples(model, tokenizer, prompts, max_new_tokens=64):
    model.eval()
    out = []
    device = next(model.parameters()).device
    for p in prompts:
        ids = tokenizer.encode(p, add_special_tokens=False)[:512]
        x = torch.tensor([ids], device=device)
        y = model.generate(x, max_new_tokens=max_new_tokens, do_sample=False)
        out.append({"prompt": p, "text": tokenizer.decode(y[0].tolist(), skip_special_tokens=True)})
    return out