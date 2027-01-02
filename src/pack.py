import json
import os
import time
import glob
import numpy as np
from tokenizers import Tokenizer
from typing import Iterable

class TokenPacker:
    def __init__(self, tokenizer_path: str, seq_len: int, out_dir: str, dtype=np.uint16, manifest_path: str = None, resume: bool = False, flush_every_tokens: int = None):
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.seq_len = seq_len
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.dtype = dtype
        self.buf = []
        self.n_tokens = 0
        self.shard_idx = 0
        self.shard_tokens = 0
        self.paths = []
        self.manifest_path = manifest_path
        self.current_source = None
        # Auto-flush granularity. Small shards mean thousands of tiny files,
        # and per-file HTTP overhead makes HF upload/restore crawl (observed:
        # restore of 2.4k shards hung a Kaggle session for >1h). Default
        # ~10M tokens/shard (~20MB) keeps transfers chunky; buffered tail
        # still flushes on source change / boundary / finish.
        self.flush_every_tokens = flush_every_tokens if flush_every_tokens is not None else 10_000_000
        if resume and manifest_path and os.path.exists(manifest_path):
            last = None
            total = 0
            with open(manifest_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        last = rec
                        total += int(rec.get("tokens", 0))
                    except Exception:
                        pass
            if last:
                self.shard_idx = int(last.get("shard_idx", 0)) + 1
                self.n_tokens = total
                self.paths = sorted(glob.glob(os.path.join(out_dir, "shard_*.npy")))

    def _flush(self, final=False):
        if not self.buf:
            return
        full = np.asarray(self.buf, dtype=self.dtype)
        # pad/truncate to whole sequences
        n = (len(full) // self.seq_len) * self.seq_len
        if n == 0:
            return
        remainder = full[n:]
        arr = full[:n].reshape(-1, self.seq_len)
        path = os.path.join(self.out_dir, f"shard_{self.shard_idx:05d}.npy")
        np.save(path, arr)
        self.paths.append(path)
        # n_tokens already includes every token added, including this flush;
        # incrementing here would double-count.
        if self.manifest_path:
            rec = {"shard_idx": self.shard_idx, "path": path, "tokens": n,
                   "seq_len": self.seq_len, "dtype": str(np.dtype(self.dtype)),
                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            if self.current_source is not None:
                rec["source"] = self.current_source
            with open(self.manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        self.shard_tokens += n
        self.shard_idx += 1
        self.buf = remainder.tolist()

    def set_source(self, source: str | None):
        """Flush any buffered tokens under the previous source tag."""
        if source == self.current_source:
            return
        if self.buf:
            self._flush()
        self.current_source = source

    def flush(self):
        self._flush()

    def add(self, text: str):
        ids = self.tok.encode(text).ids
        if not ids:
            return 0
        eos_id = self.tok.token_to_id("<eos>")
        # TemplateProcessing already appends <eos>; append only when the
        # tokenizer does not (avoids <eos><eos> while staying compatible).
        n = len(ids)
        if eos_id is not None and ids[-1] != eos_id:
            ids.append(eos_id)
            n += 1
        self.buf.extend(ids)
        self.n_tokens += n
        if len(self.buf) >= self.flush_every_tokens:
            self._flush()
        return n

    def add_many(self, texts: Iterable[str]):
        for t in texts:
            self.add(t)
        self._flush()

    def finish(self):
        self._flush(final=True)
        return {"shards": self.paths, "tokens": self.n_tokens}
