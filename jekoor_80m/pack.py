import json, os, time, glob, numpy as np
from tokenizers import Tokenizer
from typing import Iterable

class TokenPacker:
    def __init__(self, tokenizer_path: str, seq_len: int, out_dir: str, dtype=np.uint16, manifest_path: str = None, resume: bool = False):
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
        arr = np.asarray(self.buf, dtype=self.dtype)
        # pad/truncate to whole sequences
        n = (len(arr) // self.seq_len) * self.seq_len
        if n == 0:
            self.buf = []
            return
        arr = arr[:n].reshape(-1, self.seq_len)
        path = os.path.join(self.out_dir, f"shard_{self.shard_idx:05d}.npy")
        np.save(path, arr)
        self.paths.append(path)
        self.n_tokens += n
        if self.manifest_path:
            with open(self.manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"shard_idx": self.shard_idx, "path": path, "tokens": n,
                                   "seq_len": self.seq_len, "dtype": str(np.dtype(self.dtype)),
                                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        self.shard_tokens += n
        self.shard_idx += 1
        self.buf = []

    def add(self, text: str):
        ids = self.tok.encode(text).ids
        if not ids:
            return
        # ensure EOS between documents
        ids = ids + [self.tok.token_to_id("<eos>")]
        self.buf.extend(ids)
        self.n_tokens += len(ids)
        if len(self.buf) >= self.seq_len * 200:
            self._flush()

    def add_many(self, texts: Iterable[str]):
        for t in texts:
            self.add(t)
        self._flush()

    def finish(self):
        self._flush(final=True)
        return {"shards": self.paths, "tokens": self.n_tokens}
