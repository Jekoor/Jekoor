import json, os, numpy as np
from tokenizers import Tokenizer
from typing import Iterable

class TokenPacker:
    def __init__(self, tokenizer_path: str, seq_len: int, out_dir: str, dtype=np.uint16):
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
