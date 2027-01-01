import hashlib
import os
import gzip
import pickle
from datasketch import MinHash, MinHashLSH

def exact_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def minhash(text: str, num_perm: int = 128, ngram: int = 5) -> MinHash:
    m = MinHash(num_perm=num_perm)
    words = text.lower().split()
    grams = {" ".join(words[i:i+ngram]) for i in range(max(0, len(words)-ngram+1))}
    if not grams:
        grams = {text.lower()}
    for g in grams:
        m.update(g.encode("utf-8"))
    return m

def dedupe_texts(texts, threshold: float = 0.75, num_perm: int = 128, ngram: int = 5):
    """Yield deduplicated texts; exact + MinHash LSH."""
    seen_exact = set()
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for text in texts:
        h = exact_hash(text)
        if h in seen_exact:
            continue
        seen_exact.add(h)
        m = minhash(text, num_perm=num_perm, ngram=ngram)
        if lsh.query(m):
            continue
        lsh.insert(str(h), m)
        yield text


class DedupIndex:
    """Persistent exact + MinHash index for cross-source/incremental dedup.

    The index is deliberately independent of the shard iterator so a resumed
    data build does not forget duplicates seen in earlier sessions.
    """

    def __init__(self, threshold: float = 0.75, num_perm: int = 128, ngram: int = 5):
        self.threshold = float(threshold)
        self.num_perm = int(num_perm)
        self.ngram = int(ngram)
        self.exact = set()
        self.lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)

    def add(self, text: str) -> bool:
        """Return True when text is new, False on exact/near duplicate."""
        h = exact_hash(text)
        if h in self.exact:
            return False
        m = minhash(text, num_perm=self.num_perm, ngram=self.ngram)
        if self.lsh.query(m):
            return False
        self.lsh.insert(h, m)
        self.exact.add(h)
        return True

    def save(self, path: str) -> None:
        path = os.fspath(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        # gzip halves-to-thirds the MinHash payload: the index is re-committed
        # every chunk, so uncompressed bytes directly multiply HF storage.
        with gzip.open(tmp, "wb", compresslevel=1) as f:
            pickle.dump({
                "threshold": self.threshold,
                "num_perm": self.num_perm,
                "ngram": self.ngram,
                "exact": self.exact,
                "lsh": self.lsh,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "DedupIndex":
        with open(path, "rb") as f:
            magic = f.read(2)
        opener = gzip.open if magic == b"\x1f\x8b" else open
        with opener(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(threshold=data["threshold"], num_perm=data["num_perm"], ngram=data["ngram"])
        obj.exact = set(data["exact"])
        obj.lsh = data["lsh"]
        return obj
