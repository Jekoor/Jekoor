import hashlib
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
