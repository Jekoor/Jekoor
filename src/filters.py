import re
from typing import Iterable

_PII = [
    re.compile(r"\b\d{16}\b"),                    # NIK (16 digit, tanpa separator)
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),      # email
    re.compile(r"\b(?:\+62|62|0)8[0-9]{7,12}\b"), # nomor HP Indonesia
]

def contains_pii(text: str) -> bool:
    return any(p.search(text) for p in _PII)

def _toxicity_hits(text: str) -> int:
    # Conservative lexical signal; heavier model can be plugged in later.
    bad = {"fuck", "shit", "bitch", "retard", "idiot", "terrorist", "bomb"}
    return sum(1 for w in text.lower().split() if w in bad)

def is_toxic(text: str) -> bool:
    return _toxicity_hits(text) >= 2

def quality_flags(text: str) -> dict:
    words = text.split()
    return {
        "chars": len(text),
        "words": len(words),
        "avg_word_len": (sum(len(w) for w in words) / len(words)) if words else 0.0,
        "unique_word_ratio": (len(set(w.lower() for w in words)) / len(words)) if words else 0.0,
    }

def passes_filters(text: str, min_chars: int = 200, min_words: int = 40) -> bool:
    if len(text) < min_chars or len(text.split()) < min_words:
        return False
    if contains_pii(text) or is_toxic(text):
        return False
    q = quality_flags(text)
    if q["avg_word_len"] < 2.0 or q["unique_word_ratio"] < 0.15:
        return False
    return True

def filter_iter(texts: Iterable[str], min_chars: int = 200, min_words: int = 40):
    for t in texts:
        t = t.strip()
        if passes_filters(t, min_chars=min_chars, min_words=min_words):
            yield t
