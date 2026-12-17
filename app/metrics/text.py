"""Local, dependency-free text similarity (hashed word + char n-gram TF vectors, cosine).

Claude has no embeddings endpoint. Answer relevancy needs question-to-question similarity; this
lexical embedding is a deliberate, documented trade-off (stable, free, offline). Swap in a real
embedding model via the Ragas backend if needed.
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter

DIM = 2048


def embed(text: str) -> list[float]:
    t = text.lower()
    words = re.findall(r"[a-z0-9]+", t)
    feats: Counter[int] = Counter()
    for w in words:
        feats[zlib.crc32(b"w:" + w.encode()) % DIM] += 2
    for w in words:
        padded = f"#{w}#"
        for i in range(len(padded) - 2):
            feats[zlib.crc32(b"c:" + padded[i : i + 3].encode()) % DIM] += 1
    v = [0.0] * DIM
    for k, c in feats.items():
        v[k] = float(c)
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: str, b: str) -> float:
    va, vb = embed(a), embed(b)
    return sum(x * y for x, y in zip(va, vb))
