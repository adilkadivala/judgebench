"""Tiny in-process BM25 retriever over the markdown corpus (paragraph chunks).

Deterministic and dependency-free on purpose: the platform evaluates the *pipeline*; a stable
retriever keeps context-precision/recall comparable across runs.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import get_settings

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOP = set("a an the of to and or in on for is are be can with by at as it this that your you from per".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    text: str


@lru_cache
def load_chunks() -> tuple[Chunk, ...]:
    corpus = Path(get_settings().golden_dir) / "corpus"
    chunks: list[Chunk] = []
    for path in sorted(corpus.glob("*.md")):
        title = path.stem
        paras = [p.strip() for p in path.read_text().split("\n\n") if p.strip() and not p.startswith("#")]
        for i, p in enumerate(paras):
            chunks.append(Chunk(id=f"{title}#{i}", doc=title, text=p))
    return tuple(chunks)


class BM25Retriever:
    def __init__(self, chunks: tuple[Chunk, ...] | None = None, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks or load_chunks()
        self.docs = [tokenize(c.text) for c in self.chunks]
        self.k1, self.b = k1, b
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def search(self, query: str, k: int = 3) -> list[Chunk]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append((s, i))
        scores.sort(key=lambda x: (-x[0], x[1]))
        return [self.chunks[i] for s, i in scores[:k] if s > 0]


@lru_cache
def default_retriever() -> BM25Retriever:
    return BM25Retriever()
