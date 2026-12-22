"""Versioned golden datasets (JSONL) and synthetic test generation with Claude.

Layout: <root>/datasets/<name>/v<N>.jsonl. Golden sets ship in data/ (read-only, in git);
new versions created through the API go to DATA_DIR. A version is immutable; its sha256 content
hash is stored on every run so results are only compared on identical data.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm import CallMeter, get_judge, register_fake
from app.sut.retriever import load_chunks

NAME_RE = re.compile(r"^[a-z0-9_\-]{2,40}$")
REQUIRED = {"rag": {"id", "question"}, "agent": {"id", "input"}}


def _roots() -> list[Path]:
    s = get_settings()
    return [Path(s.golden_dir) / "datasets", Path(s.data_dir) / "datasets"]


def content_hash(items: list[dict]) -> str:
    blob = "\n".join(json.dumps(i, sort_keys=True) for i in items)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def list_datasets() -> list[dict]:
    seen: dict[str, dict] = {}
    for root in _roots():
        if not root.exists():
            continue
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            for f in sorted(d.glob("v*.jsonl"), key=lambda p: int(p.stem[1:])):
                items = _read(f)
                seen[f"{d.name}@{f.stem}"] = {
                    "name": d.name, "version": int(f.stem[1:]), "items": len(items),
                    "kind": items[0].get("kind", "rag") if items else "rag", "hash": content_hash(items),
                    "source": "golden" if root == _roots()[0] else "user",
                }
    return sorted(seen.values(), key=lambda x: (x["name"], x["version"]))


def _read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def latest_version(name: str) -> int:
    vs = [d["version"] for d in list_datasets() if d["name"] == name]
    return max(vs) if vs else 0


def load(name: str, version: int | None = None) -> tuple[list[dict], int, str]:
    version = version or latest_version(name)
    for root in _roots():
        p = root / name / f"v{version}.jsonl"
        if p.exists():
            items = _read(p)
            return items, version, content_hash(items)
    raise FileNotFoundError(f"dataset {name}@v{version} not found")


def validate(kind: str, items: list[dict]) -> None:
    if kind not in REQUIRED:
        raise ValueError("kind must be 'rag' or 'agent'")
    if not items:
        raise ValueError("dataset is empty")
    ids = set()
    for i, it in enumerate(items):
        missing = REQUIRED[kind] - set(it)
        if missing:
            raise ValueError(f"item {i} missing fields {sorted(missing)}")
        if it["id"] in ids:
            raise ValueError(f"duplicate id {it['id']}")
        ids.add(it["id"])


def create(name: str, kind: str, items: list[dict], description: str = "") -> dict:
    if not NAME_RE.match(name):
        raise ValueError("name must match [a-z0-9_-]{2,40}")
    if (Path(get_settings().golden_dir) / "datasets" / name).exists():
        raise ValueError(f"'{name}' is a golden dataset; golden sets change only through git. Use another name.")
    validate(kind, items)
    items = [{**it, "kind": kind} for it in items]
    version = latest_version(name) + 1
    d = Path(get_settings().data_dir) / "datasets" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / f"v{version}.jsonl").write_text("\n".join(json.dumps(i) for i in items) + "\n")
    meta = {"name": name, "version": version, "kind": kind, "items": len(items),
            "hash": content_hash(items), "description": description}
    (d / f"v{version}.meta.json").write_text(json.dumps(meta, indent=2))
    return meta


# ---------------- synthetic generation ----------------

class SynthItem(BaseModel):
    question: str = Field(description="A realistic customer question")
    reference: str = Field(description="Expert answer using only the passage; empty string if unanswerable")
    answerable: bool
    evolution: str = Field(description="One of: simple, reasoning, conditional, unanswerable")


class SynthBatch(BaseModel):
    items: list[SynthItem]


SYNTH_SYS = (
    "You write evaluation data for a customer-support RAG assistant. From the PASSAGE, write the requested "
    "number of test questions with expert reference answers that rely ONLY on the passage. Mix evolutions "
    "(Ragas/Evol-Instruct style): 'simple' (single fact), 'reasoning' (combine two facts or compute), "
    "'conditional' (depends on plan or timing). Make at most one 'unanswerable' item: a plausible question "
    "the passage does not answer, with answerable=false and an empty reference. Vary phrasing like real users."
)


def synthesize(n: int, meter: CallMeter | None = None, seed: int = 0) -> list[dict]:
    """Generate ~n RAG test items from corpus chunks with Claude, deduplicated by question."""
    import random

    chunks = list(load_chunks())
    random.Random(seed).shuffle(chunks)
    out: list[dict] = []
    seen: set[str] = set()
    per = 2
    for ch in chunks:
        if len(out) >= n:
            break
        batch = get_judge().structured(
            model=get_settings().sonnet_model, system=SYNTH_SYS,
            user=f"### Passage ({ch.id})\n{ch.text}\n### Number of questions\n{per}",
            schema=SynthBatch, purpose="synthesize", meter=meter,
        )
        for it in batch.items:
            key = it.question.strip().lower()
            if key in seen or len(out) >= n:
                continue
            seen.add(key)
            out.append({"id": f"syn-{len(out) + 1:03d}", "question": it.question, "reference": it.reference,
                        "answerable": it.answerable, "evolution": it.evolution, "source_chunk": ch.id,
                        "synthetic": True})
    return out


@register_fake(SynthBatch)
def _fake_synth(system: str, user: str) -> SynthBatch:
    passage = user.split("\n", 1)[1].split("\n### ", 1)[0]
    first = re.split(r"(?<=[.])\s+", passage)[0]
    topic = " ".join(first.split()[:6])
    return SynthBatch(items=[SynthItem(question=f"What does the policy say about {topic.lower()}?",
                                       reference=first, answerable=True, evolution="simple")])
