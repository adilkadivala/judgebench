"""Online evals: sampled, asynchronous, reference-free scoring of production traces + user feedback."""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid

from app import db
from app.config import get_settings
from app.llm import CallMeter
from app.metrics import rag as rag_metrics
from app.metrics import stats


class TraceExists(ValueError):
    """A trace id is write-once: ingesting it again must not overwrite the stored trace."""


def should_sample(trace_id: str, rate: float | None = None) -> bool:
    """Deterministic hash-based sampling: the same trace id always gets the same decision."""
    rate = get_settings().online_sample_rate if rate is None else rate
    h = int(hashlib.sha256(trace_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < rate


def ingest(payload: dict, trace_id: str | None = None, force_sample: bool = False, background: bool = True) -> dict:
    trace_id = trace_id or "tr_" + uuid.uuid4().hex[:12]
    sampled = force_sample or should_sample(trace_id)
    kind = "agent" if "tool_calls" in payload else "rag"
    with db.tx() as c:
        if c.execute("SELECT 1 FROM traces WHERE id=?", (trace_id,)).fetchone():
            raise TraceExists(trace_id)
        c.execute("INSERT INTO traces VALUES (?,?,?,?,?,?,?)",
                  (trace_id, time.time(), kind, db.dumps(payload), int(sampled), None,
                   "queued" if sampled else "not_sampled"))
    if sampled:
        if background:
            threading.Thread(target=score_trace, args=(trace_id,), daemon=True).start()
        else:
            score_trace(trace_id)
    return {"trace_id": trace_id, "sampled": sampled}


def score_trace(trace_id: str) -> None:
    row = db.conn().execute("SELECT * FROM traces WHERE id=?", (trace_id,)).fetchone()
    p = json.loads(row["payload"])
    meter = CallMeter()
    scores: dict = {}
    try:
        if row["kind"] == "rag":
            q, a, ctx = p["question"], p["answer"], p.get("contexts", [])
            scores["faithfulness"], _ = rag_metrics.faithfulness(q, a, ctx, meter)
            scores["answer_relevancy"], _ = rag_metrics.answer_relevancy(q, a, meter)
            scores["abstained"] = float("don't know" in a.lower())
        else:
            calls = p.get("tool_calls", [])
            scores["step_count"] = float(len(calls))
            scores["repeated_calls"] = float(len(calls) - len({json.dumps(c, sort_keys=True) for c in calls}))
        status = "scored"
    except Exception as e:  # noqa: BLE001 - online scoring must never break the product path
        scores["error"] = str(e)
        status = "error"
    scores["eval_cost_usd"] = meter.cost
    with db.tx() as c:
        c.execute("UPDATE traces SET scores=?, status=? WHERE id=?", (db.dumps(scores), status, trace_id))


def add_feedback(trace_id: str, score: int, comment: str | None = None) -> dict:
    if not db.conn().execute("SELECT 1 FROM traces WHERE id=?", (trace_id,)).fetchone():
        raise KeyError(trace_id)
    with db.tx() as c:
        c.execute("INSERT INTO feedback (ts, trace_id, score, comment) VALUES (?,?,?,?)",
                  (time.time(), trace_id, score, (comment or "")[:500]))
    return {"ok": True}


def summary(window_s: float = 7 * 86400) -> dict:
    since = time.time() - window_s
    rows = db.conn().execute("SELECT * FROM traces WHERE ts>=? ORDER BY ts DESC", (since,)).fetchall()
    fb = db.conn().execute("SELECT trace_id, score FROM feedback WHERE ts>=?", (since,)).fetchall()
    fb_by = {}
    for f in fb:
        fb_by[f["trace_id"]] = f["score"]
    scored = [json.loads(r["scores"]) for r in rows if r["status"] == "scored"]
    agg = {}
    for k in ("faithfulness", "answer_relevancy", "abstained"):
        vals = [s[k] for s in scored if s.get(k) is not None]
        if vals:
            agg[k] = {"mean": stats.mean(vals), "n": len(vals)}
    # Does the judge agree with users? (judge faithfulness vs thumbs)
    pairs = [(json.loads(r["scores"]).get("faithfulness"), fb_by[r["id"]]) for r in rows
             if r["status"] == "scored" and r["id"] in fb_by]
    pairs = [(f, s) for f, s in pairs if f is not None]
    up = [f for f, s in pairs if s > 0]
    down = [f for f, s in pairs if s < 0]
    recent = [{"id": r["id"], "ts": r["ts"], "kind": r["kind"], "status": r["status"],
               "question": json.loads(r["payload"]).get("question") or json.loads(r["payload"]).get("input", ""),
               "scores": json.loads(r["scores"]) if r["scores"] else None, "feedback": fb_by.get(r["id"])}
              for r in rows[:50]]
    return {
        "traces": len(rows), "sampled": sum(r["sampled"] for r in rows), "scored": len(scored),
        "sample_rate": get_settings().online_sample_rate, "metrics": agg,
        "feedback": {"count": len(fb), "thumbs_up": sum(1 for f in fb if f["score"] > 0),
                     "thumbs_down": sum(1 for f in fb if f["score"] < 0),
                     "judge_faithfulness_when_up": stats.mean(up) if up else None,
                     "judge_faithfulness_when_down": stats.mean(down) if down else None},
        "recent": recent,
    }
