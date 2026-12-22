"""Executes an evaluation run: dataset x variant -> SUT outputs -> metrics -> stored results + summary."""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app import datasets, db
from app.config import get_settings
from app.llm import CallMeter, SpendCapExceeded, check_budget
from app.metrics import agent as agent_metrics
from app.metrics import geval as geval_mod
from app.metrics import rag as rag_metrics
from app.metrics import stats
from app.sut.agent import run_agent
from app.sut.rag import run_rag
from app.sut.variants import VARIANTS, Variant

RAG_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_quality",
               "abstention_correct"]
AGENT_METRICS = ["task_completion", "tool_call_f1", "trajectory_match", "step_efficiency"]
# Metrics where lower is better (excluded from "higher is better" deltas colouring and gates).
LOWER_IS_BETTER = {"step_count"}

class Busy(RuntimeError):
    """The run queue is full (queued + running runs >= MAX_CONCURRENT_RUNS)."""


_active_lock = threading.Lock()
_active_count = 0  # runs reserved: queued or running, counted from creation until they finish
_exec_slots: threading.Semaphore | None = None


def active_runs() -> int:
    return _active_count


def _slots() -> threading.Semaphore:
    global _exec_slots
    with _active_lock:
        if _exec_slots is None:
            _exec_slots = threading.Semaphore(max(1, get_settings().max_concurrent_runs))
        return _exec_slots


def _reserve(enforce: bool) -> None:
    global _active_count
    with _active_lock:
        if enforce and _active_count >= get_settings().max_concurrent_runs:
            raise Busy("another run is in progress")
        _active_count += 1


def _release() -> None:
    global _active_count
    with _active_lock:
        _active_count -= 1


def recover_interrupted() -> int:
    """Mark runs left queued/running by a previous process (deploy, crash, suspend) as failed."""
    with db.tx() as c:
        cur = c.execute("UPDATE runs SET status='failed', error='interrupted: the server restarted before the run "
                        "finished; start it again' WHERE status IN ('queued','running')")
        return cur.rowcount


def create_run(dataset: str, variant: str | dict, version: int | None = None, metrics: list[str] | None = None,
               limit: int | None = None, backend: str = "native", background: bool = True,
               enforce_limit: bool = True) -> str:
    """Validate, record and start a run. Raises Busy when the concurrency limit is reached."""
    v = VARIANTS[variant] if isinstance(variant, str) else Variant(**variant)
    items, version, dhash = datasets.load(dataset, version)
    kind = items[0].get("kind", "rag")
    if kind != v.kind:
        raise ValueError(f"variant {v.name} is a {v.kind} system but dataset {dataset} is {kind}")
    if limit:
        items = items[:limit]
    _reserve(enforce_limit)
    try:
        run_id, config = _record(dataset, v, items, version, dhash, kind, metrics, limit, backend)
        if background:
            threading.Thread(target=_execute, args=(run_id, v, items, config), daemon=True).start()
    except BaseException:
        _release()  # _execute never started, so it cannot release the reservation
        raise
    if not background:
        _execute(run_id, v, items, config)
    return run_id


def _record(dataset, v, items, version, dhash, kind, metrics, limit, backend) -> tuple[str, dict]:
    run_id = "run_" + uuid.uuid4().hex[:10]
    config = {"variant": v.model_dump(), "metrics": metrics or (RAG_METRICS if kind == "rag" else AGENT_METRICS),
              "limit": limit, "backend": backend, "n_items": len(items),
              "judges": {"metric": get_settings().metric_judge_model, "geval": get_settings().geval_judge_model,
                         "rubric": "answer_quality_v1"}}
    with db.tx() as c:
        c.execute("INSERT INTO runs (id, created_at, status, kind, dataset, dataset_version, dataset_hash, variant, config)"
                  " VALUES (?,?,?,?,?,?,?,?,?)",
                  (run_id, time.time(), "queued", kind, dataset, version, dhash, v.name, db.dumps(config)))
    return run_id, config


def _execute(run_id: str, v: Variant, items: list[dict], config: dict) -> None:
    """Runs in its own thread. The reservation taken in create_run is released here, exactly once."""
    with _slots():
        try:
            _set_status(run_id, "running")
            check_budget()
            workers = 1 if get_settings().fake else 4
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda it: _run_item(run_id, v, it, config), items))
            summary = summarize(run_id)
            with db.tx() as c:
                c.execute("UPDATE runs SET status='completed', summary=? WHERE id=?", (db.dumps(summary), run_id))
        except SpendCapExceeded as e:
            _fail(run_id, f"spend cap: {e}")
        except Exception as e:  # noqa: BLE001
            _fail(run_id, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
        finally:
            _release()


def _set_status(run_id: str, status: str) -> None:
    with db.tx() as c:
        c.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))


def _fail(run_id: str, err: str) -> None:
    summary = summarize(run_id)
    with db.tx() as c:
        c.execute("UPDATE runs SET status='failed', error=?, summary=? WHERE id=?", (err, db.dumps(summary), run_id))


def _run_item(run_id: str, v: Variant, item: dict, config: dict) -> None:
    sut_meter, eval_meter = CallMeter(), CallMeter()
    output: dict[str, Any] = {}
    scores: dict[str, float | None] = {}
    details: dict[str, Any] = {}
    err = None
    latency = 0.0
    try:
        check_budget()
        if v.kind == "rag":
            out = run_rag(item["question"], v.model, v.prompt_version, v.k, v.effort)
            sut_meter.add(v.model, "sut", out.input_tokens, out.output_tokens)
            latency = out.latency_s
            output = {"answer": out.answer, "contexts": out.contexts, "context_ids": out.context_ids}
            scores, details = score_rag_item(item, out.answer, out.contexts, config["metrics"], eval_meter,
                                             config.get("backend", "native"))
        else:
            out = run_agent(item["input"], v.model, v.prompt_version, effort=v.effort)
            sut_meter.add(v.model, "sut", out.input_tokens, out.output_tokens)
            latency = out.latency_s
            out.meter = eval_meter  # type: ignore[attr-defined]
            output = {"answer": out.answer, "tool_calls": out.tool_calls, "final_state": out.final_state}
            scores, details = agent_metrics.score_agent_item(item, out)
    except SpendCapExceeded:
        raise
    except Exception as e:  # noqa: BLE001 - item-level failure is recorded, run continues
        err = f"{type(e).__name__}: {e}"
    details["eval_cost_usd"] = eval_meter.cost
    details["sut_tokens"] = {"in": sut_meter.input_tokens, "out": sut_meter.output_tokens}
    with db.tx() as c:
        c.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?)",
                  (run_id, item["id"], db.dumps(output), db.dumps(scores), db.dumps(details),
                   sut_meter.cost, latency, err))


def score_rag_item(item: dict, answer: str, contexts: list[str], metrics: list[str], meter: CallMeter,
                   backend: str = "native") -> tuple[dict, dict]:
    q, ref = item["question"], item.get("reference", "")
    answerable = item.get("answerable", True)
    scores: dict[str, float | None] = {}
    details: dict[str, Any] = {}

    def safe(name: str, fn):
        if name not in metrics:
            return
        try:
            s, d = fn()
            scores[name], details[name] = s, d
        except Exception as e:  # noqa: BLE001 - fail closed: abstain, record why
            if isinstance(e, SpendCapExceeded):
                raise
            scores[name], details[name] = None, {"error": f"{type(e).__name__}: {e}"}

    if backend == "ragas":
        from app.metrics.ragas_backend import ragas_scores

        r = ragas_scores(q, answer, contexts, ref)
        for k, val in r.items():
            if k in metrics:
                scores[k], details[k] = val, {"backend": "ragas"}
    else:
        safe("faithfulness", lambda: rag_metrics.faithfulness(q, answer, contexts, meter))
        safe("answer_relevancy", lambda: rag_metrics.answer_relevancy(q, answer, meter) if answerable
             else (None, {"note": "skipped: unanswerable item"}))
        safe("context_precision", lambda: rag_metrics.context_precision(q, ref, contexts, meter) if ref
             else (None, {"note": "skipped: no reference"}))
        safe("context_recall", lambda: rag_metrics.context_recall(q, ref, contexts, meter))
    if "answer_quality" in metrics:
        try:
            s, d = geval_mod.geval(q, answer, contexts, ref, meter=meter)
            scores["answer_quality"], details["answer_quality"] = geval_mod.normalized(s), d | {"raw_1_5": s}
        except SpendCapExceeded:
            raise
        except Exception as e:  # noqa: BLE001
            scores["answer_quality"], details["answer_quality"] = None, {"error": str(e)}
    if "abstention_correct" in metrics:
        scores["abstention_correct"] = rag_metrics.abstention_correct(answer, answerable)
    return scores, details


def load_results(run_id: str) -> list[dict]:
    rows = db.conn().execute("SELECT * FROM results WHERE run_id=? ORDER BY item_id", (run_id,)).fetchall()
    return [{"item_id": r["item_id"], "output": json.loads(r["output"]), "scores": json.loads(r["scores"]),
             "details": json.loads(r["details"]), "cost_usd": r["cost_usd"], "latency_s": r["latency_s"],
             "error": r["error"]} for r in rows]


def _judge_failed(r: dict, name: str) -> bool:
    d = r["details"].get(name)
    return isinstance(d, dict) and "error" in d


def summarize(run_id: str) -> dict:
    """Per-metric mean + bootstrap CI.

    An item whose system under test raised counts as 0 on every higher-is-better metric (a crash is
    a failure, not a missing value). A judge that failed closed (None + error) is excluded from the
    mean but counted in `judge_failures`, which the regression gate checks.
    """
    res = load_results(run_id)
    run = db.conn().execute("SELECT config FROM runs WHERE id=?", (run_id,)).fetchone()
    configured = json.loads(run["config"]).get("metrics", []) if run else []
    names = sorted({k for r in res for k in r["scores"]} | set(configured))
    metrics = {}
    for n in names:
        vals, failures = [], 0
        for r in res:
            v = r["scores"].get(n)
            if r["error"]:
                if n not in LOWER_IS_BETTER:
                    vals.append(0.0)
            elif v is not None:
                vals.append(v)
            elif _judge_failed(r, n):
                failures += 1
        if vals or failures:
            lo, hi = stats.bootstrap_ci(vals) if vals else (float("nan"), float("nan"))
            metrics[n] = {"mean": stats.mean(vals) if vals else 0.0, "ci95": [lo, hi], "n": len(vals),
                          "judge_failures": failures}
    lat = [r["latency_s"] for r in res if not r["error"]]
    sut_cost = sum(r["cost_usd"] for r in res)
    eval_cost = sum(r["details"].get("eval_cost_usd", 0) for r in res)
    return {
        "metrics": metrics,
        "items": len(res),
        "errors": sum(1 for r in res if r["error"]),
        "sut_cost_usd": sut_cost,
        "sut_cost_per_item_usd": sut_cost / len(res) if res else 0.0,
        "eval_cost_usd": eval_cost,
        "latency_p50_s": stats.percentile(lat, 50) if lat else None,
        "latency_p95_s": stats.percentile(lat, 95) if lat else None,
    }


def get_run(run_id: str, with_results: bool = True) -> dict | None:
    r = db.conn().execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if not r:
        return None
    out = {k: r[k] for k in r.keys()}
    out["config"] = json.loads(out["config"])
    out["summary"] = json.loads(out["summary"]) if out["summary"] else (summarize(run_id) if out["status"] == "running" else None)
    if with_results:
        out["results"] = load_results(run_id)
    return out


def list_runs(limit: int = 100) -> list[dict]:
    rows = db.conn().execute("SELECT id FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [get_run(r["id"], with_results=False) for r in rows]  # type: ignore[misc]
