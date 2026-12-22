"""FastAPI service: datasets, runs, comparisons, online evals, feedback and the dashboard."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app import datasets, db, online, tracing
from app.config import ROOT, get_settings
from app.guard import client_id, limiter, max_items, require_key, role_for
from app.llm import CallMeter, SpendCapExceeded, check_budget
from app.metrics import geval
from app.runs import regression
from app.runs.compare import Incomparable, compare
from contextlib import asynccontextmanager

from app.runs.runner import Busy, active_runs, create_run, get_run, list_runs, recover_interrupted
from app.sut.variants import VARIANTS

tracing.configure()


@asynccontextmanager
async def lifespan(_: FastAPI):
    recover_interrupted()  # run threads die with the process; don't leave runs "running" forever
    yield


app = FastAPI(lifespan=lifespan, title="JudgeBench - LLM & agent evaluation platform", version="1.0.0")
HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.exception_handler(SpendCapExceeded)
async def _spend_cap(_: Request, exc: SpendCapExceeded):
    return JSONResponse(status_code=503, content={"detail": f"Demo spend cap reached: {exc}. Try again tomorrow."})


# ---------------- models ----------------

class DatasetCreate(BaseModel):
    name: str
    kind: Literal["rag", "agent"] = "rag"
    description: str = ""
    items: list[dict] | None = None
    synthetic_n: int | None = Field(default=None, ge=1, le=40, description="Generate this many RAG items with Claude")


class RunCreate(BaseModel):
    dataset: str
    variant: str
    version: int | None = None
    metrics: list[str] | None = None
    limit: int | None = Field(default=None, ge=1)
    backend: Literal["native", "ragas"] = "native"


class TraceIn(BaseModel):
    trace_id: str | None = None
    question: str | None = None
    answer: str | None = None
    contexts: list[str] | None = None
    input: str | None = None
    tool_calls: list[dict] | None = None
    force_sample: bool = False


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class FeedbackIn(BaseModel):
    trace_id: str
    score: Literal[-1, 1]
    comment: str | None = Field(default=None, max_length=500)


# ---------------- health ----------------

@app.get("/health")
def health() -> dict:
    s = get_settings()
    db.conn().execute("SELECT 1")
    return {"status": "ok", "llm_mode": s.llm_mode, "langsmith": tracing.enabled(), "active_runs": active_runs(),
            "spend_today_usd": round(db.spend_since(time.time() - 86400), 4),
            "daily_cap_usd": s.daily_spend_cap_usd}


# ---------------- datasets ----------------

@app.get("/datasets")
def get_datasets() -> list[dict]:
    return datasets.list_datasets()


@app.get("/datasets/{name}")
def get_dataset(name: str, version: int | None = None) -> dict:
    try:
        items, v, h = datasets.load(name, version)
    except FileNotFoundError:
        raise HTTPException(404, "dataset not found")
    return {"name": name, "version": v, "hash": h, "items": items}


@app.post("/datasets", status_code=201)
def post_dataset(body: DatasetCreate, request: Request, role: str = Depends(require_key)) -> dict:
    limiter.hit("datasets", client_id(request), 10 if role == "demo" else 100, 3600)
    if body.items is None and body.synthetic_n is None:
        raise HTTPException(422, "provide items or synthetic_n")
    items = body.items or []
    cost = 0.0
    if body.synthetic_n:
        if body.kind != "rag":
            raise HTTPException(422, "synthetic generation supports kind=rag")
        n = min(body.synthetic_n, 10 if role == "demo" else 40)
        check_budget()
        meter = CallMeter()
        items = items + datasets.synthesize(n, meter=meter)
        cost = meter.cost
    try:
        meta = datasets.create(body.name, body.kind, items, body.description)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return meta | {"generation_cost_usd": round(cost, 5)}


# ---------------- runs ----------------

@app.get("/variants")
def get_variants() -> list[dict]:
    return [v.model_dump() for v in VARIANTS.values()]


@app.post("/runs", status_code=202)
def post_run(body: RunCreate, request: Request, role: str = Depends(require_key)) -> dict:
    s = get_settings()
    if role == "demo":
        limiter.hit("runs", client_id(request), s.runs_per_hour_demo, 3600)
    if body.variant not in VARIANTS:
        raise HTTPException(422, f"unknown variant; choose from {sorted(VARIANTS)}")
    check_budget()
    cap = max_items(role)
    limit = min(body.limit or cap, cap)
    try:
        run_id = create_run(body.dataset, body.variant, body.version, body.metrics, limit, body.backend)
    except Busy:
        raise HTTPException(429, "another run is in progress; try again shortly", headers={"Retry-After": "60"})
    except FileNotFoundError:
        raise HTTPException(404, "dataset not found")
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"id": run_id, "status": "queued", "limit": limit, "url": f"/ui/runs/{run_id}"}


@app.get("/runs")
def get_runs(limit: int = 50) -> list[dict]:
    return list_runs(limit)


@app.get("/runs/{run_id}")
def get_run_api(run_id: str) -> dict:
    r = get_run(run_id)
    if not r:
        raise HTTPException(404, "run not found")
    return r


@app.get("/compare")
def get_compare(a: str = Query(...), b: str = Query(...)) -> dict:
    try:
        return compare(a, b)
    except KeyError:
        raise HTTPException(404, "run not found")
    except Incomparable as e:
        raise HTTPException(409, str(e))


@app.get("/gate")
def get_gate(candidate: str, baseline: str) -> dict:
    c, b = get_run(candidate, with_results=False), get_run(baseline, with_results=False)
    if not c or not b:
        raise HTTPException(404, "run not found")
    return regression.check(regression.run_to_gate_input(c), regression.run_to_gate_input(b),
                            regression.load_gates(), c["kind"])


# ---------------- online evals ----------------

@app.post("/traces", status_code=202)
def post_trace(body: TraceIn, request: Request, role: str = Depends(require_key)) -> dict:
    limiter.hit("traces", client_id(request), 30 if role == "demo" else 600, 60)
    payload = body.model_dump(exclude_none=True, exclude={"trace_id", "force_sample"})
    if not (("question" in payload and "answer" in payload) or "tool_calls" in payload):
        raise HTTPException(422, "send question+answer(+contexts) for RAG or input+tool_calls for agent traces")
    check_budget()
    try:
        return online.ingest(payload, body.trace_id, force_sample=body.force_sample and role == "admin")
    except online.TraceExists:
        raise HTTPException(409, "trace_id already exists; trace ids are write-once")


@app.post("/ask")
def ask(body: AskIn, request: Request) -> dict:
    """The 'production' endpoint: answers with the RAG system, logs a trace, samples it for online scoring."""
    s = get_settings()
    role = role_for(request.headers.get("x-api-key"))
    limiter.hit("ask", client_id(request), s.ask_per_minute * (10 if role else 1), 60)
    limiter.hit("ask-global", "all", 60, 60)
    check_budget()
    from app.sut.rag import run_rag

    v = VARIANTS["rag-v2-haiku"]
    out = run_rag(body.question, v.model, v.prompt_version, v.k, v.effort)
    CallMeter().add(v.model, "ask", out.input_tokens, out.output_tokens)
    t = online.ingest({"question": body.question, "answer": out.answer, "contexts": out.contexts,
                       "variant": v.name, "latency_s": out.latency_s})
    return {"answer": out.answer, "sources": out.context_ids, "latency_s": round(out.latency_s, 3), **t}


@app.post("/feedback")
def post_feedback(body: FeedbackIn, request: Request) -> dict:
    limiter.hit("feedback", client_id(request), 20, 60)
    try:
        return online.add_feedback(body.trace_id, body.score, body.comment)
    except KeyError:
        raise HTTPException(404, "trace not found")


@app.get("/online")
def get_online() -> dict:
    return online.summary()


# ---------------- judge calibration ----------------

def _calibration_path() -> Path:
    return get_settings().data_dir / "calibration.json"


def latest_calibration() -> dict | None:
    for p in (_calibration_path(), ROOT / "reports" / "calibration.json"):
        if p.exists():
            return json.loads(p.read_text())
    return None


@app.get("/calibration")
def get_calibration() -> dict:
    c = latest_calibration()
    if not c:
        raise HTTPException(404, "no calibration report yet")
    return c


@app.post("/calibration", status_code=202)
def post_calibration(role: str = Depends(require_key)) -> dict:
    if role != "admin":
        raise HTTPException(403, "calibration needs the admin key")
    check_budget()

    def work():
        rep = geval.calibrate() | {"created_at": time.time()}
        _calibration_path().write_text(json.dumps(rep, indent=2))

    threading.Thread(target=work, daemon=True).start()
    return {"status": "started"}


# ---------------- dashboard ----------------

def _fmt(x: Any, d: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


templates.env.filters["f"] = _fmt
templates.env.filters["usd"] = lambda x: "–" if x is None else f"${x:.4f}"
templates.env.filters["ts"] = lambda x: time.strftime("%Y-%m-%d %H:%M", time.gmtime(x)) if x else "–"


@app.get("/", response_class=HTMLResponse)
def ui_home(request: Request):
    runs = list_runs(100)
    return templates.TemplateResponse(request, "index.html", {
        "runs": runs, "variants": VARIANTS, "datasets": datasets.list_datasets(),
        "online": online.summary(), "calibration": latest_calibration(), "settings": get_settings(),
    })


@app.get("/ui/runs/{run_id}", response_class=HTMLResponse)
def ui_run(request: Request, run_id: str):
    r = get_run(run_id)
    if not r:
        raise HTTPException(404, "run not found")
    return templates.TemplateResponse(request, "run.html", {"run": r, "others": [x for x in list_runs(100)
                                      if x["dataset"] == r["dataset"] and x["id"] != run_id]})


@app.get("/ui/compare", response_class=HTMLResponse)
def ui_compare(request: Request, a: str, b: str):
    try:
        c = compare(a, b)
    except (KeyError, Incomparable) as e:
        raise HTTPException(409, str(e))
    gate = None
    ra, rb = get_run(a, False), get_run(b, False)
    if ra and rb and ra["summary"] and rb["summary"]:
        gate = regression.check(regression.run_to_gate_input(rb), regression.run_to_gate_input(ra),
                                regression.load_gates(), rb["kind"])
    return templates.TemplateResponse(request, "compare.html", {"c": c, "gate": gate})


@app.get("/ui/online", response_class=HTMLResponse)
def ui_online(request: Request):
    return templates.TemplateResponse(request, "online.html", {"o": online.summary()})


@app.get("/ui/calibration", response_class=HTMLResponse)
def ui_calibration(request: Request):
    return templates.TemplateResponse(request, "calibration.html", {"cal": latest_calibration(),
                                      "rubric": geval.load_rubric()})


@app.get("/ui", include_in_schema=False)
def ui_redirect():
    return RedirectResponse("/")
