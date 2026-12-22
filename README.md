# JudgeBench: LLM & agent evaluation platform

An evaluation platform for LLM applications and tool-using agents, built with FastAPI, LangChain/LangGraph and Claude. It ships with two real systems under test (a RAG chain and a LangGraph agent). It covers offline experiments on versioned golden sets, a G-Eval rubric judge calibrated against human labels, a regression gate that runs in CI, and online scoring of sampled production traces with user feedback.

**Live demo:** not deployed yet (Fly.io config is ready; see [Deployment](#deployment)) · API docs at `/docs`

Visitors can browse runs, comparisons, calibration and online traces, and can ask the "production" assistant a question. Starting eval runs needs the demo key (see [Public demo limits](#public-demo-limits)).

---

## What it does

| Area | What is implemented |
|---|---|
| Systems under test | **RAG**: an LCEL chain with a BM25 retriever over 10 policy docs for a fictional SaaS, plus versioned prompts (`v1` minimal, `v2` grounded with abstention). **Agent**: a LangGraph `StateGraph` with 4 tools (`search_docs`, `get_order`, `calculate_refund`, `create_ticket`) acting on a per-episode state, so the end state can be checked. Models: `claude-haiku-5-5`, `claude-sonnet-5-5`. |
| Datasets | Versioned, immutable JSONL golden sets (`data/datasets/<name>/v<N>.jsonl`). Each version has a content hash, and every run records that hash. Synthetic RAG test generation with Claude (Sonnet 5.5, Evol-Instruct-style evolutions: simple / reasoning / conditional / unanswerable). |
| RAG metrics | Faithfulness, answer relevancy, context precision, context recall. The algorithms follow Ragas, with Claude as the judge through structured outputs, and per-claim evidence is kept. An optional **Ragas** backend (`backend=ragas`) runs the library's own metrics with Claude through `langchain-anthropic` for cross-checking. A deterministic abstention-correctness check is included. |
| Agent metrics | Tool-call correctness (multiset P/R/F1 on name+args, arg accuracy, name-only F1). Trajectory match in `strict` / `unordered` / `subset` / `superset` modes, plus LCS similarity. Task completion is checked on the **end state** and required answer facts, with a Claude judge only where no state can be checked; a forbidden tool vetoes the score. Step count and step efficiency `min(1, optimal/steps)`. |
| Custom judge | G-Eval-style rubric judge on `claude-sonnet-5-5`. It uses versioned evaluation steps (CoT) and form-filling with structured output (evidence → reasoning → score per criterion). The overall score is weighted **in code**. Calibration against a human-labelled set reports Cohen's κ, quadratic-weighted κ, Spearman ρ, accuracy with a Wilson CI, and false-pass / false-fail rates. |
| Experiments | A run = one variant (model + prompt version + k) × one dataset version. Compare two runs on the same items: paired bootstrap Δ with 95% CI and p-value, SUT cost, judge cost, p50/p95 latency, and a per-item diff view. |
| Regression gate | `eval_gates.toml` sets `max_drop` vs the baseline, absolute `min` floors and blocking/non-blocking per metric. Items whose system under test crashed count as 0, and any crashed item or fail-closed judge call fails the gate (`max_item_errors`, `max_judge_failures`). Exit codes: `0` pass, `1` regression, `2` incomparable (dataset hash changed, or a blocking metric has too few items). |
| Online evals | `POST /ask` is the production path; every answer is logged as a trace. A deterministic hash sample (default 25%) is scored **asynchronously** with reference-free metrics. `POST /feedback` takes thumbs up or down, and the dashboard shows judge faithfulness split by thumbs up vs down. External systems can push traces with `POST /traces`. |
| LangSmith | Optional, behind `LANGSMITH_TRACING=true`. When on, LangChain/LangGraph runs are auto-traced, judge calls are traced via `wrap_anthropic`, and `python -m app.cli push-langsmith` mirrors datasets. |
| CI | `.github/workflows/evals.yml` runs pytest, then runs the eval gate. With an `ANTHROPIC_API_KEY` secret it runs live against `baselines/live`. Without one it runs the deterministic fake pipeline against `baselines/fake`. |

## Architecture

```mermaid
flowchart LR
  subgraph Clients
    UI[Dashboard<br/>Jinja2]:::c
    CI[GitHub Actions<br/>eval gate]:::c
    Prod[Prod traffic<br/>POST /ask, /traces]:::c
  end
  subgraph API[FastAPI]
    G[guard: API keys · rate limits<br/>item caps · spend cap]
    R[/runs · /compare · /gate/]
    D[/datasets/]
    O[/ask · /traces · /feedback · /online/]
    K[/calibration/]
  end
  subgraph Core
    RUN[Runner<br/>thread pool, per-item isolation]
    SUT1[RAG chain<br/>LangChain LCEL + BM25]
    SUT2[Support agent<br/>LangGraph + 4 tools]
    M[Metrics<br/>RAG · agent · G-Eval]
    J[Judge<br/>Anthropic SDK messages.parse<br/>structured outputs]
    ST[Stats<br/>bootstrap · paired Δ · κ · ρ]
    GATE[Regression gate<br/>eval_gates.toml]
  end
  subgraph Storage
    GOLD[(Golden JSONL<br/>versioned + hashed)]
    DB[(SQLite: runs, results,<br/>traces, feedback, spend ledger)]
  end
  Claude[(Claude API<br/>haiku-5-5 · sonnet-5-5)]
  LS[(LangSmith<br/>optional)]

  UI --> G; CI --> GATE; Prod --> G
  G --> R & D & O & K
  R --> RUN --> SUT1 & SUT2
  RUN --> M --> J --> Claude
  SUT1 & SUT2 --> Claude
  M --> ST; R --> GATE
  O -->|sampled, async| M
  D --> GOLD; RUN --> GOLD
  RUN & O & J --> DB
  SUT1 & SUT2 & J -.-> LS
  classDef c fill:#eef,stroke:#88a
```

Request flow for one run: `POST /runs` → guard → the runner loads `dataset@version` and records its hash → for each item: SUT (LangChain or LangGraph) → metrics (Claude judges) → results row with output, scores, evidence, SUT cost, judge cost and latency → summary (means, bootstrap CIs, cost, p50/p95).

## Layout

```
app/
  main.py            FastAPI routes + dashboard
  config.py          settings from env
  llm.py             Claude judge (structured outputs, refusal fallback), spend ledger, fake judge
  guard.py           API keys, rate limiter, item caps
  datasets.py        versioned JSONL store, synthetic generation
  online.py          trace ingest, hash sampling, async scoring, feedback
  tracing.py         optional LangSmith
  cli.py             run / gate / baseline / calibrate / synth / push-langsmith
  sut/               rag.py (LCEL), agent.py (LangGraph), retriever.py (BM25), variants.py, models.py
  metrics/           rag.py, agent.py, geval.py, ragas_backend.py, stats.py, text.py
  runs/              runner.py, compare.py, regression.py
  templates/ static/ dashboard
data/
  corpus/            10 policy docs (the RAG knowledge base)
  datasets/          rag_golden/v1.jsonl (18 items, 2 unanswerable), agent_golden/v1.jsonl (10 tasks)
  human_labels/      answer_quality_v1.jsonl (26 labelled answers for judge calibration)
  rubrics/           answer_quality_v1.json
baselines/           committed gate baselines (fake/ and live/)
eval_gates.toml      regression thresholds
```

## API

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | – | Liveness, mode, spend today |
| GET | `/datasets`, `/datasets/{name}?version=` | – | List / read dataset versions |
| POST | `/datasets` | key | New version from `items`, or `synthetic_n` items generated by Claude |
| GET | `/variants` | – | Configured SUT variants |
| POST | `/runs` | key | Start a run: `{dataset, variant, version?, metrics?, limit?, backend?}` |
| GET | `/runs`, `/runs/{id}` | – | Run status, summary, per-item results |
| GET | `/compare?a=&b=` | – | Paired comparison + per-item diffs |
| GET | `/gate?candidate=&baseline=` | – | Regression check between two runs |
| POST | `/ask` | – (rate limited) | Production RAG endpoint; logs and samples a trace |
| POST | `/traces` | key | Ingest an external production trace |
| POST | `/feedback` | – (rate limited) | `{trace_id, score: 1/-1, comment?}` |
| GET | `/online` | – | Online summary |
| GET/POST | `/calibration` | POST: admin | Judge-vs-human agreement report |

Dashboard pages: `/` (runs, datasets, online summary), `/ui/runs/{id}`, `/ui/compare?a=&b=`, `/ui/online`, `/ui/calibration`.

```bash
curl -X POST $URL/runs -H "x-api-key: $DEMO_KEY" -H 'content-type: application/json' \
  -d '{"dataset":"rag_golden","variant":"rag-v2-sonnet","limit":8}'
curl "$URL/compare?a=run_aaa&b=run_bbb"
```

## Run locally

```bash
make install                       # uv venv (Python 3.12) + deps
cp .env.example .env               # add ANTHROPIC_API_KEY, set ADMIN_KEY / DEMO_KEY
make dev                           # http://localhost:8000
make fake-dev                      # same app with no API calls (deterministic stand-ins)
make test                          # 57 tests, all judges mocked
python -m app.cli run  --dataset rag_golden --variant rag-v2-haiku
python -m app.cli gate --dataset rag_golden --variant rag-v2-haiku --baseline baselines/live/rag.json
python -m app.cli calibrate        # writes reports/calibration.json
```

For credentials, run `ant auth login` or set `ANTHROPIC_API_KEY`.

## Judge calibration

The G-Eval judge (`answer_quality_v1`, `claude-sonnet-5-5`) is compared with 26 human-labelled answers in `data/human_labels/answer_quality_v1.jsonl`. The set is stratified to cover correct answers, wrong numbers, omissions, hallucinated extras, wrong abstentions and correct abstentions. The deploy rule is **κ(pass/fail) ≥ 0.6 and false-pass ≤ 0.10**.

_Agreement numbers added after the first live calibration run (see `/ui/calibration`)._

## Public demo limits

The public deployment cannot be used to run unbounded evals:

- **Keys.** Write endpoints need `X-API-Key`. The *demo key* caps a run at 8 items and allows 3 runs per hour per client. The *admin key* allows up to 200 items. Without a key, the app is read-only apart from `/ask` and `/feedback`.
- **Rate limits.** `/ask` allows 5 requests per minute per client and 60 per minute globally. `/feedback` allows 20 per minute. `/traces` allows 30 per minute for the demo key. Limits are a sliding window keyed by `Fly-Client-IP`.
- **Concurrency.** One run at a time across the whole app.
- **Spend cap.** Every Claude call (SUT and judges) is priced from its token usage and written to a SQLite spend ledger. `check_budget()` runs before each run, item, judge call and `/ask`. Once the daily (default $1) or total (default $10) cap is hit, the API returns `503` until the window resets.
- Synthetic generation is capped at 10 items for the demo key and 40 for the admin key.

## Design decisions & interview talking points

1. **The judge is an instrument, so calibrate it.** A rubric judge is only trusted once it agrees with humans. The calibration report uses κ on pass/fail (accuracy alone hides class imbalance), quadratic-weighted κ on the 1–5 scale, Spearman ρ, and **false-pass and false-fail rates reported separately**. For a gate, a false pass is worse than a false fail: it hides a regression behind a green build. The pass threshold is a calibration parameter, not a constant.
2. **Structured verdicts, reasoning before score, overall score in code.** Every judge call uses `messages.parse` with a Pydantic schema. Each criterion's schema order is evidence → reasoning → score, which reduces score inflation. The weighted overall score is computed in code from the versioned rubric, so changing weights never needs a re-judge. A malformed verdict, refusal or truncation **fails closed**: the metric is recorded as `None` with the reason, never as a fabricated score.
3. **G-Eval without logprobs.** G-Eval's probability-weighted score needs token log-probabilities, which the Claude API does not expose. The platform keeps G-Eval's other two ideas (explicit evaluation steps and form-filling) and offers self-consistency (`n` samples, averaged) as the variance reducer, best spent on items near the threshold.
4. **Deterministic checks first, judges second.** Agent task completion is graded on the **end state** of the tool environment (was the refund computed with the right amount? was a P1 ticket created?) and on required facts in the answer. The judge is used only for outcomes that have no checkable state. Calling a forbidden tool vetoes the score instead of being averaged in.
5. **Trajectory match is diagnostic, outcome is the gate.** An exact-sequence match rewards imitation of one path. Each golden item picks the mode that fits it (`strict` when order matters, as in look up before refunding; `superset` when extra exploration is fine; `subset` when extra actions are harmful). In `eval_gates.toml`, trajectory is non-blocking and task completion is blocking.
6. **Context recall vs faithfulness separates retrieval from generation.** Low recall with high faithfulness means retrieval failed, and no prompt fix will help. High recall with low faithfulness means the generator hallucinated. The faithfulness judge keeps the list of unsupported claims, which serves as the bug report.
7. **Every number has an interval, and every comparison is paired.** Run means carry bootstrap 95% CIs. A/B comparisons use the **paired** bootstrap on shared item ids, so item difficulty cancels out. With 18 items the CIs are wide, and the dashboard shows that instead of declaring a winner on noise. "No significant change" is a valid verdict.
8. **Reproducibility via the run manifest.** Every run stores the dataset version and content hash, the full variant config (model, prompt version, k, effort) and the judge models and rubric version. The gate returns exit code `2` (incomparable) if the dataset hash differs from the baseline's, rather than comparing apples to oranges.
9. **Quality, cost and latency together.** SUT cost and judge cost are tracked separately: you compare what the product costs, and budget what evaluating it costs. Latency is reported as p50 and p95, never as a mean. Cheap Haiku judges handle the high-volume claim checks, and Sonnet handles the harder rubric judgments.
10. **Online evals are sampled, asynchronous and reference-free.** Scoring never sits on the request path. Hash-based sampling is deterministic, so a trace is either always or never sampled, which keeps the decision reproducible. Online metrics are reference-free (faithfulness, relevancy, abstention rate) because production has no gold answers. User thumbs are sparse and skew negative, so the dashboard shows the judge's faithfulness split by thumbs up vs down as an online check on the judge. Production failures should be promoted into the golden set.
11. **Tiered CI.** Pytest runs with mocked judges (fast, free, deterministic). The eval gate runs live only when a key is present and falls back to a fake pipeline otherwise, so forks and PRs without secrets still exercise the whole pipeline end to end.
12. **Abuse-resistant public demo.** Anything that spends money is behind a key, a per-client rate limit, an item cap, a global concurrency limit and a hard spend cap enforced before every model call.

**Known limitations and next steps:** golden sets are small (18 RAG / 10 agent items), so CIs are wide. Labels in the calibration set come from the maintainer, not from several independent raters, so inter-annotator agreement is not measured. Answer relevancy uses a lexical embedding because Claude has no embeddings endpoint; the Ragas backend accepts any LangChain embedding. Next steps: pairwise judging with position swapping for model selection, drift detection on online traces, and a cluster bootstrap for multi-turn data.

## Deployment

Target: Fly.io, one `shared-cpu-1x` 1 GB machine that suspends when idle, with a 1 GB volume at `/data` (SQLite runs, traces and the spend ledger, so the spend cap survives restarts). Config: `fly.toml`. The Docker image is about 900 MB.

```bash
# 1. set a unique `app` name in fly.toml, then:
./scripts/deploy_fly.sh                       # creates app + volume, sets ADMIN_KEY/DEMO_KEY, deploys
fly secrets set ANTHROPIC_API_KEY=... -a <app>  # you set the Claude key yourself
# 2. seed the dashboard (uses the admin key from .fly-keys.local):
curl -X POST https://<app>.fly.dev/runs -H "x-api-key: $ADMIN_KEY" -H 'content-type: application/json' \
  -d '{"dataset":"rag_golden","variant":"rag-v1-haiku"}'
curl -X POST https://<app>.fly.dev/calibration -H "x-api-key: $ADMIN_KEY"
```

The admin and demo keys are only written to the gitignored `.fly-keys.local` file and to Fly secrets.
