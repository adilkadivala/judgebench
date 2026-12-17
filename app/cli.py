"""Command line: run evals, gate on regressions (CI), calibrate the judge, generate synthetic data.

  python -m app.cli run --dataset rag_golden --variant rag-v2-haiku [--limit 5]
  python -m app.cli gate --dataset rag_golden --variant rag-v2-haiku --baseline baselines/rag.json
  python -m app.cli baseline --dataset rag_golden --variant rag-v2-haiku --out baselines/rag.json
  python -m app.cli calibrate [--out reports/calibration.json]
  python -m app.cli synth --name rag_synth --n 10
  python -m app.cli push-langsmith --dataset rag_golden
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app import datasets
from app.llm import CallMeter
from app.runs import regression
from app.runs.runner import create_run, get_run


def _run(args) -> dict:
    metrics = args.metrics.split(",") if getattr(args, "metrics", None) else None
    run_id = create_run(args.dataset, args.variant, args.version, metrics, args.limit, args.backend, background=False)
    run = get_run(run_id, with_results=False)
    assert run is not None
    return run


def _print_summary(run: dict) -> None:
    s = run["summary"] or {}
    print(f"\n{run['id']}  {run['variant']} on {run['dataset']} v{run['dataset_version']}  status={run['status']}")
    for k, m in s.get("metrics", {}).items():
        print(f"  {k:22s} {m['mean']:.3f}  [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] n={m['n']}")
    print(f"  sut cost ${s.get('sut_cost_usd', 0):.4f}  eval cost ${s.get('eval_cost_usd', 0):.4f}  "
          f"p50 {s.get('latency_p50_s')}s  errors {s.get('errors')}/{s.get('items')}")
    if run.get("error"):
        print("  ERROR:", run["error"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evals")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("run", "gate", "baseline"):
        sp = sub.add_parser(name)
        sp.add_argument("--dataset", required=True)
        sp.add_argument("--variant", required=True)
        sp.add_argument("--version", type=int)
        sp.add_argument("--limit", type=int)
        sp.add_argument("--metrics")
        sp.add_argument("--backend", default="native", choices=["native", "ragas"])
        if name == "gate":
            sp.add_argument("--baseline", required=True)
            sp.add_argument("--gates", default=str(regression.DEFAULT_GATES))
            sp.add_argument("--report", help="write a markdown report here (for PR comments)")
        if name == "baseline":
            sp.add_argument("--out", required=True)
    cp = sub.add_parser("calibrate")
    cp.add_argument("--out", default="reports/calibration.json")
    cp.add_argument("--samples", type=int, default=1)
    sy = sub.add_parser("synth")
    sy.add_argument("--name", required=True)
    sy.add_argument("--n", type=int, default=10)
    pl = sub.add_parser("push-langsmith")
    pl.add_argument("--dataset", required=True)
    args = p.parse_args(argv)

    if args.cmd == "run":
        run = _run(args)
        _print_summary(run)
        return 0 if run["status"] == "completed" else 1

    if args.cmd == "baseline":
        run = _run(args)
        _print_summary(run)
        if run["status"] != "completed":
            return 1
        out = regression.run_to_gate_input(run) | {"variant": run["variant"], "run_id": run["id"]}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"baseline written to {args.out}")
        return 0

    if args.cmd == "gate":
        run = _run(args)
        _print_summary(run)
        if run["status"] != "completed":
            print("run failed -> incomparable")
            return 2
        baseline = json.loads(Path(args.baseline).read_text())
        res = regression.check(regression.run_to_gate_input(run), baseline,
                               regression.load_gates(Path(args.gates)), run["kind"])
        print(f"\nGATE: {res['status'].upper()}")
        for f in res["findings"]:
            print("  ", f)
        if args.report:
            lines = [f"### Eval gate: **{res['status'].upper()}**", "",
                     f"`{run['variant']}` on `{run['dataset']}` v{run['dataset_version']} vs baseline `{baseline.get('variant')}`", "",
                     "| metric | baseline | candidate | Δ | result |", "|---|---|---|---|---|"]
            for f in res["findings"]:
                if isinstance(f, dict):
                    lines.append(f"| {f['metric']} | {f.get('baseline', '–')} | {f.get('candidate', '–')} | "
                                 f"{f.get('delta', '–')} | {f.get('result')}{'' if f.get('blocking', True) else ' (non-blocking)'} |")
                else:
                    lines.append(f"| – | – | – | – | {f} |")
            Path(args.report).write_text("\n".join(lines) + "\n")
        return res["exit_code"]

    if args.cmd == "calibrate":
        from app.metrics.geval import calibrate

        rep = calibrate(n_samples=args.samples)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep["agreement"], indent=2), "\ndeployable:", rep["deployable"], "cost:", rep["cost_usd"])
        return 0

    if args.cmd == "synth":
        meter = CallMeter()
        items = datasets.synthesize(args.n, meter=meter)
        meta = datasets.create(args.name, "rag", items, "synthetic (Claude)")
        print(json.dumps(meta, indent=2), f"cost ${meter.cost:.4f}")
        return 0

    if args.cmd == "push-langsmith":
        from app import tracing

        if not tracing.enabled():
            print("set LANGSMITH_TRACING=true and LANGSMITH_API_KEY")
            return 1
        items, _, _ = datasets.load(args.dataset)
        print(tracing.push_dataset(args.dataset, items, items[0].get("kind", "rag")))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
