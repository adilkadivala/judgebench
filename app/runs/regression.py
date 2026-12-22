"""Regression gate: fail when a metric drops past its threshold vs a baseline, or under an absolute floor.

Exit codes (CI): 0 pass, 1 regression/floor breach, 2 incomparable (different dataset hash, too few items).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

from app.config import ROOT

DEFAULT_GATES = ROOT / "eval_gates.toml"


def load_gates(path: Path | None = None) -> dict:
    return tomllib.loads((path or DEFAULT_GATES).read_text())


def check(candidate: dict, baseline: dict | None, gates: dict, kind: str) -> dict:
    """candidate/baseline: {"dataset_hash", "errors", "metrics": {name: {"mean","n","judge_failures"}}}."""
    cfg = gates.get(kind, {})
    min_items = gates.get("min_items", 5)
    findings, status = [], "pass"
    if baseline and baseline.get("dataset_hash") and baseline["dataset_hash"] != candidate.get("dataset_hash"):
        return {"status": "incomparable", "exit_code": 2,
                "findings": [f"dataset hash changed {baseline['dataset_hash']} -> {candidate.get('dataset_hash')}; re-baseline"]}
    cm = candidate["metrics"]
    incomparable = False
    max_errors = gates.get("max_item_errors", 0)
    if candidate.get("errors", 0) > max_errors:
        status = "fail"
        findings.append({"metric": "item_errors", "candidate": candidate["errors"], "blocking": True,
                         "result": f"{candidate['errors']} items errored > max_item_errors {max_errors}"})
    for name, rule in cfg.items():
        blocking = rule.get("blocking", True)
        m = cm.get(name)
        if m is None:
            findings.append({"metric": name, "result": "missing", "blocking": blocking})
            if blocking:
                status = "fail"
            continue
        row = {"metric": name, "candidate": round(m["mean"], 4), "n": m.get("n", 0), "blocking": blocking}
        if m.get("n", 0) < min_items:
            row["result"] = f"n={m.get('n', 0)} < min_items={min_items}"
            incomparable |= blocking
            findings.append(row)
            continue
        breached = []
        max_jf = rule.get("max_judge_failures", gates.get("max_judge_failures", 0))
        if m.get("judge_failures", 0) > max_jf:
            breached.append(f"{m['judge_failures']} judge failures > {max_jf}")
        if "min" in rule and m["mean"] < rule["min"]:
            breached.append(f"below floor {rule['min']}")
        if baseline and name in baseline.get("metrics", {}) and "max_drop" in rule:
            base = baseline["metrics"][name]["mean"]
            row["baseline"] = round(base, 4)
            row["delta"] = round(m["mean"] - base, 4)
            if base - m["mean"] > rule["max_drop"]:
                breached.append(f"dropped {base - m['mean']:.3f} > max_drop {rule['max_drop']}")
        row["result"] = "; ".join(breached) if breached else "ok"
        if breached and blocking:
            status = "fail"
        findings.append(row)
    # A real regression outranks "too few items to judge"; both outrank pass.
    if status != "fail" and incomparable:
        status = "incomparable"
    code = {"pass": 0, "fail": 1, "incomparable": 2}[status]
    return {"status": status, "exit_code": code, "findings": findings}


def run_to_gate_input(run: dict) -> dict:
    summary = run["summary"] or {}
    return {"dataset_hash": run["dataset_hash"], "errors": summary.get("errors", 0),
            "metrics": {k: {"mean": v["mean"], "n": v["n"], "judge_failures": v.get("judge_failures", 0)}
                        for k, v in summary.get("metrics", {}).items()}}
