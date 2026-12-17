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
    """candidate/baseline: {"dataset_hash", "metrics": {name: {"mean","n"}}}."""
    cfg = gates.get(kind, {})
    min_items = gates.get("min_items", 5)
    findings, status = [], "pass"
    if baseline and baseline.get("dataset_hash") and baseline["dataset_hash"] != candidate.get("dataset_hash"):
        return {"status": "incomparable", "exit_code": 2,
                "findings": [f"dataset hash changed {baseline['dataset_hash']} -> {candidate.get('dataset_hash')}; re-baseline"]}
    cm = candidate["metrics"]
    for name, rule in cfg.items():
        m = cm.get(name)
        if m is None:
            findings.append({"metric": name, "result": "missing", "blocking": rule.get("blocking", True)})
            if rule.get("blocking", True):
                status = "fail"
            continue
        if m.get("n", 0) < min_items:
            return {"status": "incomparable", "exit_code": 2, "findings": [f"{name}: n={m.get('n')} < min_items={min_items}"]}
        row = {"metric": name, "candidate": round(m["mean"], 4), "blocking": rule.get("blocking", True)}
        breached = []
        if "min" in rule and m["mean"] < rule["min"]:
            breached.append(f"below floor {rule['min']}")
        if baseline and name in baseline.get("metrics", {}) and "max_drop" in rule:
            base = baseline["metrics"][name]["mean"]
            row["baseline"] = round(base, 4)
            row["delta"] = round(m["mean"] - base, 4)
            if base - m["mean"] > rule["max_drop"]:
                breached.append(f"dropped {base - m['mean']:.3f} > max_drop {rule['max_drop']}")
        row["result"] = "; ".join(breached) if breached else "ok"
        if breached and row["blocking"]:
            status = "fail"
        findings.append(row)
    return {"status": status, "exit_code": 0 if status == "pass" else 1, "findings": findings}


def run_to_gate_input(run: dict) -> dict:
    return {"dataset_hash": run["dataset_hash"],
            "metrics": {k: {"mean": v["mean"], "n": v["n"]} for k, v in (run["summary"] or {}).get("metrics", {}).items()}}
