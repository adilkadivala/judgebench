"""Side-by-side comparison of two runs on the same dataset: paired deltas, per-item diffs, cost and latency."""
from __future__ import annotations

from app.metrics import stats
from app.runs.runner import LOWER_IS_BETTER, get_run


class Incomparable(ValueError):
    pass


def compare(a_id: str, b_id: str) -> dict:
    a, b = get_run(a_id), get_run(b_id)
    if not a or not b:
        raise KeyError("run not found")
    if a["dataset"] != b["dataset"]:
        raise Incomparable("runs use different datasets")
    warnings = []
    if a["dataset_hash"] != b["dataset_hash"]:
        warnings.append("dataset versions differ; only shared item ids are compared")
    ra = {r["item_id"]: r for r in a["results"]}
    rb = {r["item_id"]: r for r in b["results"]}
    shared = sorted(set(ra) & set(rb))
    names = sorted({k for r in a["results"] + b["results"] for k in r["scores"]})
    metrics = {}
    for n in names:
        pairs = [(ra[i]["scores"].get(n), rb[i]["scores"].get(n)) for i in shared]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if not pairs:
            continue
        xa, xb = [p[0] for p in pairs], [p[1] for p in pairs]
        pb = stats.paired_bootstrap(xa, xb)
        better = -pb["delta"] if n in LOWER_IS_BETTER else pb["delta"]
        sig = pb["p_value"] < 0.05
        metrics[n] = {"a": stats.mean(xa), "b": stats.mean(xb), **pb,
                      "verdict": ("improved" if better > 0 else "regressed") if sig and pb["delta"] != 0 else "no significant change"}
    items = []
    for i in shared:
        sa, sb = ra[i]["scores"], rb[i]["scores"]
        deltas = {k: (sb.get(k) - sa.get(k)) for k in names
                  if sa.get(k) is not None and sb.get(k) is not None and sb.get(k) != sa.get(k)}
        items.append({"item_id": i, "a": {"answer": ra[i]["output"].get("answer", ""), "scores": sa, "error": ra[i]["error"],
                                          "tool_calls": ra[i]["output"].get("tool_calls")},
                      "b": {"answer": rb[i]["output"].get("answer", ""), "scores": sb, "error": rb[i]["error"],
                            "tool_calls": rb[i]["output"].get("tool_calls")},
                      "deltas": deltas, "changed": bool(deltas) or ra[i]["output"].get("answer") != rb[i]["output"].get("answer")})
    sa_, sb_ = a["summary"] or {}, b["summary"] or {}
    ops = {k: {"a": sa_.get(k), "b": sb_.get(k)} for k in
           ("sut_cost_usd", "sut_cost_per_item_usd", "eval_cost_usd", "latency_p50_s", "latency_p95_s", "errors")}
    return {"a": {k: a[k] for k in ("id", "variant", "dataset", "dataset_version", "status")},
            "b": {k: b[k] for k in ("id", "variant", "dataset", "dataset_version", "status")},
            "shared_items": len(shared), "metrics": metrics, "ops": ops, "items": items, "warnings": warnings}
