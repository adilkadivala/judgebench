"""Agent metrics: tool-call correctness, trajectory match, task completion, step count/efficiency.

Deterministic first (state- and trajectory-based), LLM judge only where there is no checkable state.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm import CallMeter, get_judge, register_fake

MODES = ("strict", "unordered", "subset", "superset")


def _norm(v: Any) -> Any:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def args_match(expected: dict, actual: dict) -> bool:
    """Expected args are a subset spec: every given key must match (normalised). '*' matches anything."""
    for k, ev in expected.items():
        if ev == "*":
            if k not in actual:
                return False
            continue
        if _norm(actual.get(k)) != _norm(ev):
            return False
    return True


def tool_call_scores(expected: list[dict], actual: list[dict]) -> dict:
    """Multiset matching on (name, args). Returns precision, recall, F1 plus name-only F1 and arg accuracy."""
    unmatched = list(actual)
    matched = 0
    for e in expected:
        for i, a in enumerate(unmatched):
            if a["name"] == e["name"] and args_match(e.get("args", {}), a.get("args", {})):
                matched += 1
                unmatched.pop(i)
                break
    p = matched / len(actual) if actual else (1.0 if not expected else 0.0)
    r = matched / len(expected) if expected else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    en, an = Counter(e["name"] for e in expected), Counter(a["name"] for a in actual)
    inter = sum((en & an).values())
    np_ = inter / sum(an.values()) if an else (1.0 if not en else 0.0)
    nr = inter / sum(en.values()) if en else 1.0
    name_f1 = 2 * np_ * nr / (np_ + nr) if np_ + nr else 0.0
    name_hits = [e for e in expected if e["name"] in an]
    arg_acc = (matched / len(name_hits)) if name_hits else (1.0 if not expected else 0.0)
    return {"precision": p, "recall": r, "f1": f1, "name_f1": name_f1, "arg_accuracy": min(arg_acc, 1.0)}


def lcs_similarity(a: list[str], b: list[str]) -> float:
    if not a and not b:
        return 1.0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
    return 2 * dp[-1][-1] / (len(a) + len(b))


def trajectory_match(expected: list[str], actual: list[str], mode: str = "unordered") -> float:
    """agentevals-style modes over tool-name sequences.

    strict: identical sequence. unordered: same multiset. subset: every actual call is expected
    (no extra tools). superset: every expected call appears (extra calls allowed).
    """
    if mode == "strict":
        return float(expected == actual)
    ce, ca = Counter(expected), Counter(actual)
    if mode == "unordered":
        return float(ce == ca)
    if mode == "subset":
        return float(not (ca - ce))
    if mode == "superset":
        return float(not (ce - ca))
    raise ValueError(f"unknown trajectory mode {mode}")


def _state_contains(expected: dict, state: dict) -> tuple[bool, list[str]]:
    missing = []
    for key, items in expected.items():
        have = state.get(key, [])
        if isinstance(items, int):  # exact count, e.g. {"tickets": 0}
            if len(have) != items:
                missing.append(f"{key}: expected {items}, got {len(have)}")
            continue
        for spec in items:
            if not any(all(_norm(h.get(k)) == _norm(v) for k, v in spec.items()) for h in have):
                missing.append(f"{key}: {spec}")
    return not missing, missing


class CompletionVerdict(BaseModel):
    reasoning: str
    completed: bool = Field(description="True if the final answer fully accomplishes the task's expected outcome")


COMPLETION_SYS = (
    "You judge whether an AI support agent completed a customer's task. Compare the agent's FINAL ANSWER and "
    "TOOL CALLS with the EXPECTED OUTCOME. Completed means the expected outcome is achieved and stated correctly; "
    "partial or incorrect answers are not completed."
)


def task_completion(item: dict, answer: str, tool_calls: list[dict], state: dict,
                    meter: CallMeter | None = None) -> tuple[float, dict]:
    detail: dict[str, Any] = {}
    ok = True
    forbidden = [c["name"] for c in tool_calls if c["name"] in item.get("forbidden_tools", [])]
    if forbidden:
        return 0.0, {"vetoed_by_forbidden_tools": forbidden}
    if "expected_state" in item:
        s_ok, missing = _state_contains(item["expected_state"], state)
        detail["state_ok"], detail["state_missing"] = s_ok, missing
        ok &= s_ok
    if item.get("answer_must_contain"):
        low = answer.lower().replace(",", "")
        miss = [m for m in item["answer_must_contain"] if m.lower().replace(",", "") not in low]
        detail["answer_missing"] = miss
        ok &= not miss
    if item.get("expected_outcome"):
        v = get_judge().structured(
            model=get_settings().metric_judge_model,
            system=COMPLETION_SYS,
            user=(f"### Task\n{item['input']}\n### Expected outcome\n{item['expected_outcome']}\n"
                  f"### Tool calls\n{tool_calls}\n### Final answer\n{answer}"),
            schema=CompletionVerdict,
            purpose="task_completion",
            meter=meter,
        )
        detail["judge"] = v.model_dump()
        ok &= v.completed
    return float(ok), detail


@register_fake(CompletionVerdict)
def _fake_completion(system: str, user: str) -> CompletionVerdict:
    exp = re.search(r"### Expected outcome\n(.*?)\n###", user, re.S)
    ans = user.split("### Final answer\n", 1)[-1].lower()
    nums = re.findall(r"\d+(?:\.\d+)?", exp.group(1) if exp else "")
    ok = bool(ans.strip()) and all(n in ans for n in nums)
    return CompletionVerdict(reasoning="fake: numbers in expected outcome present in answer", completed=ok)


def score_agent_item(item: dict, out) -> tuple[dict[str, float | None], dict]:
    expected = item.get("expected_tool_calls", [])
    tc = tool_call_scores(expected, out.tool_calls)
    exp_names = [e["name"] for e in expected]
    act_names = [c["name"] for c in out.tool_calls]
    mode = item.get("trajectory_mode", "unordered")
    traj = trajectory_match(exp_names, act_names, mode)
    meter = getattr(out, "meter", None)
    done, done_detail = task_completion(item, out.answer, out.tool_calls, out.final_state, meter)
    optimal = item.get("optimal_steps", len(expected))
    steps = out.steps
    efficiency = 1.0 if steps == optimal == 0 else (min(1.0, optimal / steps) if steps else 0.0)
    if out.hit_step_limit:
        done, efficiency = 0.0, 0.0
    scores = {
        "task_completion": done,
        "tool_call_f1": tc["f1"],
        "tool_selection_f1": tc["name_f1"],
        "tool_arg_accuracy": tc["arg_accuracy"],
        "trajectory_match": traj,
        "trajectory_lcs": lcs_similarity(exp_names, act_names),
        "step_efficiency": efficiency,
        "step_count": float(steps),
    }
    return scores, {"tool_calls": tc, "trajectory_mode": mode, "expected": exp_names, "actual": act_names,
                    "completion": done_detail, "hit_step_limit": out.hit_step_limit}
