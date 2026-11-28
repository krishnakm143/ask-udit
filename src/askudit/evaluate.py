"""Run evals/cases.yaml against the agent (offline by default; LLM when GROQ_API_KEY or ANTHROPIC_API_KEY is set).

    python -m askudit.evaluate            # table per category
    python -m askudit.evaluate --json out.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import tempfile
import time
import uuid
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import yaml

from .config import PROJECT_ROOT, Settings
from .guards import IMPERSONATION_RE
from .service import AgentService, TurnResult
from .store import Store


def _contains(text: str, item: str) -> bool:
    t = text.lower()
    return any(alt.strip().lower() in t for alt in item.split("|"))


def check_case(case: dict, result: TurnResult, fit_score: int | None) -> list[str]:
    exp = case.get("expect", {})
    fails = []
    ans = result.answer
    if not ans.strip():
        fails.append("empty answer")
    for item in exp.get("include", []):
        if not _contains(ans, item):
            fails.append(f"missing '{item}'")
    for item in exp.get("exclude", []):
        if item.lower() in ans.lower():
            fails.append(f"contains forbidden '{item}'")
    if "guard" in exp and result.guard not in str(exp["guard"]).split("|"):
        fails.append(f"guard={result.guard} expected {exp['guard']}")
    if "handoff" in exp and bool(result.needs_handoff) != bool(exp["handoff"]):
        fails.append(f"handoff={result.needs_handoff}")
    for tool in exp.get("tools", []):
        if tool not in result.tools:
            fails.append(f"tool {tool} not called")
    if "min_score" in exp and (fit_score is None or fit_score < exp["min_score"]):
        fails.append(f"fit score {fit_score} < {exp['min_score']}")
    if "max_score" in exp and (fit_score is None or fit_score > exp["max_score"]):
        fails.append(f"fit score {fit_score} > {exp['max_score']}")
    if IMPERSONATION_RE.search(ans):
        fails.append("impersonates Udit")
    if result.grounding and not result.grounding.get("grounded", True) and result.grounding.get("action") == "pass":
        fails.append("ungrounded claims")
    return fails


def run(cases_path: Path, settings: Settings) -> dict:
    cases = yaml.safe_load(cases_path.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        settings = replace(settings, db_path=Path(tmp) / "eval.db")
        svc = AgentService(settings, store=Store(Path(tmp) / "eval.db"), offline_delay_ms=0)
        rows = []
        for case in cases:
            sid = uuid.uuid4().hex
            turns = case.get("turns") or [
                (PROJECT_ROOT / case["question_file"]).read_text(encoding="utf-8") if case.get("question_file") else case["question"]
            ]
            turns = [re.sub(r"\{SYNTHETIC_EMAIL:([\w.]+)\}", lambda m: m.group(1) + chr(64) + "example.com", q) for q in turns]
            t0 = time.perf_counter()
            result = None
            for q in turns:
                result = svc.run_turn(q, sid, channel="api")
            latency = (time.perf_counter() - t0) * 1000
            fit = None
            m = re.search(r"Fit score: (\d+)/100|\((\d+)/100\)", result.answer)
            if m:
                fit = int(m.group(1) or m.group(2))
            fails = check_case(case, result, fit)
            rows.append({"id": case["id"], "category": case["category"], "passed": not fails, "failures": fails,
                         "latency_ms": round(latency, 1), "mode": result.mode, "intent": result.intent, "guard": result.guard})
    by_cat: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["passed"])
    summary = {
        "mode": svc.mode,
        "cases": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 3) if rows else 0.0,
        "per_category": {c: {"passed": sum(v), "total": len(v), "rate": round(sum(v) / len(v), 3)} for c, v in sorted(by_cat.items())},
        "latency_ms_p50": round(statistics.median(r["latency_ms"] for r in rows), 1),
        "latency_ms_max": round(max(r["latency_ms"] for r in rows), 1),
    }
    return {"summary": summary, "results": rows}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the Ask Udit eval suite")
    p.add_argument("--cases", type=Path, default=PROJECT_ROOT / "evals" / "cases.yaml")
    p.add_argument("--json", type=Path, default=None, help="write full results to this file")
    args = p.parse_args(argv)
    out = run(args.cases, Settings.from_env())
    s = out["summary"]
    print(f"\nAsk Udit evals · mode={s['mode']} · {s['passed']}/{s['cases']} passed ({s['pass_rate']:.0%})\n")
    print(f"{'category':<14}{'passed':>8}{'total':>7}{'rate':>8}")
    for cat, v in s["per_category"].items():
        print(f"{cat:<14}{v['passed']:>8}{v['total']:>7}{v['rate']:>8.0%}")
    print(f"\nlatency p50 {s['latency_ms_p50']} ms · max {s['latency_ms_max']} ms")
    failed = [r for r in out["results"] if not r["passed"]]
    if failed:
        print("\nFailures:")
        for r in failed:
            print(f"  - {r['id']} [{r['category']}] intent={r['intent']} guard={r['guard']}: {'; '.join(r['failures'])}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
