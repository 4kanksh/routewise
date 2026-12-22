"""End-to-end evaluation: run every question through the system and score the reports.

    python evals/run_evals.py --router llm
    python evals/run_evals.py --router small --limit 20

Metrics are logged to MLflow (run `mlflow ui` to compare routers) and saved to evals/results/.
Results are saved as they arrive: if the API quota runs out, run the same command again to continue.
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from routewise.config import settings
from routewise.llm import complete, provider_unavailable, start_meter
from routewise.run import research

PAUSED = 75  # exit code when every model is out of quota

JUDGE_PROMPT = """You are grading a research report. Score it from 1 to 5:
5 = fully answers the question, accurate, every claim cited
4 = answers the question well, minor gaps
3 = partly answers, or some claims uncited or doubtful
2 = mostly fails to answer
1 = wrong or empty

Question: {question}

Report:
{report}

Reply with the score as a single digit, then one sentence explaining it."""


def judge(question: str, report: str) -> tuple[int, str]:
    reply = complete(
        JUDGE_PROMPT.format(question=question, report=report),
        max_tokens=80,
        model=settings.judge_model,
    )
    match = re.search(r"[1-5]", reply)
    return (int(match.group()) if match else 1), reply.strip()


def citation_validity(draft: str, n_sources: int) -> float:
    """Share of [n] citations that point at a real source. 0 if the draft cites nothing."""
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", draft)]
    if not cited:
        return 0.0
    return sum(1 <= n <= n_sources for n in cited) / len(cited)


def run_question(question: dict, router: str) -> dict:
    """Answer one question. Running out of quota is raised, not scored as a bad answer."""
    try:
        res = research(question["question"], router)
    except Exception as e:  # noqa: BLE001 - one failed question shouldn't stop the eval
        if provider_unavailable(e):
            raise
        return {"id": question["id"], "error": repr(e), "score": 1, "success": False}
    draft = res.get("draft", "")
    return {
        "id": question["id"],
        "draft": draft,
        "citation_validity": citation_validity(draft, len(res.get("sources", []))),
        "steps": len(res.get("history", [])),
        "route": res.get("history", []),
        "latency_s": res["latency_s"],
        "llm_calls": res["llm_calls"],
        "cost_usd": res["cost_usd"],
        "models": res["models"],
    }


def grade(question: dict, row: dict) -> dict:
    meter = start_meter()
    score, reason = judge(question["question"], row["draft"])
    return {**row, "score": score, "success": score >= 4, "judge_reason": reason,
            "judge_models": meter.models}


def load_results(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, filter(str.strip, lines))}


def save_results(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows.values()), encoding="utf-8")
    tmp.replace(path)  # a crash mid-write can't damage earlier results


def run_all(questions: list[dict], router: str, out: Path) -> list[dict]:
    """Run and grade what's missing, saving after each step so a stopped eval can continue."""
    rows = load_results(out)
    for i, q in enumerate(questions, start=1):
        if q["id"] not in rows:
            rows[q["id"]] = run_question(q, router)
            save_results(out, rows)
        if "score" not in rows[q["id"]]:
            rows[q["id"]] = grade(q, rows[q["id"]])
            save_results(out, rows)
        print(f"[{i}/{len(questions)}] {q['id']} score={rows[q['id']]['score']}", flush=True)
    return [rows[q["id"]] for q in questions]


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]

    def mean(key: str, items: list[dict]) -> float:
        return round(statistics.mean(r[key] for r in items), 4) if items else 0.0

    return {
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "success_rate": mean("success", rows),
        "mean_score": mean("score", rows),
        "citation_validity": mean("citation_validity", ok),
        "mean_steps": mean("steps", ok),
        "mean_latency_s": mean("latency_s", ok),
        "mean_llm_calls": mean("llm_calls", ok),
        "mean_cost_usd": mean("cost_usd", ok),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--router", choices=["llm", "rule", "small"], default=settings.router)
    parser.add_argument("--questions", default="evals/questions.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--fresh", action="store_true", help="discard saved results first")
    args = parser.parse_args()

    lines = Path(args.questions).read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()][: args.limit]
    out = Path("evals/results") / f"{args.router}.jsonl"
    if args.fresh:
        out.unlink(missing_ok=True)
    try:
        rows = run_all(questions, args.router, out)
    except Exception as e:
        if not provider_unavailable(e):
            raise
        print(f"Paused: no model available ({type(e).__name__}). Run again later to continue.")
        sys.exit(PAUSED)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))

    import mlflow

    mlflow.set_experiment("routewise-evals")
    with mlflow.start_run(run_name=f"eval-{args.router}"):
        mlflow.log_params(
            {"router": args.router, "llm_model": settings.llm_model, "n_questions": len(rows)}
        )
        mlflow.log_metrics({k: v for k, v in summary.items() if k != "n"})
        mlflow.log_artifact(str(out))


if __name__ == "__main__":
    main()
