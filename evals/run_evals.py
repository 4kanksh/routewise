"""End-to-end evaluation: run every question through the system and score the reports.

    python evals/run_evals.py --router llm
    python evals/run_evals.py --router small --limit 20

Metrics are logged to MLflow (run `mlflow ui` to compare routers) and saved to evals/results/.
"""

import argparse
import json
import re
import statistics
from pathlib import Path

from routewise.config import settings
from routewise.llm import complete
from routewise.run import research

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


def evaluate(question: dict, router: str) -> dict:
    try:
        res = research(question["question"], router)
    except Exception as e:  # noqa: BLE001 - one failed question shouldn't stop the eval
        return {"id": question["id"], "error": repr(e), "score": 1, "success": False}
    score, reason = judge(question["question"], res.get("draft", ""))
    return {
        "id": question["id"],
        "score": score,
        "success": score >= 4,
        "judge_reason": reason,
        "citation_validity": citation_validity(res.get("draft", ""), len(res.get("sources", []))),
        "steps": len(res.get("history", [])),
        "route": res.get("history", []),
        "latency_s": res["latency_s"],
        "llm_calls": res["llm_calls"],
        "cost_usd": res["cost_usd"],
    }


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
    args = parser.parse_args()

    lines = Path(args.questions).read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()][: args.limit]
    rows = []
    for i, q in enumerate(questions, start=1):
        rows.append(evaluate(q, args.router))
        print(f"[{i}/{len(questions)}] {q['id']} score={rows[-1]['score']}")
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))

    out = Path("evals/results") / f"{args.router}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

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
