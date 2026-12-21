"""Compare routers on held-out decisions: how often each agrees with the LLM router's label.

    python training/eval_router.py --model models/router

Reports accuracy, macro-F1, per-route F1 and latency for the rule baseline and the small model.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from routewise.router.base import ROUTES
from routewise.router.rule_router import RuleRouter


def score(labels: list[str], preds: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    per_route = f1_score(labels, preds, labels=ROUTES, average=None, zero_division=0)
    return {
        "accuracy": round(accuracy_score(labels, preds), 4),
        "macro_f1": round(f1_score(labels, preds, labels=ROUTES, average="macro",
                                   zero_division=0), 4),
        "f1_per_route": {r: round(float(f), 4) for r, f in zip(ROUTES, per_route, strict=True)},
    }


def timed(fn, items) -> tuple[list[str], float]:
    preds, times = [], []
    for item in items:
        start = time.perf_counter()
        preds.append(str(fn(item)))
        times.append((time.perf_counter() - start) * 1000)
    return preds, round(statistics.median(times), 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", default="data/router/test.jsonl")
    parser.add_argument("--model", default="models/router")
    args = parser.parse_args()

    lines = Path(args.test).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    labels = [r["label"] for r in rows]
    results = {}

    preds, ms = timed(lambda r: RuleRouter.route_features(r["features"]).value, rows)
    results["rule"] = {**score(labels, preds), "median_latency_ms": ms}

    from routewise.router.small_router import SmallRouter

    small = SmallRouter(args.model)
    preds, ms = timed(lambda r: (small.predict(r["text"])[0] or "write"), rows)
    results["small"] = {**score(labels, preds), "median_latency_ms": ms}

    print(json.dumps(results, indent=2))

    import mlflow

    mlflow.set_experiment("routewise-router")
    with mlflow.start_run(run_name="router-comparison"):
        mlflow.log_params({"model": args.model, "test_rows": len(rows)})
        for name, res in results.items():
            mlflow.log_metrics({f"{name}_accuracy": res["accuracy"],
                                f"{name}_macro_f1": res["macro_f1"],
                                f"{name}_median_latency_ms": res["median_latency_ms"]})
        mlflow.log_dict(results, "router_comparison.json")


if __name__ == "__main__":
    main()
