"""Generate varied research questions for collecting router training data, then run them.

    python training/generate_questions.py --n 150 --out data/train_questions.jsonl
    python training/generate_questions.py --run data/train_questions.jsonl

Running with the LLM router appends every routing decision to logs/routes.jsonl. If the API quota
runs out, run the same command again to continue with the questions that are left.
Keep these questions separate from evals/questions.jsonl so the eval set stays unseen.
"""

import argparse
import json
import math
import sys
from itertools import zip_longest
from pathlib import Path

PAUSED = 75  # exit code when every model is out of quota

TOPICS = [
    "machine learning", "medicine", "climate", "space", "economics", "history", "programming",
    "law", "sports science", "nutrition", "energy", "psychology", "cybersecurity", "biology",
    "education", "urban planning", "finance", "materials science", "linguistics", "agriculture",
]


def generate(n: int) -> list[dict]:
    from routewise.llm import complete

    per_topic = math.ceil(n / len(TOPICS))
    by_topic = []
    for topic in TOPICS:
        reply = complete(
            f"Write {per_topic} different research questions about {topic} that need several web "
            "sources to answer well. Mix easy and hard, broad and specific. One per line, no "
            "numbering.",
            max_tokens=60 * per_topic,
        )
        lines = [line.strip(" -*0123456789.)\t") for line in reply.splitlines()]
        by_topic.append([(topic, q) for q in lines if q.endswith("?")][:per_topic])
    # One question from each topic in turn, so stopping early still leaves a varied set.
    mixed = [pair for turn in zip_longest(*by_topic) for pair in turn if pair]
    return [{"id": f"t{i:04d}", "question": q, "topic": t} for i, (t, q) in enumerate(mixed[:n])]


def run_all(path: Path, limit: int | None = None) -> None:
    """Run the questions not finished yet. Running out of quota is raised, not skipped."""
    from routewise.llm import provider_unavailable
    from routewise.run import research

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    lines = lines[:limit]
    done_path = path.with_suffix(".done")
    done = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()
    for i, q in enumerate(lines, start=1):
        if q["id"] in done:
            continue
        try:
            res = research(q["question"], "llm")
            print(f"[{i}/{len(lines)}] {' > '.join(res.get('history', []))}", flush=True)
        except Exception as e:  # noqa: BLE001 - one failed question shouldn't stop the rest
            if provider_unavailable(e):
                raise
            print(f"[{i}/{len(lines)}] failed: {e!r}", flush=True)
        with done_path.open("a", encoding="utf-8") as f:
            f.write(q["id"] + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--out", default="data/train_questions.jsonl")
    parser.add_argument("--run", help="run every question in this file with the LLM router")
    parser.add_argument("--limit", type=int, help="with --run, stop after this many questions")
    args = parser.parse_args()
    if args.run:
        from routewise.llm import provider_unavailable

        try:
            run_all(Path(args.run), args.limit)
        except Exception as e:
            if not provider_unavailable(e):
                raise
            print(f"Paused: no model available ({type(e).__name__}). Run again later to continue.")
            sys.exit(PAUSED)
        return
    questions = generate(args.n)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")
    print(f"wrote {len(questions)} questions to {out}")


if __name__ == "__main__":
    main()
