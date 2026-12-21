"""Generate varied research questions for collecting router training data, then run them.

    python training/generate_questions.py --n 300 --out data/train_questions.jsonl
    python training/generate_questions.py --run data/train_questions.jsonl

Running with the LLM router appends every routing decision to logs/routes.jsonl.
Keep these questions separate from evals/questions.jsonl so the eval set stays unseen.
"""

import argparse
import json
from pathlib import Path

TOPICS = [
    "machine learning", "medicine", "climate", "space", "economics", "history", "programming",
    "law", "sports science", "nutrition", "energy", "psychology", "cybersecurity", "biology",
    "education", "urban planning", "finance", "materials science", "linguistics", "agriculture",
]


def generate(n: int) -> list[dict]:
    from routewise.llm import complete

    per_topic = max(1, n // len(TOPICS))
    questions = []
    for topic in TOPICS:
        reply = complete(
            f"Write {per_topic} different research questions about {topic} that need several web "
            "sources to answer well. Mix easy and hard, broad and specific. One per line, no "
            "numbering.",
            max_tokens=60 * per_topic,
        )
        for line in reply.splitlines():
            q = line.strip(" -*0123456789.)\t")
            if q.endswith("?"):
                questions.append({"id": f"t{len(questions):04d}", "question": q, "topic": topic})
    return questions[:n]


def run_all(path: Path) -> None:
    from routewise.run import research

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for i, q in enumerate(lines, start=1):
        try:
            res = research(q["question"], "llm")
            print(f"[{i}/{len(lines)}] {' > '.join(res.get('history', []))}")
        except Exception as e:  # noqa: BLE001 - keep collecting on failures
            print(f"[{i}/{len(lines)}] failed: {e!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--out", default="data/train_questions.jsonl")
    parser.add_argument("--run", help="run every question in this file with the LLM router")
    args = parser.parse_args()
    if args.run:
        run_all(Path(args.run))
        return
    questions = generate(args.n)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")
    print(f"wrote {len(questions)} questions to {out}")


if __name__ == "__main__":
    main()
