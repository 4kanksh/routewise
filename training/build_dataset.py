"""Turn the LLM router's logged decisions into train/val/test sets for the small router.

    python training/build_dataset.py --log logs/routes.jsonl --out data/router

Splits by question, not by row: every decision from one question lands in the same split, so the
test set measures the router on questions it has never seen. Questions from the end-to-end eval set
are left out, so that eval stays unseen too.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(path: Path) -> list[dict]:
    rows, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["state_text"], row["route"])
        if key not in seen:
            seen.add(key)
            rows.append(row)
    return rows


def drop_questions(rows: list[dict], path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    held_out = {json.loads(line)["question"].strip() for line in lines if line.strip()}
    return [r for r in rows if r["question"].strip() not in held_out]


def split_by_question(rows: list[dict], seed: int, val: float, test: float) -> dict[str, list]:
    by_question = defaultdict(list)
    for row in rows:
        by_question[row["question"]].append(row)
    questions = sorted(by_question)
    random.Random(seed).shuffle(questions)
    n_test, n_val = round(len(questions) * test), round(len(questions) * val)
    groups = {
        "test": questions[:n_test],
        "val": questions[n_test : n_test + n_val],
        "train": questions[n_test + n_val :],
    }
    return {name: [r for q in qs for r in by_question[q]] for name, qs in groups.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="logs/routes.jsonl")
    parser.add_argument("--out", default="data/router")
    parser.add_argument("--exclude", default="evals/questions.jsonl")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()

    rows = drop_questions(load_rows(Path(args.log)), Path(args.exclude))
    splits = split_by_question(rows, args.seed, args.val, args.test)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in items:
                record = {"text": r["state_text"], "label": r["route"], "features": r["features"],
                          "question": r["question"]}
                f.write(json.dumps(record) + "\n")
        counts = Counter(r["route"] for r in items)
        n_questions = len({r["question"] for r in items})
        print(f"{name}: {len(items)} rows, {n_questions} questions, {dict(counts)}")


if __name__ == "__main__":
    main()
