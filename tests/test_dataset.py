import json

from training.build_dataset import load_rows, split_by_question


def test_split_keeps_each_question_in_one_split(tmp_path):
    log = tmp_path / "routes.jsonl"
    rows = []
    for q in range(20):
        for step in range(4):
            rows.append({"question": f"q{q}", "state_text": f"q{q} step {step}",
                         "features": {}, "route": "search"})
    rows.append(rows[0])  # exact duplicate is dropped
    log.write_text("\n".join(json.dumps(r) for r in rows))

    loaded = load_rows(log)
    splits = split_by_question(loaded, seed=0, val=0.1, test=0.1)

    assert len(loaded) == 80
    assert sum(len(s) for s in splits.values()) == 80
    questions = {name: {r["question"] for r in s} for name, s in splits.items()}
    assert len(questions["test"]) == 2 and len(questions["val"]) == 2
    assert not questions["test"] & questions["train"]
    assert not questions["val"] & questions["train"]
