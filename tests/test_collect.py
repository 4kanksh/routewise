import json

import litellm
import pytest

import routewise.llm
import routewise.run
from training import generate_questions as gq


def test_generate_gives_the_number_asked_for_with_topics_mixed(monkeypatch):
    reply = "\n".join(f"{i}. Question {i}?" for i in range(1, 12))
    monkeypatch.setattr(routewise.llm, "complete", lambda *a, **k: reply)
    questions = gq.generate(150)
    assert len(questions) == len({q["id"] for q in questions}) == 150
    assert {q["topic"] for q in questions[: len(gq.TOPICS)]} == set(gq.TOPICS)


def test_quota_stop_resumes_without_skipping_or_repeating(monkeypatch, tmp_path):
    asked = []

    def research(question, router):
        asked.append(question)
        if asked == ["one", "two"]:
            raise litellm.RateLimitError("daily limit", llm_provider="x", model="m")
        if question == "three":
            raise ValueError("bad page")
        return {"history": ["done"]}

    monkeypatch.setattr(routewise.run, "research", research)
    path = tmp_path / "q.jsonl"
    rows = [{"id": q, "question": q} for q in ("one", "two", "three", "four")]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    with pytest.raises(litellm.RateLimitError):
        gq.run_all(path)
    gq.run_all(path, limit=3)
    assert asked[-1] == "three"
    gq.run_all(path)
    gq.run_all(path)  # nothing left
    assert asked == ["one", "two", "two", "three", "four"]
