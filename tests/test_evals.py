import pytest

from evals.run_evals import citation_validity, summarize


def test_citation_validity():
    assert citation_validity("A [1]. B [2]. C [9].", n_sources=2) == 2 / 3
    assert citation_validity("no citations", n_sources=5) == 0.0


def test_summarize_counts_errors_as_failures():
    rows = [
        {"score": 5, "success": True, "citation_validity": 1.0, "steps": 5, "latency_s": 10,
         "llm_calls": 8, "cost_usd": 0.01},
        {"id": "x", "error": "boom", "score": 1, "success": False},
    ]
    s = summarize(rows)
    assert s["n"] == 2 and s["errors"] == 1
    assert s["success_rate"] == 0.5
    assert s["mean_steps"] == 5


def test_quota_stop_keeps_finished_work_and_is_never_scored(monkeypatch, tmp_path):
    import litellm

    from evals import run_evals

    asked, graded = [], []
    quota = litellm.RateLimitError("daily limit", llm_provider="x", model="m")

    def research(question, router):
        asked.append(question)
        if asked == ["one", "two"]:
            raise quota
        return {"draft": "A [1].", "sources": [{}], "history": ["done"], "latency_s": 1,
                "llm_calls": 2, "cost_usd": 0.0, "models": {"m": 2}}

    def judge(question, report):
        graded.append(question)
        if graded == ["one", "two"]:
            raise quota
        return 5, "5 good"

    monkeypatch.setattr(run_evals, "research", research)
    monkeypatch.setattr(run_evals, "judge", judge)
    questions = [{"id": "a", "question": "one"}, {"id": "b", "question": "two"}]
    out = tmp_path / "rule.jsonl"

    with pytest.raises(litellm.RateLimitError):  # quota ends while answering
        run_evals.run_all(questions, "rule", out)
    assert list(run_evals.load_results(out)) == ["a"]
    with pytest.raises(litellm.RateLimitError):  # quota ends while grading
        run_evals.run_all(questions, "rule", out)
    rows = run_evals.run_all(questions, "rule", out)

    assert [r["score"] for r in rows] == [5, 5]
    assert asked == ["one", "two", "two"]  # answered questions are not paid for twice
