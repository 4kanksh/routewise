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
