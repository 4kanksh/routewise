"""Agent tests with the LLM, search and fetching replaced by fakes, so they run offline in CI."""

from routewise import agents


def test_search_agent_dedupes_and_caps_sources(monkeypatch):
    monkeypatch.setattr(agents, "complete", lambda *a, **k: "lora memory\n- lora paper\n3. x")
    hits = [{"href": f"https://e.com/{i}", "title": f"t{i}", "body": "b"} for i in range(3)]
    hits_with_junk = hits + [{"href": "/go/v1/redirect", "title": "r", "body": "b"}]
    monkeypatch.setattr(agents, "web_search", lambda q, n: hits_with_junk)  # same for every query

    out = agents.search_agent({"question": "What is LoRA?"})

    assert len(out["queries"]) == 3
    assert [s["url"] for s in out["sources"]] == [h["href"] for h in hits]
    assert not any(s["read"] for s in out["sources"])


def test_search_agent_falls_back_to_the_question_when_no_queries_come_back(monkeypatch):
    monkeypatch.setattr(agents, "complete", lambda *a, **k: "")
    searched = []
    monkeypatch.setattr(agents, "web_search", lambda q, n: searched.append(q) or [])
    out = agents.search_agent({"question": "What is LoRA?"})
    assert searched == ["What is LoRA?"] and out["queries"] == ["What is LoRA?"]


def test_read_agent_cites_source_numbers_and_skips_irrelevant(monkeypatch):
    notes = "Here are 2 points:\n- LoRA freezes base weights\n- adds low-rank matrices"
    replies = iter([notes, "NONE"])
    monkeypatch.setattr(agents, "complete", lambda *a, **k: next(replies))
    monkeypatch.setattr(agents, "fetch_text", lambda url: "page text")
    state = {
        "question": "q",
        "sources": [
            {"url": "a", "title": "A", "snippet": "", "read": True},
            {"url": "b", "title": "B", "snippet": "", "read": False},
            {"url": "c", "title": "C", "snippet": "", "read": False},
        ],
    }

    out = agents.read_agent(state)

    assert out["notes"] == ["[2] LoRA freezes base weights", "[2] adds low-rank matrices"]
    assert all(s["read"] for s in out["sources"])
    assert state["sources"][1]["read"] is False  # input state not mutated


def test_write_then_factcheck(monkeypatch):
    monkeypatch.setattr(agents, "complete", lambda *a, **k: "LoRA is cheap [1].")
    out = agents.write_agent({"question": "q", "notes": ["[1] cheap"], "issues": ["old"]})
    assert out == {"draft": "LoRA is cheap [1].", "checked": False, "issues": []}

    monkeypatch.setattr(agents, "complete", lambda *a, **k: "- claim 1 cites [3], not in notes")
    out = agents.factcheck_agent({"notes": ["[1] cheap"], "draft": "x [3]"})
    assert out == {"checked": True, "issues": ["claim 1 cites [3], not in notes"]}

    monkeypatch.setattr(agents, "complete", lambda *a, **k: "OK")
    assert agents.factcheck_agent({"draft": "x"})["issues"] == []


def test_queries_lose_typographic_characters_the_search_backend_cannot_match():
    from routewise.agents import clean_query

    assert clean_query('"LoRA vs full fine\u2011tuning \u2014 GPU\u00a0memory"') == (
        "LoRA vs full fine-tuning - GPU memory"
    )


def test_reports_use_one_citation_style(monkeypatch):
    draft = "Cold【1†L1-L2】【12†L4-L5】. Fast [1,4, 7]. Plain [2]. List [a, b]."
    monkeypatch.setattr(agents, "complete", lambda *a, **k: draft)
    out = agents.write_agent({"question": "q", "notes": []})
    assert out["draft"] == "Cold[1][12]. Fast [1][4][7]. Plain [2]. List [a, b]."
