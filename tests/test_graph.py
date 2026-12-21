"""Run the real LangGraph wiring with fake agents and the rule router: no network, no LLM."""

import json

import pytest

from routewise.graph import build_graph, guard
from routewise.router.base import Route
from routewise.router.rule_router import MIN_NOTES, RuleRouter

pytest.importorskip("langgraph")


def fake_agents():
    def search(s):
        src = {"url": "u", "title": "t", "snippet": "", "read": False}
        return {"sources": s.get("sources", []) + [src]}

    def read(s):
        sources = [dict(x, read=True) for x in s["sources"]]
        return {"sources": sources, "notes": s.get("notes", []) + ["[1] fact"] * MIN_NOTES}

    return {
        "search": search,
        "read": read,
        "write": lambda s: {"draft": "report [1]", "checked": False, "issues": []},
        "factcheck": lambda s: {"checked": True, "issues": []},
    }


def test_graph_runs_full_loop_and_logs_decisions(tmp_path):
    log = tmp_path / "routes.jsonl"
    graph = build_graph(RuleRouter(), max_steps=10, log_path=log, agents=fake_agents())

    out = graph.invoke({"question": "q"})

    assert out["history"] == ["search", "read", "write", "factcheck", "done"]
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["route"] for r in rows] == out["history"]
    assert "question: q" in rows[0]["state_text"]


def test_step_cap_always_terminates():
    class AlwaysSearch:
        name = "stuck"

        def route(self, state):
            return Route.SEARCH

    graph = build_graph(AlwaysSearch(), max_steps=4, agents=fake_agents())
    out = graph.invoke({"question": "q"}, {"recursion_limit": 20})
    assert out["history"][-2:] == ["write", "done"]


def test_guard_blocks_impossible_routes():
    assert guard(Route.DONE, {}, 10) == Route.WRITE
    assert guard(Route.FACTCHECK, {}, 10) == Route.WRITE
    assert guard(Route.READ, {"sources": []}, 10) == Route.SEARCH
    assert guard(Route.SEARCH, {"steps": 10, "draft": "d"}, 10) == Route.DONE
