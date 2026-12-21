from routewise.router.base import Route, parse_route, state_features, state_text
from routewise.router.rule_router import MIN_NOTES, RuleRouter


def src(read: bool) -> dict:
    return {"url": "https://example.com", "title": "t", "snippet": "s", "read": read}


def test_parse_route_ignores_noise():
    assert parse_route("Search.") == Route.SEARCH
    assert parse_route("**factcheck**") == Route.FACTCHECK
    assert parse_route("I think we are done") == Route.DONE
    assert parse_route("banana") is None
    assert parse_route("") is None


def test_rule_router_walks_the_full_loop():
    r = RuleRouter()
    state = {"question": "q"}
    assert r.route(state) == Route.SEARCH

    state["sources"] = [src(False), src(False)]
    assert r.route(state) == Route.READ

    state["sources"] = [src(True), src(True)]
    state["notes"] = ["[1] a"]
    assert r.route(state) == Route.SEARCH  # read everything, still not enough notes

    state["notes"] = ["[1] a"] * MIN_NOTES
    assert r.route(state) == Route.WRITE

    state["draft"] = "report"
    assert r.route(state) == Route.FACTCHECK

    state["checked"], state["issues"] = True, ["claim 2 is unsupported"]
    assert r.route(state) == Route.WRITE

    state["issues"] = []
    assert r.route(state) == Route.DONE


def test_state_text_shows_what_the_router_needs():
    state = {
        "question": "What is LoRA?",
        "sources": [src(True), src(False)],
        "notes": ["[1] LoRA adds low-rank adapters"],
        "history": ["search", "read"],
        "steps": 2,
    }
    text = state_text(state)
    assert "What is LoRA?" in text
    assert "search > read" in text
    assert "2 (1 unread)" in text
    assert "low-rank adapters" in text
    assert state_features(state)["n_unread"] == 1
