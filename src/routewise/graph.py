"""LangGraph wiring: after every agent, the router decides what happens next."""

import json
from collections.abc import Callable
from pathlib import Path

from .agents import AGENTS
from .router.base import Route, Router, state_features, state_text
from .state import ResearchState


def guard(route: Route, state: ResearchState, max_steps: int) -> Route:
    """Stop routes that can't make progress, whatever the router said."""
    has_draft = bool(state.get("draft"))
    if state.get("steps", 0) >= max_steps:
        return Route.DONE if has_draft else Route.WRITE
    if route == Route.DONE and not has_draft:
        return Route.WRITE
    if route == Route.FACTCHECK and not has_draft:
        return Route.WRITE
    if route == Route.FACTCHECK and state.get("checked"):  # this draft was already checked
        return Route.WRITE if state.get("issues") else Route.DONE
    if route == Route.READ and not any(not s["read"] for s in state.get("sources", [])):
        return Route.SEARCH
    return route


def build_graph(
    router: Router,
    max_steps: int = 10,
    log_path: Path | None = None,
    agents: dict[str, Callable] | None = None,
):
    from langgraph.graph import END, StateGraph

    agents = agents or AGENTS

    def decide(state: ResearchState) -> dict:
        steps = state.get("steps", 0)
        chosen = router.route(state) if steps < max_steps else Route.DONE
        decided_by_router = getattr(router, "last_source", router.name) == router.name
        if log_path is not None and steps < max_steps and decided_by_router:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as f:
                record = {
                    "question": state["question"],
                    "state_text": state_text(state),
                    "features": state_features(state),
                    "route": chosen.value,
                }
                f.write(json.dumps(record) + "\n")
        route = guard(chosen, state, max_steps)
        return {
            "next": route.value,
            "steps": steps + 1,
            "history": state.get("history", []) + [route.value],
        }

    graph = StateGraph(ResearchState)
    graph.add_node("decide", decide)
    for name, agent in agents.items():
        graph.add_node(name, agent)
        graph.add_edge(name, "decide")
    graph.set_entry_point("decide")
    graph.add_conditional_edges(
        "decide", lambda s: s["next"], {**{name: name for name in agents}, "done": END}
    )
    return graph.compile()
