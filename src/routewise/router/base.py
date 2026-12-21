"""What every router shares: the routes, and the exact view of the state that routers see.

The LLM router and the small router read the same text from state_text(), and the LLM router's
decisions on that text become the small router's training data. Change state_text() and you must
regenerate the dataset.
"""

import re
from enum import StrEnum
from typing import Protocol

from ..state import ResearchState


class Route(StrEnum):
    SEARCH = "search"
    READ = "read"
    WRITE = "write"
    FACTCHECK = "factcheck"
    DONE = "done"


ROUTES = [r.value for r in Route]


class Router(Protocol):
    name: str

    def route(self, state: ResearchState) -> Route: ...


def state_features(state: ResearchState) -> dict:
    sources = state.get("sources", [])
    return {
        "steps": state.get("steps", 0),
        "history": list(state.get("history", [])),
        "n_sources": len(sources),
        "n_unread": sum(1 for s in sources if not s["read"]),
        "n_notes": len(state.get("notes", [])),
        "has_draft": bool(state.get("draft")),
        "checked": bool(state.get("checked")),
        "n_issues": len(state.get("issues", [])),
    }


def state_text(state: ResearchState, max_notes: int = 6, max_chars: int = 160) -> str:
    """A compact text summary: counts plus the content a router needs to judge 'is this enough?'."""
    f = state_features(state)
    draft = "yes" if f["has_draft"] else "no"
    checked = "yes" if f["checked"] else "no"
    notes = state.get("notes", [])[-max_notes:]
    issues = state.get("issues", [])[:3]
    lines = [
        f"question: {state.get('question', '')}",
        f"steps: {f['steps']} | history: {' > '.join(f['history']) or 'none'}",
        f"sources: {f['n_sources']} ({f['n_unread']} unread) | notes: {f['n_notes']}",
        f"draft: {draft} | fact-checked: {checked} | open issues: {f['n_issues']}",
    ]
    lines += [f"note: {n[:max_chars]}" for n in notes]
    lines += [f"issue: {i[:max_chars]}" for i in issues]
    return "\n".join(lines)


def parse_route(text: str) -> Route | None:
    """Pull the first route word out of a model's reply, ignoring punctuation and markdown."""
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in ROUTES:
            return Route(word)
    return None
