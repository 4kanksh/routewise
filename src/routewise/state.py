"""The shared state that every agent reads and updates."""

from typing import TypedDict


class Source(TypedDict):
    url: str
    title: str
    snippet: str
    read: bool


class ResearchState(TypedDict, total=False):
    question: str
    queries: list[str]
    sources: list[Source]
    notes: list[str]  # each note starts with the [n] number of its source
    draft: str
    checked: bool  # has the current draft been fact-checked?
    issues: list[str]  # problems the fact-checker found in the current draft
    history: list[str]  # the route taken at each step
    steps: int
    next: str
