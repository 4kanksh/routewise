"""The four worker agents. Each reads the state and returns only the fields it changes."""

import logging
import re

from .config import settings
from .llm import complete
from .state import ResearchState, Source

log = logging.getLogger(__name__)

MAX_SOURCES = 12
RESULTS_PER_QUERY = 4
READ_PER_STEP = 3
PAGE_CHARS = 6000


def _bullets(text: str) -> list[str]:
    return [line.strip(" -*•\t") for line in text.splitlines() if line.strip(" -*•\t")]


def _notes(state: ResearchState) -> str:
    return "\n".join(state.get("notes", [])) or "(none yet)"


def web_search(query: str, max_results: int) -> list[dict]:
    from ddgs import DDGS

    try:
        return DDGS().text(query, max_results=max_results) or []
    except Exception as e:  # noqa: BLE001 - search outages should not crash a run
        log.warning("search failed for %r: %s", query, e)
        return []


def fetch_text(url: str) -> str | None:
    import trafilatura

    page = trafilatura.fetch_url(url)
    return trafilatura.extract(page) if page else None


# Models often write typographic dashes and quotes; the search backend finds nothing for them.
_ASCII = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
                        "\u2014": "-", "\u2212": "-", "\u2018": "'", "\u2019": "'",
                        "\u201c": "", "\u201d": "", "\u00a0": " ", "\u202f": " "})


def clean_query(query: str) -> str:
    return " ".join(query.translate(_ASCII).strip('"').split())


def search_agent(state: ResearchState) -> dict:
    reply = complete(
        "Write 3 web search queries that would find sources for this question, covering what "
        "the notes don't answer yet. One query per line, no numbering, no quotes.\n\n"
        f"Question: {state['question']}\n\nNotes so far:\n{_notes(state)}",
        max_tokens=150,
    )
    queries = [q for q in map(clean_query, _bullets(reply)) if q][:3] or [state["question"]]
    sources: list[Source] = list(state.get("sources", []))
    seen = {s["url"] for s in sources}
    for query in queries:
        for r in web_search(query, RESULTS_PER_QUERY):
            url = r.get("href") or ""
            # Some search backends return relative redirect links ("/go/v1/..."): unreadable.
            if not url.startswith(("http://", "https://")):
                continue
            if url not in seen and len(sources) < MAX_SOURCES:
                seen.add(url)
                sources.append(
                    {"url": url, "title": r.get("title", ""), "snippet": r.get("body", ""),
                     "read": False}
                )
    return {"queries": state.get("queries", []) + queries, "sources": sources}


def read_agent(state: ResearchState) -> dict:
    sources = [dict(s) for s in state.get("sources", [])]
    notes = list(state.get("notes", []))
    read = 0
    for n, source in enumerate(sources, start=1):
        if source["read"] or read >= READ_PER_STEP:
            continue
        source["read"] = True
        read += 1
        text = fetch_text(source["url"]) or source["snippet"]
        reply = complete(
            "Take notes from this source that help answer the question: up to 5 short factual "
            "bullet points. If nothing is relevant, reply NONE.\n\n"
            f"Question: {state['question']}\n\nSource: {source['title']}\n{text[:PAGE_CHARS]}",
            max_tokens=300,
            model=settings.notes_model,
        )
        if reply.strip().upper().startswith("NONE"):
            continue
        # Small models like to announce their list ("Here are 5 bullet points:").
        notes += [f"[{n}] {b}" for b in _bullets(reply) if not b.endswith(":")]
    return {"sources": sources, "notes": notes}


def plain_citations(text: str) -> str:
    """Turn the other citation styles models use, 【1†L1-L2】 and [1,4], into [1] and [1][4]."""
    text = re.sub(r"【(\d+)[^】]*】", r"[\1]", text)
    return re.sub(
        r"\[(\d+(?:\s*,\s*\d+)+)\]",
        lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))),
        text,
    )


def write_agent(state: ResearchState) -> dict:
    issues = state.get("issues", [])
    fix = ""
    if issues:
        fix = "\n\nFix these problems found in the previous draft:\n" + "\n".join(issues)
    draft = complete(
        "Write a concise research report (under 400 words) that answers the question using only "
        "the notes. Put the source number in brackets, like [2], after each claim. Say plainly "
        f"what the notes do not cover.{fix}\n\n"
        f"Question: {state['question']}\n\nNotes:\n{_notes(state)}",
        max_tokens=900,
    )
    return {"draft": plain_citations(draft), "checked": False, "issues": []}


def factcheck_agent(state: ResearchState) -> dict:
    reply = complete(
        "Check the draft against the notes. List each claim the notes do not support, or that "
        "cites the wrong [n], one per line. If every claim is supported, reply OK.\n\n"
        f"Notes:\n{_notes(state)}\n\nDraft:\n{state.get('draft', '')}",
        max_tokens=400,
    )
    issues = [] if reply.strip().upper().startswith("OK") else _bullets(reply)
    return {"checked": True, "issues": issues}


AGENTS = {
    "search": search_agent,
    "read": read_agent,
    "write": write_agent,
    "factcheck": factcheck_agent,
}
