"""Run one research question end to end.  Usage: python -m routewise.run "your question" """

import argparse
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from .config import settings
from .graph import build_graph
from .llm import start_meter
from .router.base import Router


@lru_cache
def make_router(kind: str) -> Router:
    if kind == "llm":
        from .router.llm_router import LLMRouter

        return LLMRouter()
    if kind == "rule":
        from .router.rule_router import RuleRouter

        return RuleRouter()
    if kind == "small":
        from .router.small_router import SmallRouter

        return SmallRouter(settings.small_router_id)
    raise ValueError(f"unknown router {kind!r}; use llm, rule or small")


def format_report(state: dict) -> str:
    draft = state.get("draft") or "No report was written."
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", draft)})
    sources = state.get("sources", [])
    refs = [f"[{n}] [{sources[n - 1]['title'] or sources[n - 1]['url']}]({sources[n - 1]['url']})"
            for n in cited if 1 <= n <= len(sources)]
    return draft + ("\n\n**Sources**\n\n" + "\n".join(f"- {r}" for r in refs) if refs else "")


def research(
    question: str,
    router_kind: str | None = None,
    on_update: Callable[[dict], None] | None = None,
) -> dict:
    """Answer one question. `on_update`, if given, receives the state after every step."""
    kind = router_kind or settings.router
    log_dir = Path(settings.log_dir)
    # Only the LLM router's decisions are logged: they are the small router's training labels.
    graph = build_graph(
        make_router(kind),
        settings.max_steps,
        log_path=log_dir / "routes.jsonl" if kind == "llm" else None,
    )
    meter = start_meter()
    start = time.perf_counter()
    state: dict = {}
    for state in graph.stream(
        {"question": question},
        {"recursion_limit": 2 * settings.max_steps + 5},
        stream_mode="values",
    ):
        if on_update is not None:
            on_update(state)
    result = {
        **state,
        "router": kind,
        "report": format_report(state),
        "latency_s": round(time.perf_counter() - start, 2),
        "llm_calls": meter.calls,
        "tokens": meter.tokens,
        "cost_usd": meter.cost_usd,
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "runs.jsonl").open("a", encoding="utf-8") as f:
        summary = {k: result[k] for k in ("router", "latency_s", "llm_calls", "tokens", "cost_usd")}
        summary |= {"time": datetime.now(UTC).isoformat(), "history": state.get("history", [])}
        f.write(json.dumps(summary) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--router", choices=["llm", "rule", "small"])
    args = parser.parse_args()
    result = research(args.question, args.router)
    print(result["report"])
    print(
        f"\nroute: {' > '.join(result.get('history', []))} | {result['latency_s']}s | "
        f"{result['llm_calls']} LLM calls | ${result['cost_usd']:.4f}"
    )


if __name__ == "__main__":
    main()
