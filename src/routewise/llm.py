"""One place for every LLM call, so calls, tokens and cost can be counted per research run."""

import logging
from contextvars import ContextVar
from dataclasses import dataclass

from .config import settings

log = logging.getLogger(__name__)


@dataclass
class Meter:
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0


_meter: ContextVar[Meter | None] = ContextVar("routewise_meter", default=None)


def start_meter() -> Meter:
    """Begin counting for a new run; returns the meter that complete() will update."""
    meter = Meter()
    _meter.set(meter)
    return meter


def complete(prompt: str, max_tokens: int = 800, model: str | None = None) -> str:
    from litellm import completion, completion_cost

    resp = completion(
        model=model or settings.llm_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
        drop_params=True,  # some models (e.g. newer Gemini) reject temperature; skip, don't fail
    )
    meter = _meter.get()
    if meter is None:
        meter = start_meter()
    meter.calls += 1
    usage = getattr(resp, "usage", None)
    if usage is not None:
        meter.tokens += getattr(usage, "total_tokens", 0) or 0
    try:
        meter.cost_usd += completion_cost(completion_response=resp) or 0.0
    except Exception:  # noqa: BLE001 - free or unknown models have no price table
        log.debug("no price for model %s", resp.model)
    return resp.choices[0].message.content or ""
