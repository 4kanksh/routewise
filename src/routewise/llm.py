"""One place for every LLM call, so calls, tokens and cost can be counted per research run."""

import logging
import time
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


COOLDOWN_S = 600  # after a model hits a limit, skip it for this long
_cooling_until: dict[str, float] = {}


def _provider_unavailable(error: Exception) -> bool:
    """Errors that mean 'this provider can't serve us right now', so another one should try."""
    import litellm

    kinds = (
        litellm.RateLimitError,
        litellm.PermissionDeniedError,
        litellm.AuthenticationError,
        litellm.ServiceUnavailableError,
        litellm.APIConnectionError,
        litellm.Timeout,
    )
    return isinstance(error, kinds)


def _call(model: str, prompt: str, max_tokens: int):
    from litellm import completion

    return completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0,
        drop_params=True,  # some models (e.g. newer Gemini) reject temperature; skip, don't fail
    )


def model_chain(model: str | None = None) -> list[str]:
    """The model to use first, then the fallbacks, skipping ones still cooling down."""
    chain = [model or settings.llm_model]
    chain += [m for m in settings.fallback_models if m not in chain]
    now = time.time()
    ready = [m for m in chain if _cooling_until.get(m, 0) <= now]
    return ready or chain  # if everything is cooling down, try them all anyway


def complete(prompt: str, max_tokens: int = 800, model: str | None = None) -> str:
    """Call the model; if its provider is out of quota or refuses, switch to the next fallback."""
    from litellm import completion_cost

    chain = model_chain(model)
    for i, name in enumerate(chain):
        try:
            resp = _call(name, prompt, max_tokens)
            break
        except Exception as e:
            if i == len(chain) - 1 or not _provider_unavailable(e):
                raise
            _cooling_until[name] = time.time() + COOLDOWN_S
            log.warning(
                "%s unavailable (%s); switching to %s", name, type(e).__name__, chain[i + 1]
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
