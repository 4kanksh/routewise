"""One place for every LLM call, so calls, tokens and cost can be counted per research run."""

import logging
import random
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, field

from .config import settings

log = logging.getLogger(__name__)


@dataclass
class Meter:
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    models: dict[str, int] = field(default_factory=dict)  # calls answered by each model


_meter: ContextVar[Meter | None] = ContextVar("routewise_meter", default=None)


def start_meter() -> Meter:
    """Begin counting for a new run; returns the meter that complete() will update."""
    meter = Meter()
    _meter.set(meter)
    return meter


COOLDOWN_S = 600  # after a model hits a limit, skip it for this long
_cooling_until: dict[str, float] = {}


def provider_unavailable(error: Exception) -> bool:
    """Errors that mean 'this provider can't serve us right now', so another one should try."""
    import litellm

    kinds = (
        litellm.RateLimitError,
        litellm.PermissionDeniedError,
        litellm.AuthenticationError,
        litellm.ServiceUnavailableError,
        litellm.InternalServerError,  # also raised when the internet connection is down
        litellm.APIConnectionError,
        litellm.Timeout,
    )
    return isinstance(error, kinds)


def _worth_waiting_for(error: Exception) -> bool:
    """Quota refills and connections come back; a rejected key doesn't fix itself."""
    import litellm

    rejected = (litellm.PermissionDeniedError, litellm.AuthenticationError)
    return provider_unavailable(error) and not isinstance(error, rejected)


def _bad_tool_call(error: Exception) -> bool:
    """The model tried to use a tool it wasn't given. Repeating the prompt rarely helps."""
    import litellm

    return isinstance(error, litellm.BadRequestError) and "called a tool" in str(error)


def _call(model: str, prompt: str, max_tokens: int):
    from litellm import completion

    return completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        # Reasoning models spend hidden "thinking" tokens out of the same budget as the reply,
        # so a 5-token router answer would come back empty without this headroom.
        max_tokens=max_tokens + settings.reasoning_tokens,
        # Ollama rejects this for models that can't reason, instead of ignoring it.
        reasoning_effort=None if model.startswith("ollama") else "low",
        temperature=0,
        drop_params=True,  # providers that don't take a parameter get it dropped, not an error
    )


RATE_LIMIT_RETRIES = 4
MAX_WAIT_S = 60  # longer waits mean a daily quota is used up: switch provider instead
_sleep = time.sleep  # replaced in tests


def _retry_after(error: Exception) -> float:
    """Seconds the provider asked us to wait ('try again in 6s' / '850ms'), or 0 if it didn't."""
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", str(error))
    if not match:
        return 0.0
    minutes, value, unit = match.groups()
    seconds = float(value) / 1000 if unit == "ms" else float(value)
    return seconds + 60 * int(minutes or 0)


def _call_with_retries(model: str, prompt: str, max_tokens: int):
    """Wait out short per-minute rate limits on the same model before giving up on it."""
    import litellm

    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return _call(model, prompt, max_tokens)
        except litellm.RateLimitError as e:
            wait = _retry_after(e) or 2 ** (attempt + 1)
            if attempt == RATE_LIMIT_RETRIES or wait > MAX_WAIT_S:
                raise
            log.info("%s rate-limited; retrying in %.1fs", model, wait)
            _sleep(wait + random.uniform(0, 0.5))
    raise AssertionError("unreachable")


def model_chain(model: str | None = None) -> list[str]:
    """The model to use first, then the fallbacks, skipping ones still cooling down."""
    chain = [model or settings.llm_model]
    chain += [m for m in settings.fallback_models if m not in chain]
    now = time.time()
    ready = [m for m in chain if _cooling_until.get(m, 0) <= now]
    return ready or chain  # if everything is cooling down, try them all anyway


QUOTA_CHECK_S = 300
QUOTA_CHECKS = 300  # about a day


def _call_chain(prompt: str, max_tokens: int, model: str | None):
    """Try each model in turn; returns the response and the name of the model that answered."""
    chain = model_chain(model)
    for i, name in enumerate(chain):
        try:
            return _call_with_retries(name, prompt, max_tokens), name
        except Exception as e:
            unavailable = provider_unavailable(e)
            if i == len(chain) - 1 or not (unavailable or _bad_tool_call(e)):
                raise
            if unavailable:
                _cooling_until[name] = time.time() + COOLDOWN_S
            log.warning(
                "%s failed (%s); switching to %s", name, type(e).__name__, chain[i + 1]
            )
    raise AssertionError("unreachable")


def complete(prompt: str, max_tokens: int = 800, model: str | None = None) -> str:
    """Call the model; if its provider is out of quota or refuses, switch to the next fallback."""
    from litellm import completion_cost

    checks = QUOTA_CHECKS if settings.wait_for_quota else 0
    while True:
        try:
            resp, name = _call_chain(prompt, max_tokens, model)
            break
        except Exception as e:
            if checks == 0 or not _worth_waiting_for(e):
                raise
            checks -= 1
            log.warning(
                "no model available (%s); checking again in %ds", type(e).__name__, QUOTA_CHECK_S
            )
            _sleep(QUOTA_CHECK_S)
            _cooling_until.clear()
    meter = _meter.get()
    if meter is None:
        meter = start_meter()
    meter.calls += 1
    meter.models[name] = meter.models.get(name, 0) + 1
    usage = getattr(resp, "usage", None)
    if usage is not None:
        meter.tokens += getattr(usage, "total_tokens", 0) or 0
    try:
        meter.cost_usd += completion_cost(completion_response=resp) or 0.0
    except Exception:  # noqa: BLE001 - free or unknown models have no price table
        log.debug("no price for model %s", resp.model)
    return resp.choices[0].message.content or ""
