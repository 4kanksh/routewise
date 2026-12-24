"""Provider fallback, with the real LLM call replaced by a fake."""

from types import SimpleNamespace

import litellm
import pytest

from routewise import llm


def fake_response(text: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(total_tokens=10),
        model="fake",
    )


def rate_limited(model: str):
    """A daily-quota style limit: too long to wait out, so the provider should be switched."""
    return litellm.RateLimitError(
        message="Daily quota used up. Please try again in 25m0s.", llm_provider="fake", model=model
    )


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setenv("ROUTEWISE_LLM_MODEL", "gemini/a")
    monkeypatch.setenv("ROUTEWISE_FALLBACK_MODELS", "groq/b, groq/c")
    llm._cooling_until.clear()
    llm.start_meter()
    slept = []
    monkeypatch.setattr(llm, "_sleep", slept.append)
    return slept


def test_waits_out_a_short_rate_limit_on_the_same_model(monkeypatch, setup):
    calls = []

    def call(model, prompt, max_tokens):
        calls.append(model)
        if len(calls) < 3:
            raise litellm.RateLimitError(
                message="Rate limit reached. Please try again in 6s.", llm_provider="groq",
                model=model,
            )
        return fake_response("ok")

    monkeypatch.setattr(llm, "_call", call)
    assert llm.complete("hi") == "ok"
    assert calls == ["gemini/a"] * 3  # retried, did not switch
    assert len(setup) == 2 and all(6 <= s < 7 for s in setup)


def test_retry_after_parsing():
    assert llm._retry_after(Exception("Please try again in 6s.")) == 6
    assert llm._retry_after(Exception("try again in 850ms")) == 0.85
    assert llm._retry_after(Exception("try again in 2m30.5s")) == 150.5
    assert llm._retry_after(Exception("quota exceeded")) == 0


def test_switches_to_fallback_and_cools_down_the_failed_model(monkeypatch):
    tried = []

    def call(model, prompt, max_tokens):
        tried.append(model)
        if model == "gemini/a":
            raise rate_limited(model)
        return fake_response(f"from {model}")

    monkeypatch.setattr(llm, "_call", call)

    assert llm.complete("hi") == "from groq/b"
    assert llm.complete("hi again") == "from groq/b"
    assert tried == ["gemini/a", "groq/b", "groq/b"]  # gemini skipped while cooling down


def test_real_errors_are_not_hidden(monkeypatch):
    def call(model, prompt, max_tokens):
        raise ValueError("bad prompt")

    monkeypatch.setattr(llm, "_call", call)
    with pytest.raises(ValueError):
        llm.complete("hi")


def test_raises_when_every_provider_fails(monkeypatch):
    def call(model, prompt, max_tokens):
        raise rate_limited(model)

    monkeypatch.setattr(llm, "_call", call)
    with pytest.raises(litellm.RateLimitError):
        llm.complete("hi")


def test_a_stray_tool_call_goes_to_the_next_model_without_a_cooldown(monkeypatch):
    def call(model, prompt, max_tokens):
        if model == "gemini/a":
            raise litellm.BadRequestError(
                "Tool choice is none, but model called a tool", model=model, llm_provider="groq"
            )
        return fake_response(f"from {model}")

    monkeypatch.setattr(llm, "_call", call)
    assert llm.complete("hi") == "from groq/b"
    assert llm.model_chain()[0] == "gemini/a"


def test_can_wait_for_quota_instead_of_giving_up(monkeypatch, setup):
    monkeypatch.setenv("ROUTEWISE_WAIT_FOR_QUOTA", "1")
    tried = []

    def call(model, prompt, max_tokens):
        tried.append(model)
        if len(tried) <= 3:
            raise rate_limited(model)
        return fake_response(f"from {model}")

    monkeypatch.setattr(llm, "_call", call)
    assert llm.complete("hi") == "from gemini/a"
    assert tried == ["gemini/a", "groq/b", "groq/c", "gemini/a"]
    assert setup == [llm.QUOTA_CHECK_S]


def test_waits_for_a_lost_connection_but_not_a_rejected_key(monkeypatch, setup):
    monkeypatch.setenv("ROUTEWISE_WAIT_FOR_QUOTA", "1")
    offline = litellm.InternalServerError("getaddrinfo failed", llm_provider="x", model="m")
    errors = [offline] * 3

    def call(model, prompt, max_tokens):
        if errors:
            raise errors.pop()
        return fake_response("back online")

    monkeypatch.setattr(llm, "_call", call)
    assert llm.complete("hi") == "back online"
    assert setup == [llm.QUOTA_CHECK_S]

    errors += [litellm.AuthenticationError("bad key", llm_provider="x", model="m")] * 3
    with pytest.raises(litellm.AuthenticationError):
        llm.complete("hi")
    assert setup == [llm.QUOTA_CHECK_S]
