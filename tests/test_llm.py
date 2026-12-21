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
    return litellm.RateLimitError(message="quota", llm_provider="fake", model=model)


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setenv("ROUTEWISE_LLM_MODEL", "gemini/a")
    monkeypatch.setenv("ROUTEWISE_FALLBACK_MODELS", "groq/b, groq/c")
    llm._cooling_until.clear()
    llm.start_meter()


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
