"""Settings read from environment variables (and a local .env file)."""

import os

from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Read lazily so importing the package never fails just because a variable is unset."""

    @property
    def llm_model(self) -> str:
        model = os.getenv("ROUTEWISE_LLM_MODEL")
        if not model:
            raise RuntimeError("Set ROUTEWISE_LLM_MODEL in .env (see .env.example).")
        return model

    @property
    def fallback_models(self) -> list[str]:
        """Comma-separated models to switch to when the main one is out of quota or refuses."""
        raw = os.getenv("ROUTEWISE_FALLBACK_MODELS", "")
        return [m.strip() for m in raw.split(",") if m.strip()]

    @property
    def reasoning_tokens(self) -> int:
        """Extra token budget for reasoning models' hidden thinking (0 for non-reasoning models)."""
        return int(os.getenv("ROUTEWISE_REASONING_TOKENS", "1024"))

    @property
    def judge_model(self) -> str:
        return os.getenv("ROUTEWISE_JUDGE_MODEL") or self.llm_model

    @property
    def notes_model(self) -> str | None:
        """Model that takes notes from pages. A local one saves API quota for harder steps."""
        return os.getenv("ROUTEWISE_NOTES_MODEL") or None

    @property
    def wait_for_quota(self) -> bool:
        """For long unattended jobs: wait for quota to come back instead of losing the question."""
        return os.getenv("ROUTEWISE_WAIT_FOR_QUOTA", "") == "1"

    @property
    def router(self) -> str:
        return os.getenv("ROUTEWISE_ROUTER", "llm")

    @property
    def small_router_id(self) -> str:
        return os.getenv("ROUTEWISE_SMALL_ROUTER_ID", "models/router")

    @property
    def max_steps(self) -> int:
        return int(os.getenv("ROUTEWISE_MAX_STEPS", "10"))

    @property
    def log_dir(self) -> str:
        return os.getenv("ROUTEWISE_LOG_DIR", "logs")


settings = Settings()
