"""A large LLM picks the next step. It is the baseline and the teacher for the small router."""

from ..llm import complete
from ..state import ResearchState
from .base import Route, parse_route, state_text
from .rule_router import RuleRouter

PROMPT = """You coordinate a research team. Pick the next step.

search: find more sources (when there are few sources or the notes miss part of the question)
read: take notes from sources not read yet
write: write the report, or revise it to fix open issues
factcheck: check the current draft against the notes
done: the draft is fact-checked, has no open issues and answers the question

State:
{state}

Answer with one word: search, read, write, factcheck or done."""


class LLMRouter:
    name = "llm"

    def __init__(self) -> None:
        # "llm" when the model's own answer was used, "rule_fallback" when it couldn't be parsed.
        # Only real LLM decisions may become training labels for the small router.
        self.last_source = self.name

    def route(self, state: ResearchState) -> Route:
        reply = complete(PROMPT.format(state=state_text(state)), max_tokens=5)
        route = parse_route(reply)
        self.last_source = self.name if route else "rule_fallback"
        # An unparseable reply falls back to the rules rather than failing the run.
        return route or RuleRouter().route(state)
