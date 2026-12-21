"""The fine-tuned small router: a text classifier that runs on CPU in milliseconds."""

from ..state import ResearchState
from .base import Route, parse_route, state_text
from .rule_router import RuleRouter


class SmallRouter:
    name = "small"

    def __init__(self, model_id: str):
        """model_id is a local folder (models/router) or a Hugging Face Hub repo id."""
        from transformers import pipeline

        self.classifier = pipeline("text-classification", model=model_id, device=-1)

    def predict(self, text: str) -> tuple[Route | None, float]:
        out = self.classifier(text, truncation=True)[0]
        return parse_route(out["label"]), float(out["score"])

    def route(self, state: ResearchState) -> Route:
        route, _ = self.predict(state_text(state))
        return route or RuleRouter().route(state)
