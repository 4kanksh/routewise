"""Hand-written routing rules: the honest baseline the fine-tuned router has to beat."""

from ..state import ResearchState
from .base import Route, state_features

MIN_NOTES = 6  # enough material to write a short report
MAX_SOURCES = 12  # matches the cap in the search agent


class RuleRouter:
    name = "rule"

    def route(self, state: ResearchState) -> Route:
        return self.route_features(state_features(state))

    @staticmethod
    def route_features(f: dict) -> Route:
        if f["n_sources"] == 0:
            return Route.SEARCH
        if not f["has_draft"]:
            if f["n_unread"] > 0 and f["n_notes"] < MIN_NOTES:
                return Route.READ
            if f["n_notes"] < MIN_NOTES and f["n_sources"] < MAX_SOURCES:
                return Route.SEARCH
            return Route.WRITE
        if not f["checked"]:
            return Route.FACTCHECK
        if f["n_issues"] > 0:
            return Route.WRITE
        return Route.DONE
