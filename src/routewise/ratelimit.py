"""Sliding-window rate limits for the public demo: per user per hour, and in total per day."""

import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, per_user_per_hour: int = 5, total_per_day: int = 200):
        self.per_user = per_user_per_hour
        self.total = total_per_day
        self._user_hits: dict[str, deque] = defaultdict(deque)
        self._all_hits: deque = deque()

    def allow(self, user: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        hits = self._user_hits[user]
        while hits and now - hits[0] > 3600:
            hits.popleft()
        while self._all_hits and now - self._all_hits[0] > 86400:
            self._all_hits.popleft()
        if len(hits) >= self.per_user or len(self._all_hits) >= self.total:
            return False
        hits.append(now)
        self._all_hits.append(now)
        return True
