from routewise.ratelimit import RateLimiter


def test_rate_limit_per_user_and_window():
    limiter = RateLimiter(per_user_per_hour=3, total_per_day=100)
    for _ in range(3):
        assert limiter.allow("a", now=0)
    assert not limiter.allow("a", now=10)
    assert limiter.allow("b", now=10)  # other users unaffected
    assert limiter.allow("a", now=3601)  # window slides


def test_daily_cap_applies_to_everyone():
    limiter = RateLimiter(per_user_per_hour=100, total_per_day=2)
    assert limiter.allow("a", now=0)
    assert limiter.allow("b", now=1)
    assert not limiter.allow("c", now=2)
    assert limiter.allow("c", now=86402)
