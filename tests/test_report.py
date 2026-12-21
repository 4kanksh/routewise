from scripts.report import daily, drift


def run(day: str, history: list[str], cost: float = 0.01) -> dict:
    return {"time": f"{day}T10:00:00+00:00", "history": history, "cost_usd": cost,
            "latency_s": 12.0}


def test_daily_rollup_and_drift_alert():
    runs = [
        run("2026-12-20", ["search", "read", "write", "factcheck", "done"]),
        run("2026-12-21", ["search", "search", "search", "search", "write", "done"]),
    ]
    rows = daily(runs)
    assert [r["day"] for r in rows] == ["2026-12-20", "2026-12-21"]
    assert rows[0]["route_mix"]["search"] == 0.2
    alerts = drift(rows)
    assert any(a.startswith("search") for a in alerts)
