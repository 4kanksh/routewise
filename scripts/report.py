"""Monitoring report from logs/runs.jsonl: daily volume, cost, latency and route mix.

    python scripts/report.py                 # print the table
    python scripts/report.py --plot report.png

A change in the route mix (say, far more 'search' steps than last week) is the drift signal:
the router or the web has started behaving differently, so look at recent runs.
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from routewise.router.base import ROUTES


def load(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def daily(runs: list[dict]) -> list[dict]:
    by_day = defaultdict(list)
    for run in runs:
        by_day[run["time"][:10]].append(run)
    rows = []
    for day in sorted(by_day):
        items = by_day[day]
        steps = Counter(step for r in items for step in r["history"])
        total = sum(steps.values()) or 1
        rows.append({
            "day": day,
            "runs": len(items),
            "cost_usd": round(sum(r["cost_usd"] for r in items), 4),
            "p50_latency_s": round(statistics.median(r["latency_s"] for r in items), 2),
            "mean_steps": round(statistics.mean(len(r["history"]) for r in items), 2),
            "route_mix": {route: round(steps[route] / total, 3) for route in ROUTES},
        })
    return rows


def drift(rows: list[dict], threshold: float = 0.15) -> list[str]:
    """Flag routes whose share moved more than `threshold` between the last two days."""
    if len(rows) < 2:
        return []
    prev, last = rows[-2]["route_mix"], rows[-1]["route_mix"]
    return [f"{r}: {prev[r]:.0%} -> {last[r]:.0%}" for r in ROUTES
            if abs(last[r] - prev[r]) > threshold]


def plot(rows: list[dict], out: str) -> None:
    import matplotlib.pyplot as plt

    days = [r["day"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    bottom = [0.0] * len(rows)
    for route in ROUTES:
        share = [r["route_mix"][route] for r in rows]
        ax1.bar(days, share, bottom=bottom, label=route)
        bottom = [b + s for b, s in zip(bottom, share, strict=True)]
    ax1.set_ylabel("share of steps")
    ax1.legend(ncol=5, fontsize=8)
    ax2.plot(days, [r["cost_usd"] for r in rows], marker="o")
    ax2.set_ylabel("cost (USD)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default="logs/runs.jsonl")
    parser.add_argument("--plot", help="save a chart to this PNG (needs matplotlib)")
    args = parser.parse_args()

    rows = daily(load(Path(args.log)))
    for r in rows:
        mix = " ".join(f"{k}={v:.0%}" for k, v in r["route_mix"].items())
        print(f"{r['day']}  runs={r['runs']:<4} cost=${r['cost_usd']:<8} "
              f"p50={r['p50_latency_s']}s steps={r['mean_steps']}  {mix}")
    alerts = drift(rows)
    print("\nDrift: " + ("; ".join(alerts) if alerts else "none"))
    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
