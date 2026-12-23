"""Rebuild a market-only issuer group from the archive. Private data stays off the view."""

import argparse
import calendar
import json
import math
from datetime import date, datetime
from pathlib import Path
from statistics import mean, stdev

import duckdb

from streetview_env.baselines import History
from streetview_env.cases import instructions
from streetview_env.lake import DEFAULT_ARCHIVE, EAST
from streetview_env.library import Library
from streetview_env.reward import RETURNS
from streetview_env.scoring import check

from .market_history import extract


def anniversary(origin, months):
    year, m = divmod(origin.month - 1 + months, 12)
    # Preserve calendar month-end for month-end forecasts (e.g. Jun 30 to Dec 31).
    last = calendar.monthrange(origin.year + year, m + 1)[1]
    day = (
        last
        if origin.day == calendar.monthrange(origin.year, origin.month)[1]
        else min(origin.day, last)
    )
    return date(origin.year + year, m + 1, day)


def make(view, targets, asof):
    records = extract()
    history = History(records, "2009-01-01", "2016-01-01", minimum=20)
    cutoff = (view / "cutoff.txt").read_text()
    stamp = datetime.fromisoformat(cutoff).astimezone(EAST)
    origin = stamp.date()
    securities = {r["ticker"] for r in Library(view).list(form="market")}
    basket = sorted(securities - {"SPY"})
    if stamp.hour < 16 or "SPY" not in securities or not targets.keys() <= set(basket):
        raise ValueError("Need a closed session, SPY and all target market files")
    with duckdb.connect(config={"threads": 2}) as db:
        rows = db.execute(
            """select ticker,date::date,adj_close from read_parquet(?)
          where ticker in (select unnest(?)) and date between ?::date - interval '5 years' and ?::date
          order by ticker,date""",
            [str(DEFAULT_ARCHIVE), sorted(securities), origin, asof],
        ).fetchall()
    series = {t: {} for t in securities}
    for t, d, v in rows:
        if d in series[t]:
            raise ValueError(f"Duplicate {t} on {d}")
        if v and v > 0 and math.isfinite(v):
            series[t][d] = v
    if any(origin not in s for s in series.values()):
        raise ValueError("Missing origin price")
    packet = {"version": 3, "origin": origin.isoformat(), "members": {}}
    private = {"members": {}, "references": {}}
    summary = {
        "classification": "pilot sector mapping, later roster in training, mixed comparison basket in scoring",
        "targets": {},
    }
    ends = {}
    for h, n in zip(("3m", "6m", "1y", "5y"), (3, 6, 12, 60)):
        end = anniversary(origin, n)
        if end > asof:
            continue
        last = max(d for d in series["SPY"] if d <= end)
        if (end - last).days >= 7 or any(last not in s for s in series.values()):
            raise ValueError(
                f"Unresolved {h} endpoint. Inspect calendar and security coverage."
            )
        ends[h] = last
    summary["endpoints"] = {h: d.isoformat() for h, d in ends.items()}
    for t, sector in targets.items():
        peers = [i for i in basket if i != t]
        seq = [v for d, v in series[t].items() if d <= origin]
        if len(seq) < 253:
            raise ValueError("Need 252 daily changes for this historical baseline")
        vol = stdev(b / a - 1 for a, b in zip(seq[-253:-1], seq[-252:])) * math.sqrt(
            252
        )
        features = {
            "origin": origin.isoformat(),
            "sector": sector,
            "vol": "low" if vol < 0.2 else "mid" if vol < 0.35 else "high",
        }
        refs = {h: history.freeze(features, h, ()) for h in ("3m", "6m", "1y", "5y")}
        private["references"][t] = refs
        labels = private["members"][t] = {}
        for h, day in ends.items():
            rets = {i: s[day] / s[origin] - 1 for i, s in series.items()}
            labels[h] = {
                "stock": rets[t],
                "industry": mean(rets[i] for i in peers),
                "market": rets["SPY"],
            }
        packet["members"][t] = {
            "version": 2,
            "evidence": {
                "benchmark": {
                    "industry": "Equal initial dollars, buy and hold. Mixed peer basket: "
                    + ", ".join(peers),
                    "market": "SPY",
                }
            },
            "rules": {
                h: {
                    "bands": r["bands"],
                    "scales": {k: [0, r["scale"][k]] for k in RETURNS},
                }
                for h, r in refs.items()
            },
        }
        summary["targets"][t] = {
            **features,
            "sources": {h: r["source"] for h, r in refs.items()},
        }
    check(packet, private)
    return (
        packet,
        private,
        summary,
        {t: instructions(packet, t, cutoff) for t in targets},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("view", type=Path)
    p.add_argument("sectors", type=Path)
    p.add_argument("label_asof", type=date.fromisoformat)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.resolve().is_relative_to(a.view.resolve()):
        raise ValueError("Keep private labels outside evidence")
    packet, hidden, audit, cases = make(
        a.view, json.loads(a.sectors.read_text()), a.label_asof
    )
    a.output.mkdir(parents=True, exist_ok=False)
    for name, value in {
        "packet": packet,
        "hidden": hidden,
        "audit": audit,
        **cases,
    }.items():
        (a.output / (name + ".json")).write_text(json.dumps(value, indent=2))
