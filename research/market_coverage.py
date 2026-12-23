# /// script
# requires-python = ">=3.11"
# dependencies = ["duckdb>=1.3,<2"]
# ///
"""Check historical price coverage in a pinned public S&P 500 snapshot."""

import argparse
import json
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "env"))
from research_run.market_history import verify_archive


def coverage(db, start, end):
    result = db.execute(
        """
        WITH sessions AS (
            SELECT DISTINCT date FROM prices WHERE ticker='SPY' AND date BETWEEN ? AND ?
        ), expected AS (
            SELECT DISTINCT s.date, m.ticker FROM sessions s
            JOIN membership m ON s.date >= m.start AND (s.date < m.end OR m.end IS NULL)
        ), observations AS (
            SELECT date, ticker, count(*) AS n, max(close) AS c, max(adj_close) AS a
            FROM prices WHERE date BETWEEN ? AND ? GROUP BY date, ticker
        )
        SELECT count(*) AS member_days, count(DISTINCT date) AS sessions,
               count(DISTINCT ticker) AS labels,
               count(*) FILTER (WHERE n IS NULL) AS missing,
               count(DISTINCT ticker) FILTER (WHERE n IS NULL) AS labels_missing,
               count(*) FILTER (WHERE n = 1 AND c > 0 AND a > 0) AS usable_price_pair,
               count(*) FILTER (WHERE n > 1) AS duplicate_keys
        FROM expected LEFT JOIN observations USING(date, ticker)
    """,
        [start, end, start, end],
    ).fetchone()
    return {d[0]: v for d, v in zip(db.description, result)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/cache/edgar-audit")
    args = parser.parse_args()
    plan = json.loads((ROOT / "env/download-plan.json").read_text())
    verify_archive(args.cache, plan["market"])
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        db.read_parquet(str(args.cache / "membership_intervals.parquet")).create_view(
            "membership"
        )
        db.read_parquet(str(args.cache / "prices.parquet")).create_view("prices")
        for start, end in [
            ("1998-01-01", "2010-12-31"),
            ("2011-01-01", "2015-12-31"),
            ("2016-01-01", plan["label_snapshot"]),
        ]:
            print(json.dumps(dict(start=start, end=end, **coverage(db, start, end))))


if __name__ == "__main__":
    main()
