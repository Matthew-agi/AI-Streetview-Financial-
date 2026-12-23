"""Join dated, reconciled trailing statements to return history on the scoring host."""

import argparse
import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from streetview_env import cases
from streetview_env.reward import DRIVERS

QUARTERS = {"3m": 1, "6m": 2, "1y": 4, "5y": 20}


def attach(rows, snapshots):
    """Require fiscal identifiers so gaps cannot shift later reports into earlier horizons."""
    statements = defaultdict(dict)
    for s in snapshots:
        if (
            type(s["fiscal_year"]) is not int
            or type(s["quarter"]) is not int
            or not 1 <= s["quarter"] <= 4
        ):
            raise ValueError("Invalid fiscal period")
        if date.fromisoformat(s["period"]) > date.fromisoformat(s["available"]):
            raise ValueError("Disclosure before period end")
        idx = 4 * s["fiscal_year"] + s["quarter"]
        series = statements[s["issuer"]]
        prior = series.get(idx)
        if prior and prior["available"] == s["available"] and prior != s:
            raise ValueError("Conflicting statements on the same release date")
        if prior is None or prior["available"] > s["available"]:
            series[idx] = s
    result = []
    for row in rows:
        if "statements" in row:
            raise ValueError("Supply either matched pairs or a statement history")
        series = statements[row["issuer"]]

        def latest(day, series=series):
            return max(
                (i for i, s in series.items() if s["available"] <= day), default=None
            )

        start_idx = latest(row["origin"])
        result.append(row.copy())
        if start_idx is None:
            continue
        start = series[start_idx]
        end = series.get(start_idx + QUARTERS[row["horizon"]])
        if end is None or end["period"] <= row["origin"]:
            continue
        # Price and market cap belong to the trading dates, not the statement dates.
        values = start["values"].copy()
        for field in ("price", "market_cap"):
            if field in row:
                values[field] = row[field]
        pair = {"start": {**start, "values": values}, "end": end}
        if "end_market_cap" in row:
            last = series[latest(row["endpoint"])]
            pair["exit"] = {
                **last,
                "values": {**last["values"], "market_cap": row["end_market_cap"]},
            }
        result[-1]["statements"] = pair
    return result


def build(config, rows, statements, cutoff):
    origin = datetime.fromisoformat(cutoff).date().isoformat()
    return cases.build(
        attach(rows, statements),
        config["targets"],
        origin,
        config["split"],
        config["calibration_cutoff"],
        config["label_asof"],
        drivers=config.get("drivers", DRIVERS),
        minimum=config.get("minimum", 30),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("view", "config", "returns", "statements", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.output.resolve().is_relative_to(args.view.resolve()):
        cli.error("Keep private labels outside evidence")

    def records(path):
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    cutoff = (args.view / "cutoff.txt").read_text()
    packet, hidden = build(
        json.loads(args.config.read_text()),
        records(args.returns),
        records(args.statements),
        cutoff,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    artifacts = {"packet": packet, "hidden": hidden}
    for issuer in packet["members"]:
        if issuer.lower() in artifacts:
            raise ValueError("Reserved issuer name")
        artifacts[issuer] = cases.instructions(packet, issuer, cutoff)
    for name, data in artifacts.items():
        (args.output / (name + ".json")).write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
