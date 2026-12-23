"""Private, date-generic reward construction. Only instructions() is public."""

from datetime import date, datetime

from .baselines import History
from .reward import DRIVERS, HORIZONS, RETURNS, financial_targets
from .scoring import check


def resolve(row):
    """One already matched issuer-horizon. No inferred fills for unresolved events."""
    origin = date.fromisoformat(row["origin"])
    asof = date.fromisoformat(row["classification_available"])
    if asof > origin:
        raise ValueError("Future industry membership")
    actual = {k: row[k] for k in RETURNS}
    end = date.fromisoformat(row["endpoint"])
    resolved = date.fromisoformat(row["market_available"])
    if not origin < end <= resolved:
        raise ValueError("Invalid market endpoint")
    if "statements" in row:
        pair = row["statements"]
        start, finish = pair["start"], pair["end"]
        available = date.fromisoformat(finish["available"])
        if not (
            date.fromisoformat(start["period"])
            <= date.fromisoformat(start["available"])
            <= origin
            < date.fromisoformat(finish["period"])
            <= available
        ):
            raise ValueError("Invalid first-disclosure chronology")
        exit_snapshot = pair.get("exit")
        if exit_snapshot and date.fromisoformat(exit_snapshot["available"]) > end:
            raise ValueError("Future valuation denominator")
        actual["drivers"] = financial_targets(
            start["values"],
            finish["values"],
            exit_snapshot=exit_snapshot["values"] if exit_snapshot else None,
        )
        resolved = max(resolved, available)
    return {
        "origin": row["origin"],
        "resolved": resolved.isoformat(),
        "sector": row["sector"],
        "vol": row["vol"],
        "horizon": row["horizon"],
        "actual": actual,
    }


def build(rows, targets, origin, split, cutoff, label_asof, *, drivers, minimum=30):
    """targets maps issuer to contemporaneous sector/vol/basket description."""
    if not set(drivers) <= set(DRIVERS) or not split < cutoff <= origin < label_asof:
        raise ValueError("Check split, forecast and maturity dates")
    history = History(
        [resolve(r) for r in rows if r["origin"] < cutoff], split, cutoff, minimum
    )
    packet = {"version": 3, "origin": origin, "members": {}}
    hidden = {"members": {}, "references": {}}
    for name, t in targets.items():
        if date.fromisoformat(t["classification_available"]) > date.fromisoformat(
            origin
        ):
            raise ValueError("Future classification")
        refs = {
            h: history.freeze(
                {"origin": origin, "sector": t["sector"], "vol": t["vol"]}, h, drivers
            )
            for h in HORIZONS
        }
        hidden["references"][name] = refs
        actual = {}
        for r in rows:
            if (
                r["origin"] != origin
                or r["issuer"] != name
                or r["market_available"] > label_asof
            ):
                continue
            if (
                r["sector"] != t["sector"]
                or r["vol"] != t["vol"]
                or r["benchmark"] != t["benchmark"]
            ):
                raise ValueError("Target and grading definitions disagree")
            h = r["horizon"]
            if h in actual or h not in HORIZONS:
                raise ValueError("Duplicate/unknown horizon")
            resolved = resolve(r)
            value = resolved["actual"]
            d = value.pop("drivers", {})
            if drivers and resolved["resolved"] <= label_asof:
                value["drivers"] = {k: d[k] for k in drivers if k in d}
            actual[h] = value
        hidden["members"][name] = actual
        packet["members"][name] = {
            "version": 2,
            "evidence": {"benchmark": t["benchmark"]},
            "rules": {
                h: {
                    "bands": ref["bands"],
                    "scales": {k: [0, ref["scale"][k]] for k in (*RETURNS, *drivers)},
                }
                for h, ref in refs.items()
            },
        }
    if drivers and not any(
        r.get("drivers") for m in hidden["members"].values() for r in m.values()
    ):
        raise ValueError(
            "No financial targets available. Select drivers=[] explicitly for market-only evaluation."
        )
    check(packet, hidden)
    return packet, hidden


def instructions(packet, t, cutoff):
    if datetime.fromisoformat(cutoff).date().isoformat() != packet["origin"]:
        raise ValueError("Wrong date")
    member = packet["members"][t]
    return {
        "target": t,
        "cutoff": cutoff,
        "benchmark": member["evidence"]["benchmark"],
        "rules": {
            h: {"bands": r["bands"], "drivers": sorted(set(r["scales"]) - set(RETURNS))}
            for h, r in member["rules"].items()
        },
    }
