"""Six-part reward. All eligibility, normalizers and labels come from the host."""

import json
import math

QUANTILES = (0.1, 0.5, 0.9)


def unique_dict(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


HORIZONS = ("3m", "6m", "1y", "5y")
RETURNS = ("stock", "industry", "market")
DRIVERS = (
    "revenue_growth",
    "gross_margin",
    "operating_margin",
    "eps",
    "fcf",
    "dilution",
    "log_ps",
)
CLASSES = ("bear", "base", "bull")


def number(x):
    return type(x) in (int, float) and -1e100 <= x <= 1e100


def vector(x, n):
    return isinstance(x, list) and len(x) == n and all(map(number, x))


def scenario(y, bands):
    return 0 if y < bands[0] else 2 if y > bands[1] else 1


def rps(probs, actual):
    return (
        1
        - ((probs[0] - int(actual == 0)) ** 2 + (probs[2] - int(actual == 2)) ** 2) / 2
    )


def financial_targets(start, end, *, exit_snapshot=None):
    """Split-consistent first-disclosed trailing statements and an independent
    trading endpoint. Missing values omit only the affected targets."""
    for snapshot in (start, end, exit_snapshot or {}):
        if not all(map(number, snapshot.values())) or snapshot.get("capex", 0) < 0:
            raise ValueError("Expected numeric snapshots and positive cash capex")
    s = start["sales"]
    price = start.get("price")
    if s <= 0 or (price is not None and price <= 0):
        raise ValueError("Nonpositive starting sales or price")
    out = {}
    if "sales" in end:
        out["revenue_growth"] = end["sales"] / s - 1
        if end["sales"] > 0:
            for field, name in [
                ("gross_profit", "gross_margin"),
                ("operating_income", "operating_margin"),
            ]:
                if field in start and field in end:
                    out[name] = end[field] / end["sales"] - start[field] / s
    if price and "eps" in start and "eps" in end:
        out["eps"] = (end["eps"] - start["eps"]) / price
    if {"cfo", "capex"} <= start.keys() & end.keys():
        out["fcf"] = (end["cfo"] - end["capex"] - start["cfo"] + start["capex"]) / s
    if start.get("shares", 0) > 0 and end.get("shares", 0) > 0:
        out["dilution"] = end["shares"] / start["shares"] - 1
    if (
        exit_snapshot
        and min(
            start.get("market_cap", 0),
            exit_snapshot.get("market_cap", 0),
            exit_snapshot.get("sales", 0),
        )
        > 0
    ):
        out["log_ps"] = math.log(
            exit_snapshot["market_cap"] / exit_snapshot["sales"]
        ) - math.log(start["market_cap"] / s)
    return out


def targets(row):
    """Inputs are reconciled total returns including the benchmark portfolios."""
    result = dict(row.get("drivers", {}))
    if "stock" in row:
        result["stock"] = row["stock"]
        for name in RETURNS[1:]:
            if name in row:
                result[name] = row["stock"] - row[name]
    return result


def validate(packet, labels):
    if packet.get("version") != 2 or set(packet["rules"]) != set(HORIZONS):
        raise ValueError("Expected version 2 with four horizon definitions")
    if not isinstance(packet["evidence"], dict) or not packet["evidence"]:
        raise ValueError("Missing evidence")
    if not isinstance(labels, dict) or not labels.keys() <= set(HORIZONS):
        raise ValueError("Unexpected label horizon")
    for h, rule in packet["rules"].items():
        b = rule["bands"]
        if not vector(b, 2) or b[0] >= b[1]:
            raise ValueError("Invalid scenario boundaries")
        scales = rule["scales"]
        if not set(RETURNS) <= scales.keys() <= set(RETURNS + DRIVERS) or any(
            not vector(pair, 2) or pair[1] <= 0 for pair in scales.values()
        ):
            raise ValueError("Invalid frozen centers/scales")
        row = labels.get(h, {})
        if not isinstance(row, dict) or not row.keys() <= set(RETURNS + ("drivers",)):
            raise ValueError("Unexpected outcome")
        if any(not number(row[k]) or row[k] < -1 for k in RETURNS if k in row):
            raise ValueError("Invalid realized total return")
        if ("industry" in row or "market" in row) and "stock" not in row:
            raise ValueError("Spread requires issuer return")
        drivers = row.get("drivers", {})
        if (
            not isinstance(drivers, dict)
            or not drivers.keys() <= scales.keys() - set(RETURNS)
            or not all(map(number, drivers.values()))
        ):
            raise ValueError("Invalid realized financial targets")
    if not any("stock" in row for row in labels.values()):
        raise ValueError("No mature issuer return")


def _reject(value):
    raise ValueError("Non-finite number")


def parse(raw):
    try:
        obj = json.loads(raw, object_pairs_hook=unique_dict, parse_constant=_reject)
    except (TypeError, ValueError, RecursionError, OverflowError):
        return None
    if not isinstance(obj, dict) or not obj.keys() <= set(HORIZONS):
        return None
    return obj


def validated(row, names):
    if not isinstance(row, dict) or not row.keys() <= set(
        RETURNS + ("scenarios", "drivers")
    ):
        return {}
    ok = {}
    for k in RETURNS:
        x = row.get(k)
        if vector(x, 3) and x == sorted(x) and (k != "stock" or x[0] >= -1):
            ok[k] = x
    p = row.get("scenarios")
    if vector(p, 3) and min(p) >= 0 and max(p) <= 1 and abs(sum(p) - 1) < 1e-8:
        ok["scenarios"] = p
    d = row.get("drivers")
    if isinstance(d, dict) and d.keys() == names and all(map(number, d.values())):
        ok["drivers"] = d
    return ok
