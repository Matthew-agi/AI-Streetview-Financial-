"""Pointwise financial scoring for one finished issuer forecast."""

from collections import defaultdict
from datetime import date
from statistics import mean

from .baselines import loss
from .reward import (
    CLASSES,
    DRIVERS,
    HORIZONS,
    RETURNS,
    number,
    parse,
    scenario,
    targets,
    validate,
    validated,
)

REPORT_WEIGHT = 0.4
# Relative proportions within the financial component. Missing outcomes have no weight.
WEIGHTS = {"stock": 10, "industry": 15, "market": 10, "scenarios": 5, "drivers": 15}
POLICIES = "ABC"


def check(packet, hidden):
    members = packet["members"]
    if (
        packet["version"] != 3
        or not members
        or members.keys() != hidden["members"].keys()
        or members.keys() != hidden["references"].keys()
    ):
        raise ValueError("Expected matching cases and references")
    for name, p in members.items():
        if not name.isascii() or not name.isalnum():
            raise ValueError("Invalid member ID")
        validate(p, hidden["members"][name])
        for h in HORIZONS:
            ref = hidden["references"][name][h]
            if date.fromisoformat(ref["cutoff"]) > date.fromisoformat(packet["origin"]):
                raise ValueError("Future reference")
            rule = p["rules"][h]
            names = rule["scales"].keys() - set(RETURNS)
            if rule["bands"] != ref["bands"] or any(
                len(validated(ref[b], names)) != 5 for b in POLICIES
            ):
                raise ValueError("Incompatible reference")
            if any(
                not number(ref["scale"][k]) or ref["scale"][k] <= 0
                for k in (*RETURNS, "scenarios", *names)
            ):
                raise ValueError("Invalid historical loss scale")


def compare(pred, truth, ref):
    """Per-target skill vs C, in units of frozen out-of-sample C loss."""
    truth = targets(truth)
    if "industry" in truth:
        truth["scenarios"] = scenario(truth["industry"], ref["bands"])
    scores = defaultdict(list)
    for k, y in truth.items():

        def value(x, k=k):
            return x.get("drivers", {}).get(k) if k in DRIVERS else x.get(k)

        c = loss(k, value(ref["C"]), y)
        x = value(pred)
        scale = ref["scale"][k]
        if x is None:
            skill = min(
                -2.0,
                min((c - loss(k, value(ref[b]), y)) / scale for b in POLICIES) - 1.0,
            )
        else:
            skill = (c - loss(k, x, y)) / scale
        scores["drivers" if k in DRIVERS else k].append(skill)
    return {k: mean(v) for k, v in scores.items()}


def score_forecast(raw, packet, hidden, issuer):
    """Score now, independently of all other reports, companies and rollouts."""
    member = packet["members"][issuer]
    labels = hidden["members"][issuer]
    refs = hidden["references"][issuer]
    check(
        {
            "members": {issuer: member},
            "version": packet["version"],
            "origin": packet["origin"],
        },
        {"members": {issuer: labels}, "references": {issuer: refs}},
    )
    forecast = parse(raw) or {}
    totals = defaultdict(list)
    metrics = {}
    for h, row in labels.items():
        names = member["rules"][h]["scales"].keys() - set(RETURNS)
        pred = validated(forecast.get(h), names)
        truth = targets(row)
        ref = refs[h]
        for k, v in compare(pred, row, ref).items():
            totals[k].append(v)
            metrics[f"skill_{k}_{h}"] = v
        for k in RETURNS:
            if k not in truth or k not in pred:
                continue
            x = pred[k]
            y = truth[k]
            metrics[f"covered_{k}_{h}"] = float(x[0] <= y <= x[2])
            for q, z in zip((10, 50, 90), x, strict=True):
                metrics[f"hit{q}_{k}_{h}"] = float(y <= z)
        if "industry" in truth and "scenarios" in pred:
            cls = scenario(truth["industry"], ref["bands"])
            for j, c in enumerate(CLASSES):
                metrics[f"prob_{c}_{h}"] = pred["scenarios"][j]
                metrics[f"event_{c}_{h}"] = float(j == cls)

    mass = sum(WEIGHTS[k] for k in totals)
    rewards = {}
    for k, w in WEIGHTS.items():
        weight = (1 - REPORT_WEIGHT) * w / mass if k in totals else 0.0
        rewards[k] = weight * mean(totals.get(k, [0.0]))
        metrics[f"weight_{k}"] = weight
    return {
        "case_id": issuer + "/" + packet["origin"],
        "financial_reward": sum(rewards.values()),
        "rewards": rewards,
        "metrics": metrics,
    }
