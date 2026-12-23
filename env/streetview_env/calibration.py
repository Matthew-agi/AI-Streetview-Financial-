"""Summarize held-out trace JSONL, giving every issuer-date equal weight."""

import json
import sys
from collections import defaultdict
from statistics import mean

from .reward import CLASSES, HORIZONS, RETURNS


def summarize(records, bins=10):
    cases = defaultdict(list)
    for record in records:
        cases[record["case_id"]].append(record["metrics"])
    if not cases or bins < 1:
        raise ValueError("Need held-out forecasts and a positive bin count")

    def average(key):
        groups = [[m[key] for m in rows if key in m] for rows in cases.values()]
        values = [mean(g) for g in groups if g]
        return {"cases": len(values), "mean": mean(values) if values else None}

    result = {
        "cases": len(cases),
    }
    for h in HORIZONS:
        horizon = {}
        for name in RETURNS:
            horizon[name] = {
                key: average(f"{key}_{name}_{h}")
                for key in (
                    "skill",
                    "hit10",
                    "hit50",
                    "hit90",
                    "covered",
                )
            }
        horizon["scenario_skill"] = average(f"skill_scenarios_{h}")
        for name in CLASSES:
            prob, event = f"prob_{name}_{h}", f"event_{name}_{h}"
            groups = defaultdict(list)
            for rows in cases.values():
                ps = [m[prob] for m in rows if prob in m]
                if not ps:
                    continue
                outcomes = {m[event] for m in rows if prob in m}
                if len(outcomes) != 1:
                    raise ValueError("Inconsistent labels within a case")
                p = mean(ps)
                groups[min(int(p * bins), bins - 1)].append((p, outcomes.pop()))
            horizon[name] = [
                {
                    "bin": i,
                    "cases": len(rows),
                    "probability": mean(p for p, _ in rows),
                    "frequency": mean(y for _, y in rows),
                }
                for i, rows in sorted(groups.items())
            ]
        result[h] = horizon
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            summarize(json.loads(row) for row in sys.stdin if row.strip()), indent=2
        )
    )
