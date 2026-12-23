"""Fit frozen references from dated, resolved examples. No test outcomes required."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date
from statistics import mean

from .reward import (
    DRIVERS,
    HORIZONS,
    QUANTILES,
    RETURNS,
    number,
    rps,
    scenario,
    targets,
)


def quantile(xs, q):
    i = (len(xs) - 1) * q
    a = int(i)
    return xs[a] + (i - a) * (xs[min(a + 1, len(xs) - 1)] - xs[a])


def loss(k, x, y):
    if k == "scenarios":
        return 1 - rps(x, y)
    if k in RETURNS:
        return (
            sum(
                max(q * (y - z), (q - 1) * (y - z))
                for q, z in zip(QUANTILES, x, strict=True)
            )
            / 3
        )
    return abs(x - y)


def buckets(row):
    vol = row["vol"]
    return (("sector_vol", row["sector"], vol), ("vol", vol), ("pool",))


class History:
    """A chronological fit split and a later scale-estimation split per horizon.
    Rows contain origin, resolved, horizon, sector, vol and actual.
    'resolved' must cover publication of every included target.
    """

    def __init__(self, rows, split, cutoff, minimum=30):
        self.minimum = minimum
        self.cutoff = cutoff
        if minimum < 2 or date.fromisoformat(split) >= date.fromisoformat(cutoff):
            raise ValueError("Invalid history split")
        self.samples = defaultdict(list)
        later = []
        for row in rows:
            start = date.fromisoformat(row["origin"])
            end = date.fromisoformat(row["resolved"])
            if start >= end or row["horizon"] not in HORIZONS:
                raise ValueError("Invalid historical row")
            if end >= date.fromisoformat(cutoff):
                continue
            if row["resolved"] < split:
                for k, y in targets(row["actual"]).items():
                    if not number(y):
                        raise ValueError("Nonfinite target")
                    for key in buckets(row):
                        self.samples[row["horizon"], key, k].append(y)
            elif row["origin"] >= split:
                later.append(row)
        for xs in self.samples.values():
            xs.sort()
        self.cache = {}
        errors = defaultdict(list)
        for row in later:
            h = row["horizon"]
            truth = targets(row["actual"])
            drivers = tuple(k for k in DRIVERS if k in truth)
            ref = self.predict(row, h, drivers)
            if "industry" in truth:
                truth["scenarios"] = scenario(truth["industry"], ref["bands"])
            for k, y in truth.items():
                x = ref["C"][k] if k not in DRIVERS else ref["C"]["drivers"][k]
                e = loss(k, x, y)
                for bucket in [row["vol"], None]:
                    errors[h, bucket, k].append(e)
        self.scales = {
            key: max(mean(xs), 1e-6) for key, xs in errors.items() if len(xs) >= minimum
        }

    def sample(self, h, keys, k):
        for key in keys:
            xs = self.samples.get((h, key, k), [])
            if len(xs) >= self.minimum:
                return xs, key[0]
        raise ValueError(f"Insufficient resolved history for {h} {k}")

    def predict(self, row, h, drivers=DRIVERS):
        keys = buckets(row)
        key = (keys, h, tuple(drivers))
        if key in self.cache:
            return self.cache[key]
        spreads, _ = self.sample(h, keys[-2:], "industry")
        bands = [quantile(spreads, q) for q in (0.25, 0.75)]
        if bands[0] >= bands[1]:
            raise ValueError("Degenerate historical bands")
        ref = {"bands": bands, "source": {}, "A": {k: [0.0] * 3 for k in RETURNS}}
        ref["A"]["drivers"] = dict.fromkeys(drivers, 0.0)
        ref["A"]["scenarios"] = [float(i == scenario(0, bands)) for i in range(3)]
        for policy, groups in [("B", keys[-1:]), ("C", keys)]:
            pred = {"drivers": {}}
            for k in (*RETURNS, *drivers):
                xs, group = self.sample(h, groups, k)
                if policy == "C":
                    ref["source"][k] = group
                if k in RETURNS:
                    pred[k] = [quantile(xs, q) for q in QUANTILES]
                else:
                    pred["drivers"][k] = quantile(xs, 0.5)
                if k == "industry":
                    lo = bisect_left(xs, bands[0])
                    hi = bisect_right(xs, bands[1])
                    pred["scenarios"] = [
                        lo / len(xs),
                        (hi - lo) / len(xs),
                        (len(xs) - hi) / len(xs),
                    ]
            ref[policy] = pred
        self.cache[key] = ref
        return ref

    def freeze(self, row, h, drivers=DRIVERS):
        if date.fromisoformat(row["origin"]) < date.fromisoformat(self.cutoff):
            raise ValueError("Evaluation precedes calibration cutoff")
        scales = {}
        for k in (*RETURNS, "scenarios", *drivers):
            s = self.scales.get((h, row["vol"], k), self.scales.get((h, None, k)))
            if s is None:
                raise ValueError(f"Insufficient loss calibration for {h} {k}")
            scales[k] = s
        return {**self.predict(row, h, drivers), "scale": scales, "cutoff": self.cutoff}
