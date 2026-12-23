import json
from unittest import TestCase

from research_run.financial_case import attach, build
from streetview_env.calibration import summarize
from streetview_env.reward import DRIVERS, HORIZONS
from streetview_env.scoring import score_forecast


def snapshot(issuer, year, q, day, sales):
    return {
        "issuer": issuer,
        "fiscal_year": year,
        "quarter": q,
        "period": day[:4] + "-01-01",
        "available": day,
        "values": {
            "sales": sales,
            "gross_profit": 40,
            "operating_income": 20,
            "cfo": sales / 10,
            "capex": 2,
            "eps": sales / 50,
            "shares": 1000 - sales,
        },
    }


class Financial(TestCase):
    def test_first_disclosure_and_gap(self):
        base = {
            "issuer": "X",
            "origin": "2018-03-01",
            "price": 50,
            "market_cap": 300,
            "end_market_cap": 400,
            "endpoint": "2018-05-31",
            "horizon": "3m",
        }
        start = snapshot("X", 2017, 4, "2018-02-01", 100)
        end = snapshot("X", 2018, 1, "2018-06-03", 110)
        end["period"] = "2018-04-01"
        obs = [{**end, "available": "2019-01-01", "values": {"sales": 500}}, end, start]
        result = attach([base, {**base, "horizon": "6m"}], obs)
        pair = result[0]["statements"]
        self.assertEqual(pair["start"]["values"]["price"], 50)
        self.assertEqual(pair["end"]["values"]["sales"], 110)
        self.assertEqual(pair["exit"]["values"]["sales"], 100)
        self.assertNotIn("statements", result[1])
        self.assertNotIn("price", start["values"])

    def test_all_drivers(self):
        rows = []
        snapshots = []
        for year in (1998, 2005, 2012):
            for issuer, ret in [("X", 0.1), ("Y", 0.3)]:
                snapshots.append(snapshot(issuer, year, 1, f"{year}-02-01", 100))
                for h, n in zip(HORIZONS, (1, 2, 4, 20), strict=True):
                    y = year + (n // 4)
                    month = {1: 4, 2: 7, 4: 1, 20: 1}[n]
                    endpoint = f"{y}-{month + 2:02}-28"
                    finish = snapshot(
                        issuer, y, n % 4 + 1, f"{y}-{month + 1:02}-01", 100 * (1 + ret)
                    )
                    finish["period"] = f"{y}-{month:02}-01"
                    snapshots.append(finish)
                    rows.append(
                        {
                            "issuer": issuer,
                            "origin": f"{year}-03-01",
                            "classification_available": f"{year}-01-01",
                            "sector": "s",
                            "vol": "low",
                            "horizon": h,
                            "stock": ret,
                            "industry": 0.0,
                            "market": 0.02,
                            "benchmark": "m",
                            "endpoint": endpoint,
                            "market_available": endpoint,
                            "price": 10,
                            "market_cap": 300,
                            "end_market_cap": 400,
                        }
                    )
        config = {
            "targets": {
                "X": {
                    "sector": "s",
                    "vol": "low",
                    "benchmark": "m",
                    "classification_available": "2012-01-01",
                }
            },
            "split": "2004-01-01",
            "calibration_cutoff": "2011-01-01",
            "label_asof": "2018-01-01",
            "minimum": 2,
        }
        packet, hidden = build(config, rows, snapshots, "2012-03-01T16:00:00-05:00")
        for h in HORIZONS:
            self.assertEqual(set(hidden["members"]["X"][h]["drivers"]), set(DRIVERS))
            for ref in "ABC":
                self.assertEqual(
                    set(hidden["references"]["X"][h][ref]["drivers"]), set(DRIVERS)
                )
        pred = {
            h: json.loads(json.dumps(hidden["references"]["X"][h]["C"]))
            for h in HORIZONS
        }
        scored = score_forecast(json.dumps(pred), packet, hidden, "X")
        self.assertEqual(scored["financial_reward"], 0)
        self.assertEqual(summarize([scored, scored])["cases"], 1)
        self.assertAlmostEqual(scored["metrics"]["weight_drivers"], 0.6 * 15 / 55)
        pred["1y"]["drivers"]["revenue_growth"] = -0.5
        self.assertLess(
            score_forecast(json.dumps(pred), packet, hidden, "X")["rewards"]["drivers"],
            0,
        )
        self.assertRaises(
            ValueError,
            build,
            {**config, "minimum": 99},
            rows,
            snapshots,
            "2012-03-01T16:00:00-05:00",
        )
