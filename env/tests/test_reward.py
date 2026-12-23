from unittest import TestCase

from streetview_env import reward as r
from streetview_env.baselines import History, loss
from streetview_env.reward import DRIVERS
from streetview_env.scoring import compare


class Numeric(TestCase):
    def test_targets(self):
        a = {
            "sales": 100,
            "price": 20,
            "market_cap": 200,
            "shares": 100,
            "eps": -1,
            "cfo": 5,
            "capex": 2,
            "gross_profit": 40,
            "operating_income": 10,
        }
        b = {
            "sales": 110,
            "shares": 99,
            "eps": 0.4,
            "cfo": 15,
            "capex": 4,
            "gross_profit": 45.1,
            "operating_income": 13.2,
        }
        actual = r.financial_targets(
            a, b, exit_snapshot={"sales": 100, "market_cap": 200}
        )
        for k, v in {
            "revenue_growth": 0.1,
            "gross_margin": 0.01,
            "operating_margin": 0.02,
            "eps": 0.07,
            "fcf": 0.08,
            "dilution": -0.01,
            "log_ps": 0,
        }.items():
            self.assertAlmostEqual(actual[k], v)
        self.assertEqual(r.financial_targets(a, {}), {})

    def test_linear_error(self):
        self.assertLess(
            loss("stock", [-0.2, 0.12, 0.5], 0.25),
            loss("stock", [-0.2, 0.40, 0.5], 0.25),
        )

    def test_history(self):
        row = {
            "origin": "2000-01-01",
            "resolved": "2001-01-01",
            "horizon": "1y",
            "sector": "X",
            "vol": "low",
        }

        def sample(v):
            return {
                "stock": v,
                "market": 0,
                "industry": 0,
                "drivers": dict.fromkeys(DRIVERS, v),
            }

        rows = [{**row, "actual": sample(v)} for v in [-0.2, 0.1, 0.2, 0.4]]
        rows += [
            {
                **row,
                "origin": "2003-01-01",
                "resolved": "2004-01-01",
                "actual": sample(v),
            }
            for v in [-0.2, 0.2]
        ]
        rows.append({**row, "resolved": "2005-01-01", "actual": sample(500)})
        history = History(rows, "2002-01-01", "2005-01-01", minimum=2)
        case = {**row, "origin": "2006-02-01", "sector": "other"}
        ref = history.freeze(case, "1y")
        self.assertEqual(ref["source"]["stock"], "vol")
        self.assertAlmostEqual(ref["B"]["stock"][1], 0.15)
        self.assertAlmostEqual(ref["scale"]["eps"], 0.2)
        self.assertAlmostEqual(compare(ref["C"], sample(0.2), ref)["drivers"], 0)
        self.assertGreater(compare(ref["A"], sample(0), ref)["drivers"], 0)
        with self.assertRaises(ValueError):
            history.freeze(row, "1y")
