import json
import os
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import httpx

from streetview_env import cases, group, lake, library, scoring, verification
from streetview_env import comparisons as c
from streetview_env.reward import HORIZONS


class Research(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.view = self.root / "view"
        self.cut = "2021-06-30T16:00:00-04:00"
        self.raw = self.root / "raw"
        self.raw.mkdir()
        for i, day in enumerate(
            [
                "2016-06-30",
                "2016-07-01",
                "2017-01-02",
                "2021-06-29",
                "2021-06-30",
                "2021-07-01",
            ]
        ):
            folder = self.raw / "X" / f"0000320193-21-00000{i}"
            folder.mkdir(parents=True)
            m = {
                "accession": folder.name,
                "cik": "1",
                "company_name": "X",
                "filed_date": day,
                "form_type": "DEF 14A" if i == 2 else "10-K",
                "documents": [
                    {"file": "0.html", "type": "filing", "filename": "original.htm"}
                ],
            }
            (folder / "meta.json").write_text(json.dumps(m))
            (folder / "0.html").write_text("<p>profit " + day + "</p>")
        lake.build(self.raw, self.view, datetime.fromisoformat(self.cut), archive=None)
        self.db = library.Library(self.view)

    def test_dates(self):
        self.assertEqual(
            [r["filed"] for r in self.db.list()], ["2021-06-29", "2016-07-01"]
        )
        self.assertEqual(len(self.db.search("profit", offset=1)), 1)
        self.assertIn("2016-07-01", self.db.search("profit", offset=1)[0][-1])
        self.assertEqual(len(list(self.view.rglob("*.html"))), 2)
        self.assertEqual(self.db.companies(), [("X", "X")])
        with self.assertRaises(KeyError):
            self.db.read("../private")

    def test_market(self):
        import duckdb

        from research_run.market_case import anniversary

        self.assertEqual(anniversary(date(2021, 6, 30), 6), date(2021, 12, 31))
        self.assertEqual(anniversary(date(2021, 6, 17), 6), date(2021, 12, 17))
        archive = self.root / "prices.parquet"
        with duckdb.connect() as con:
            con.execute(
                """copy (select * from (values
                ('X',date '2016-06-30',100,9), ('X',date '2016-07-01',80,7),
                ('X',date '2021-06-30',50,6), ('X',date '2021-07-01',101,5),
                ('Y',date '2021-06-30',22,3)) as m(ticker,date,close,adj_close))
                to ? (format parquet)""",
                [str(archive)],
            )
        for hour in (15, 16):
            out = self.root / str(hour)
            lake.build(
                self.raw,
                out,
                datetime.fromisoformat(self.cut).replace(hour=hour),
                archive=archive,
                benchmarks=(),
            )
            self.assertEqual(
                library.Library(out).read("market_X"),
                "ticker,date,close,adj_close\nX,2016-07-01,80,7\n"
                + ("X,2021-06-30,50,6\n" if hour == 16 else ""),
            )
            self.assertFalse((out / "market/Y.csv").exists())

    def test_bt(self):
        names = ["x", "y", "z", "w"]
        plan = list(c.schedule(names, 42))
        self.assertEqual(plan, list(c.schedule(names[::-1], 42)))
        self.assertEqual(len(plan), 60)
        self.assertEqual({a for a, b, _ in plan if {a, b} == {"x", "y"}}, {"x", "y"})
        votes = [
            {
                "left": i,
                "right": j,
                "marks": {
                    topic: {
                        "winner": "tie"
                        if topic == "business"
                        else ("A" if i < j else "B")
                    }
                },
            }
            for i, j, topic in plan
        ]
        r = c.aggregate(names, votes)
        self.assertGreater(r["report"]["w"], 0.5)
        self.assertEqual(r["topics"]["x"]["business"], 0.5)
        self.assertAlmostEqual(sum(r["report"].values()), 2)
        for invalid in (votes[:-1], votes + [votes[0]]):
            with self.assertRaises(ValueError):
                c.aggregate(names, invalid)
        with self.assertRaises(ValueError):
            c.fit(["x", "y", "z"], [("x", "y", 1)])
        with self.assertRaises(ValueError):
            c.validate({}, c.TOPICS)

    async def test_cases(self):
        def row(origin, y, t, h, ret):
            return {
                "issuer": t,
                "origin": f"{origin}-06-30",
                "classification_available": f"{origin}-01-01",
                "sector": "X",
                "vol": "low",
                "horizon": h,
                "stock": ret,
                "industry": 0.0,
                "market": 0.01,
                "benchmark": "sector",
                "endpoint": f"{y}-06-30",
                "market_available": f"{y}-06-30",
                "statements": {
                    "start": {
                        "period": f"{origin}-03-31",
                        "available": f"{origin}-05-01",
                        "values": {"price": 1, "sales": 10},
                    },
                    "end": {
                        "period": f"{y}-03-31",
                        "available": f"{y}-05-01",
                        "values": {"sales": 10 * (1 + ret)},
                    },
                },
            }

        rows = [
            row(o, y, t, h, r)
            for o, y in [(2000, 2005), (2007, 2012), (2016, 2021)]
            for h in HORIZONS
            for t, r in (("X", 0.1), ("Y", 0.3))
        ]
        targets = {
            t: {
                "sector": "X",
                "vol": "low",
                "benchmark": "sector",
                "classification_available": "2016-06-01",
            }
            for t in ("X", "Y")
        }
        p, hidden = cases.build(
            rows,
            targets,
            "2016-06-30",
            "2006-01-01",
            "2014-01-01",
            "2021-07-01",
            drivers=["revenue_growth"],
            minimum=2,
        )
        self.assertAlmostEqual(
            hidden["members"]["X"]["1y"]["drivers"]["revenue_growth"], 0.1
        )
        self.assertNotIn(
            "scale", json.dumps(cases.instructions(p, "X", "2016-06-30T16:00:00-04:00"))
        )
        with self.assertRaises(ValueError):
            cases.resolve(dict(rows[0], classification_available="2021-01-01"))

        view = self.root / "older"
        stamp = "2016-06-30T16:00:00-04:00"
        # Create one eligible observation for this earlier evaluation.
        source = self.root / "old.csv"
        source.write_text("date,value\n2016-06-29,1\n")
        lake.build(
            self.raw,
            view,
            datetime.fromisoformat(stamp),
            archive=None,
            sources=[
                {
                    "id": "old",
                    "category": "market",
                    "ticker": "X",
                    "file": str(source),
                    "date": "date",
                    "name": "old",
                    "source": "archive",
                }
            ],
        )
        runs = {}
        for i in ("one", "two"):
            runs[i] = {}
            for t in targets:
                path = self.root / i / t
                sub = path / "work/submission"
                sub.mkdir(parents=True)
                (path / "run.json").write_text(
                    json.dumps(
                        {
                            "case": cases.instructions(p, t, stamp),
                            "view": library.version(view),
                        }
                    )
                )
                (path / "status.json").write_text(
                    json.dumps(
                        {
                            "field_meta": {
                                "ai.prime.rlm/session-v1": {"last_stop_reason": "done"}
                            }
                        }
                    )
                )
                (sub / "report.md").write_text("report " + i)
                (sub / "forecast.json").write_text(
                    json.dumps(
                        {h: ref["C"] for h, ref in hidden["references"][t].items()}
                    )
                )
                runs[i][t] = path

        async def judge(case, a, b, topics):
            self.assertNotIn("references", case)
            return {k: {"winner": "tie", "reason": "same quality"} for k in topics}, []

        scores = (
            await group.grade_runs(view, runs, packet=p, hidden=hidden, judge=judge)
        )["scores"]
        self.assertAlmostEqual(scores["one"]["X"]["reward"], 0.20)
        self.assertAlmostEqual(scores["two"]["X"]["rewards"]["drivers"], 0.0)
        self.assertAlmostEqual(
            scores["two"]["X"]["metrics"]["weight_drivers"], 0.6 * 15 / 55
        )
        independent = await group.grade_runs(
            view, {"one": {"X": runs["one"]["X"]}}, packet=p, hidden=hidden, judge=judge
        )
        item = independent["scores"]["one"]["X"]
        self.assertEqual(item["financial_reward"], 0)
        self.assertNotIn("reward", item)
        self.assertFalse(independent["comparisons"])
        del runs["one"]["Y"]
        sparse = await group.grade_runs(
            view, runs, packet=p, hidden=hidden, judge=judge
        )
        self.assertEqual(sparse["scores"]["one"]["X"], scores["one"]["X"])
        self.assertEqual(sparse["scores"]["two"]["Y"]["status"], "awaiting_comparison")
        self.assertNotIn("report", sparse["scores"]["two"]["Y"]["rewards"])
        bad = scoring.score_forecast(b"{}", p, hidden, "X")
        self.assertLessEqual(bad["financial_reward"], -1.19)
        self.assertNotIn("ranking", bad["rewards"])
        self.assertAlmostEqual(
            sum(
                v
                for k, v in scores["two"]["X"]["metrics"].items()
                if k.startswith("weight_")
            ),
            1,
        )

    async def test_writing_judge(self):
        requests = []

        def reply(req):
            body = json.loads(req.content)
            requests.append(body)
            self.assertNotIn("tools", body)
            self.assertNotIn("tool_choice", body)
            self.assertEqual(body["reasoning"], {"effort": "low"})
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
            self.assertIn("Q1 growth", str(body))
            for forbidden in (
                "private_value",
                "analysis.py",
                "figures.csv",
                "forecast.json",
                "hidden_secret",
            ):
                self.assertNotIn(forbidden, str(body))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "winner": "B",
                                        "reason": "B connects Q1 growth to the thesis.",
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"completion_tokens": 25},
                },
            )

        with patch.dict(
            os.environ,
            STREETVIEW_JUDGE_MODEL="fake",
            STREETVIEW_JUDGE_URL="http://fake",
            STREETVIEW_JUDGE_REASON="",
            STREETVIEW_JUDGE_EFFORT="low",
        ):
            a = {
                "files": {
                    "memo.md": "Q1 growth",
                    "analysis.py": "private_value",
                    "forecast.json": "{}",
                    "figures.csv": "1,3",
                },
                "images": {},
            }
            marks, usage = await c.review(
                {"private": "hidden_secret"},
                a,
                a,
                {"financials": c.TOPICS["financials"]},
                transport=httpx.MockTransport(reply),
            )
            self.assertEqual(len(requests), 1)
            self.assertEqual(marks["financials"]["winner"], "B")
            self.assertEqual(usage["completion_tokens"], 25)
            rec = c.prompt({}, a, a, {"reconciliation": c.TOPICS["reconciliation"]})
            self.assertIn("forecast.json", str(rec))
            self.assertNotIn("reasoning", c.request_body("test", rec, "default"))

            def unexpected(req):
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"tool_calls": [{"name": "lookup"}]}}]
                    },
                )

            with self.assertRaisesRegex(ValueError, "tool request"):
                await c.review(
                    {},
                    a,
                    a,
                    {"business": c.TOPICS["business"]},
                    transport=httpx.MockTransport(unexpected),
                )

    def test_figures_accompany_every_topic(self):
        self.assertEqual(len(c.TOPICS), 10)
        self.assertNotIn("charts", c.TOPICS)
        for topic, question in c.TOPICS.items():
            a = {"files": {"memo.md": "A report"}, "images": {"sales.png": "first"}}
            b = {"files": {"memo.md": "B report"}, "images": {"profit.png": "second"}}
            content = c.prompt({}, a, b, {topic: question})[1]["content"]
            self.assertEqual(
                [x["image_url"]["url"] for x in content if x["type"] == "image_url"],
                ["first", "second"],
            )

    async def test_group(self):
        runs = {}
        for i in ("one", "two"):
            p = self.root / i
            (p / "work/submission/research").mkdir(parents=True)
            (p / "work/submission/research/report.md").write_text("### Flexible " + i)
            (p / "run.json").write_text(
                json.dumps(
                    {
                        "case": {"cutoff": self.cut, "target": "X"},
                        "view": library.version(self.view),
                    }
                )
            )
            (p / "status.json").write_text(
                json.dumps(
                    {
                        "field_meta": {
                            "ai.prime.rlm/session-v1": {"last_stop_reason": "done"}
                        }
                    }
                )
            )
            runs[i] = {"X": p}

        async def judge(case, a, b, topics):
            return {
                k: {"winner": "A" if "one" in str(a) else "B", "reason": "test"}
                for k in topics
            }, []

        res = await group.grade_runs(self.view, runs, judge=judge, seed=5)
        self.assertEqual(len(res["comparisons"]["X"]["reviews"]), 10)
        self.assertGreater(res["scores"]["one"]["X"]["report_preference"], 0.5)

    async def test_dispute_switch(self):
        runs = {}
        for name in ("one", "two"):
            d = self.root / name
            sub = d / "work/submission"
            sub.mkdir(parents=True)
            (sub / "report.md").write_text(name + " profit")
            case = {"target": "X", "cutoff": self.cut}
            (d / "run.json").write_text(
                json.dumps({"case": case, "view": library.version(self.view)})
            )
            (d / "status.json").write_text(
                json.dumps(
                    {
                        "field_meta": {
                            "ai.prime.rlm/session-v1": {"last_stop_reason": "done"}
                        }
                    }
                )
            )
            runs[name] = {"X": d}
        calls = []

        search_term = "profit"

        async def judge(case, a, b, topics, *, fact_check=False):
            topic = next(iter(topics))
            calls.append(topic)
            if fact_check and topic == "financials" and search_term:
                return {
                    topic: {
                        "dispute": {
                            "A": a["files"]["report.md"],
                            "B": b["files"]["report.md"],
                            "queries": [search_term],
                        }
                    }
                }, {}
            return {topic: {"winner": "tie", "reason": "comparable"}}, {}

        async def verifier(bundle):
            calls.append("verifier")
            self.assertEqual(set(bundle), {"claims", "target", "cutoff", "records"})
            self.assertTrue(all(x["filed"] <= self.cut[:10] for x in bundle["records"]))
            winner = next(k for k, v in bundle["claims"].items() if "two" in v)
            return {
                "winner": winner,
                "reason": "supported",
                "citations": [{"id": bundle["records"][0]["id"], "quote": "profit"}],
            }, {}

        async def grade(enabled, verify):
            calls.clear()
            return await group.grade_runs(
                self.view,
                runs,
                judge=judge,
                seed=42,
                fact_check=enabled,
                verifier=verify,
            )

        res = await grade(False, verifier)
        self.assertEqual(len(calls), 10)
        self.assertEqual(res["scores"]["two"]["X"]["reward"], 0.5)
        res = await grade(True, verifier)
        self.assertEqual(len(calls), 11)
        self.assertEqual(calls.count("verifier"), 1)
        self.assertGreater(res["scores"]["two"]["X"]["reward"], 0.5)
        self.assertLess(res["scores"]["one"]["X"]["reward"], 0.5)
        for label in ("unresolved", "B"):

            async def pending(bundle, label=label):
                return {
                    "winner": label,
                    "reason": "insufficient",
                    "citations": [{"id": "fake", "quote": "profit"}],
                }, {}

            res = await grade(True, pending)
            for score in res["scores"].values():
                self.assertEqual(score["X"], {"status": "pending_verification"})

        search_term = "absent phrase"
        res = await grade(True, verifier)
        self.assertEqual(len(calls), 10)
        self.assertEqual(res["scores"]["one"]["X"], {"status": "pending_verification"})
        search_term = None
        res = await grade(True, verifier)
        self.assertEqual(len(calls), 10)
        self.assertEqual(res["scores"]["one"]["X"]["reward"], 0.5)

    async def test_dispute_contract(self):
        case = {"target": "X", "cutoff": self.cut}
        topics = {"business": c.TOPICS["business"]}
        a = {"files": {"memo.md": "one"}, "images": {}}
        b = {"files": {"memo.md": "two"}, "images": {}}
        dispute = {"A": "one", "B": "two", "queries": ["profit"]}

        def send(request):
            body = json.loads(request.content)
            self.assertNotIn("tools", body)
            sys = body["messages"][0]["content"]
            if body["model"] == "judge":
                self.assertIn(verification.FLAG, sys)
                content = {"dispute": dispute}
            else:
                self.assertEqual(body["model"], "checker")
                self.assertEqual(sys, verification.INSTRUCTION)
                self.assertNotIn("forecast.json", request.content.decode())
                content = {
                    "winner": "unresolved",
                    "reason": "uncertain",
                    "citations": [],
                }
            return httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(content)}}]}
            )

        transport = httpx.MockTransport(send)
        with patch.dict(
            os.environ,
            STREETVIEW_JUDGE_MODEL="judge",
            STREETVIEW_VERIFIER_MODEL="checker",
            STREETVIEW_JUDGE_URL="http://test",
            STREETVIEW_VERIFIER_URL="http://test",
        ):
            marks, _ = await c.review(
                case, a, b, topics, fact_check=True, transport=transport
            )
            bundle = verification.evidence(
                self.view, case, marks["business"]["dispute"], a, b
            )
            decision, _ = await verification.verify(bundle, transport=transport)
            self.assertIsNone(verification.resolve(decision, bundle["records"]))
            with self.assertRaises(ValueError):
                verification.evidence(
                    self.view, case, {**dispute, "B": "invented"}, a, b
                )
            with self.assertRaises(ValueError):
                verification.evidence(
                    self.view, {**case, "cutoff": "2002"}, dispute, a, b
                )
