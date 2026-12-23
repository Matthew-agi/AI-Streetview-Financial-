"""Regression tests for dispatch, waiting and reward attribution. No inference."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_run import analyst, prime_stage
from streetview_env import comparisons


class Scheduling(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def submission(self, i):
        d = self.root / str(i)
        d.mkdir()
        (d / "report.md").write_text(str(i))
        return d

    def test_defaults(self):
        args = analyst.parser().parse_args(
            ["view", "case", "work", "--model", "stub", "--image", "test"]
        )
        self.assertEqual(
            (args.turns, args.python_timeout, args.seconds, args.output_tokens),
            (100, 32, 480, 65536),
        )
        self.assertEqual(analyst.POLICY["max_total_turns"], args.turns)
        self.assertEqual(analyst.POLICY["exec_timeout"], args.python_timeout)
        prompt = analyst.assignment({"target": "S", "cutoff": "2021-01-01"})
        self.assertIn("share 100 model turns", prompt)
        self.assertIn("32 seconds per call", prompt)

    def test_public_index(self):
        view = self.root / "view"
        view.mkdir()
        (view / "cutoff.txt").write_text("2000-06-30T16:00:00-04:00")
        packet = {
            "version": 3,
            "origin": "2000-06-30",
            "members": {
                t: {"evidence": {"benchmark": "market"}, "rules": {}}
                for t in ("X", "Y")
            },
        }
        private = {
            "members": {"X": "private1", "Y": "private2"},
            "references": {"X": "baseline1", "Y": "baseline2"},
        }
        (self.root / "hidden.json").write_text(json.dumps(private))
        (self.root / "packet.json").write_text(json.dumps(packet))
        out = self.root / "release"
        with (
            patch.object(prime_stage, "check"),
            patch.object(prime_stage, "stage", return_value="volume") as stage,
        ):
            index = prime_stage.prepare(view, self.root, out, "test")
            stage.assert_called_once()
        records = [json.loads(line) for line in index.read_text().splitlines()]
        self.assertEqual(len(records), 2)
        self.assertNotIn("private", index.read_text())
        self.assertNotIn("baseline", index.read_text())
        for entry in records:
            grade = json.loads(
                (out / "private" / entry["id"] / "grade.json").read_text()
            )
            self.assertEqual(list(grade["hidden"]["members"]), [entry["name"][0]])
            self.assertEqual(grade["volume"], "volume")

    async def test_ready_pair_starts_before_third_analyst(self):
        slow = asyncio.Event()
        ready = asyncio.Event()
        pairs = []

        async def delayed():
            await slow.wait()
            return self.submission(3)

        async def judge(case, a, b, topics):
            pairs.append({r["files"]["report.md"] for r in (a, b)})
            if len(pairs) == 10:
                ready.set()
            return {next(iter(topics)): {"winner": "tie", "reason": "fixture"}}, {}

        entries = {"a": self.submission(1), "b": self.submission(2), "c": delayed()}
        async with asyncio.timeout(5), asyncio.TaskGroup() as tg:
            task = tg.create_task(comparisons.compare_group({}, entries, judge=judge))
            await ready.wait()
            self.assertEqual(pairs, [{"1", "2"}] * 10)
            self.assertFalse(task.done())
            slow.set()
        self.assertEqual(len(task.result()["reviews"]), 30)

    async def test_waiting_reports_do_not_consume_judge_slots(self):
        release = asyncio.Event()
        gate = asyncio.Event()

        async def delayed():
            gate.set()
            await release.wait()
            return self.submission(2)

        async def judge(case, a, b, topics):
            return {next(iter(topics)): {"winner": "tie", "reason": "fixture"}}, {}

        async with (
            asyncio.timeout(5),
            comparisons.JudgePool(1) as pool,
            asyncio.TaskGroup() as tg,
        ):
            first = tg.create_task(
                comparisons.compare_group(
                    {},
                    {"a": self.submission(1), "b": delayed()},
                    pool=pool,
                    judge=judge,
                )
            )
            await gate.wait()
            second = await comparisons.compare_group(
                {},
                {"c": self.submission(3), "d": self.submission(4)},
                pool=pool,
                judge=judge,
            )
            self.assertEqual(second["status"], "graded")
            self.assertFalse(first.done())
            release.set()
        self.assertEqual(first.result()["status"], "graded")
