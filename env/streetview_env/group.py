"""Grade individual forecasts and optional same-company report comparisons."""

import argparse
import asyncio
import json
import os
import secrets
from pathlib import Path

from . import comparisons, verification
from .cases import instructions
from .library import version
from .scoring import REPORT_WEIGHT, score_forecast


async def grade_runs(
    view,
    runs,
    *,
    packet=None,
    hidden=None,
    seed=None,
    judge=comparisons.review,
    fact_check=False,
    verifier=verification.verify,
    judge_concurrency=3,
):
    """Input is {run_id: {issuer: path}}. Each issuer may be submitted separately."""
    if (packet is None) != (hidden is None):
        raise ValueError("Missing labels or public definitions")
    if not runs or not all(runs.values()):
        raise ValueError("Missing submissions")
    if seed is None:
        seed = secrets.randbits(64)
    cutoff = (view / "cutoff.txt").read_text()
    evidence_id = await asyncio.to_thread(version, view)
    seen = set()
    cases = {}
    entries = {}
    results = {r: {} for r in runs}
    for run, paths in runs.items():
        for issuer, path in paths.items():
            path = Path(path).resolve()
            if path in seen:
                raise ValueError("Repeated submission")
            seen.add(path)
            meta = json.loads((path / "run.json").read_text())
            status = json.loads((path / "status.json").read_text())
            if (
                status["field_meta"]["ai.prime.rlm/session-v1"]["last_stop_reason"]
                != "done"
            ):
                raise ValueError(f"Interrupted run {path}")
            case = meta["case"]
            if (
                meta["view"] != evidence_id
                or case["target"] != issuer
                or case["cutoff"] != cutoff
                or case != cases.setdefault(issuer, case)
            ):
                raise ValueError("Different research tasks or evidence")
            folder = path / "work/submission"
            if folder.is_symlink() or not folder.resolve().is_relative_to(path):
                raise ValueError("Invalid submission directory")
            entries.setdefault(issuer, {})[run] = folder
            item = {"status": "awaiting_comparison"}
            if packet is not None:
                if case != instructions(packet, issuer, cutoff):
                    raise ValueError("Scorer disagrees with analyst assignment")
                forecast = folder / "forecast.json"
                if forecast.is_symlink():
                    raise ValueError("Invalid forecast path")
                raw = forecast.read_bytes() if forecast.is_file() else b""
                item.update(score_forecast(raw, packet, hidden, issuer))
            results[run][issuer] = item

    reviews = {}

    async def grade_issuer(issuer, group):
        comparison = await comparisons.compare_group(
            cases[issuer],
            group,
            judge=judge,
            seed=f"{seed}|{cutoff}|{issuer}",
            fact_check=fact_check,
            view=view,
            verifier=verifier,
            pool=pool,
        )
        reviews[issuer] = comparison
        for run in group:
            item = results[run][issuer]
            item["status"] = comparison["status"]
            if comparison["status"] != "graded":
                continue
            writing = comparison["report"][run]
            item["report_preference"] = writing
            if packet is not None:
                item["rewards"]["report"] = REPORT_WEIGHT * writing
                item["metrics"]["weight_report"] = REPORT_WEIGHT
                item["reward"] = sum(item["rewards"].values())
            else:
                item["reward"] = writing

    async with (
        comparisons.JudgePool(judge_concurrency) as pool,
        asyncio.TaskGroup() as tg,
    ):
        for issuer, group in entries.items():
            if len(group) >= 2:
                tg.create_task(grade_issuer(issuer, group))

    return {
        "scores": results,
        "comparisons": reviews,
        "seed": seed,
        "judge": (
            os.getenv("STREETVIEW_JUDGE_MODEL")
            if judge is comparisons.review
            else "fixture"
        )
        if reviews
        else None,
        "fact_check": fact_check,
        "verifier": (
            os.getenv("STREETVIEW_VERIFIER_MODEL")
            if verifier is verification.verify
            else "fixture"
        )
        if any("verification" in v for r in reviews.values() for v in r["reviews"])
        else None,
        "questions": comparisons.TOPICS,
        "system_prompt": comparisons.INSTRUCTION
        + (verification.FLAG if fact_check else ""),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("view", "runs", "output"):
        p.add_argument(field, type=Path)
    for field in ("packet", "hidden"):
        p.add_argument("--" + field, type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--judge-concurrency", type=int, default=3)
    p.add_argument(
        "--fact-check",
        action="store_true",
        help="Hold disputed comparisons for verification against dated sources",
    )
    a = p.parse_args()
    if a.output.resolve().is_relative_to(a.view.resolve()):
        p.error("Store grades outside the analyst view")
    result = asyncio.run(
        grade_runs(
            a.view,
            json.loads(a.runs.read_text()),
            packet=json.loads(a.packet.read_text()) if a.packet else None,
            hidden=json.loads(a.hidden.read_text()) if a.hidden else None,
            seed=a.seed,
            fact_check=a.fact_check,
            judge_concurrency=a.judge_concurrency,
        )
    )
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
