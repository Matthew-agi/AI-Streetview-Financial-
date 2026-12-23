"""Verifiers v1. One Prime episode contains one complete same-case cohort."""

import asyncio
import json
import os
import signal
import uuid
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator

from research_run import analyst
from research_run.prime_stage import task_id

from . import comparisons
from .scoring import REPORT_WEIGHT, score_forecast


class Data(vf.TaskData):
    id: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt: str


class Task(vf.Task[Data, vf.State]):
    pass


class Catalog(vf.TasksetConfig):
    index: Path | None = None


class StreetviewTaskset(vf.Taskset[Task, Catalog]):
    def load(self):
        index = self.config.index or Path(os.environ["STREETVIEW_TASKS"])
        seen = set()
        with index.open() as f:
            for line in f:
                data = Data.model_validate_json(line)
                if data.id in seen:
                    raise ValueError("Duplicate Streetview task")
                seen.add(data.id)
                yield Task(data, self.config.task)
        if not seen:
            raise ValueError("Empty Streetview release")


def directory(data):
    return Path(os.environ["STREETVIEW_RELEASE"]).resolve() / "private" / data.id


def load_case(data):
    folder = directory(data)
    case = json.loads((folder / "case.json").read_text())
    job = json.loads((folder / "grade.json").read_text())
    if (
        data.prompt != analyst.assignment(case)
        or task_id(job["volume"], case, job["packet"], job["hidden"]) != data.id
    ):
        raise ValueError("Staged Streetview case differs from the task")
    return case, job


def runs():
    return Path(os.environ["STREETVIEW_RUNS"]).resolve()


class HarnessConfig(vf.HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"


class StreetviewHarness(vf.Harness[HarnessConfig]):
    # The trusted launch process has no model-controlled execution. The research
    # kernel runs in the same isolated Docker worker used for standalone runs.
    EXECUTES_CODE = False
    NEEDS_CONTAINER = False

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        _, job = await asyncio.to_thread(load_case, data)
        run_id = uuid.uuid4().hex
        trace.info["streetview_run"] = run_id
        name = "equity-" + run_id
        request = {
            "args": [
                job["view"],
                str(directory(data) / "case.json"),
                str(runs() / run_id),
                "--image",
                job["image"],
                "--model",
                ctx.model,
                "--endpoint",
                endpoint,
                "--reason",
                "Prime training policy selected by the orchestrator",
            ],
            "staged": job["volume"],
            "container": name,
            "auth": secret,
        }
        # Do not inherit judge credentials. The scoped interception key goes over stdin.
        env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONFIG", "XDG_RUNTIME_DIR")
            if k in os.environ
        }
        proc = await asyncio.create_subprocess_exec(
            os.environ["STREETVIEW_NANO_PYTHON"],
            str(Path(analyst.__file__).with_name("prime_worker.py")),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _, err = await proc.communicate(json.dumps(request).encode())
        finally:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
                cleanup = await asyncio.create_subprocess_exec(
                    "docker",
                    "rm",
                    "-f",
                    name,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await cleanup.wait()
        if proc.returncode:
            raise RuntimeError(
                f"Research {run_id} interrupted: "
                + err.decode(errors="replace").replace(secret, "[redacted]")[-1200:]
            )
        return vf.ProgramResult(0, "", "")


class Config(vf.EnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig(runtime=vf.SubprocessConfig())
    attempts: int = Field(default=2, ge=2)
    max_concurrent_agents: int | None = Field(default=None, ge=1)
    judge_concurrency: int = Field(default=3, ge=1)
    fact_check: bool = False

    @model_validator(mode="after")
    def validate_harness(self):
        if self.agent.runtime.type != "subprocess" or (
            self.agent.harness
            and self.agent.harness.id.replace("_", "-") != "streetview-env"
        ):
            raise ValueError("Streetview requires the local Docker relay")
        return self


class StreetviewEnv(vf.Env[Config]):
    async def start(self):
        for name in (
            "STREETVIEW_RELEASE",
            "STREETVIEW_NANO_PYTHON",
            "STREETVIEW_RUNS",
            "STREETVIEW_JUDGE_MODEL",
            "STREETVIEW_JUDGE_URL",
        ):
            if not os.getenv(name):
                raise ValueError(f"Missing {name}")
        if self.config.fact_check and not all(
            os.getenv("STREETVIEW_VERIFIER_" + k) for k in ("URL", "MODEL")
        ):
            raise ValueError("Missing Streetview verification endpoint")
        runs().mkdir(parents=True, exist_ok=True)
        self.pool = comparisons.JudgePool(self.config.judge_concurrency)

    async def stop(self):
        if hasattr(self, "pool"):
            await self.pool.client.aclose()

    async def run(self, task, agents):
        case, job = await asyncio.to_thread(load_case, task.data)
        traces = {}
        scores = {}

        async def attempt(i):
            trace = await agents.agent.run(task)
            if (
                not trace.ok
                or trace.is_dropped
                or trace.is_truncated
                or "streetview_run" not in trace.info
            ):
                raise RuntimeError("Incomplete analyst cohort. No reward issued.")
            traces[i] = trace
            path = runs() / trace.info["streetview_run"] / "work" / "submission"
            forecast = path / "forecast.json"
            if forecast.is_symlink():
                raise ValueError("Invalid forecast path")
            raw = (
                await asyncio.to_thread(forecast.read_bytes)
                if forecast.is_file()
                else b""
            )
            scores[i] = score_forecast(
                raw, job["packet"], job["hidden"], case["target"]
            )
            return path

        result = await comparisons.compare_group(
            case,
            {str(i): attempt(str(i)) for i in range(self.config.attempts)},
            fact_check=self.config.fact_check,
            view=Path(job["view"]),
            pool=self.pool,
        )
        record = {
            "case_id": task.data.id,
            "runs": {i: t.info["streetview_run"] for i, t in traces.items()},
            "financial": scores,
            "comparison": result,
            "judge": os.environ["STREETVIEW_JUDGE_MODEL"],
            "verifier": os.getenv("STREETVIEW_VERIFIER_MODEL")
            if any("verification" in r for r in result["reviews"])
            else None,
        }
        cohort = uuid.uuid4().hex
        await asyncio.to_thread(
            (runs() / (cohort + ".json")).write_text,
            json.dumps(record, allow_nan=False),
        )
        for i, trace in traces.items():
            trace.info["streetview_cohort"] = cohort
            if result["status"] != "graded":
                trace.drop(result["status"])
                continue
            for name, contribution in scores[i]["rewards"].items():
                trace.record_reward(name, contribution)
            trace.record_reward("report", result["report"][i], weight=REPORT_WEIGHT)
