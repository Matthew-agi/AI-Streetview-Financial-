"""Offline integration exercise. Requires the June market release, Prime sources, tokenizer, Docker."""

import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import verifiers.v1 as vf
from aiohttp import web
from aiohttp.test_utils import TestServer
from prime_rl.configs.entrypoints.rl import RLConfig
from prime_rl.env.client import EnvClient
from prime_rl.env.types import TrainRequest
from prime_rl.env.worker import EnvWorker, set_episode_hook
from prime_rl.orchestrator.algo import GRPOAlgorithm
from prime_rl.orchestrator.train_sink import TrainSink
from prime_rl.orchestrator.trajectories import trace_to_samples
from prime_rl.orchestrator.types import Progress
from prime_rl.transports import payload
from prime_rl.transports.batch.types import MicroBatchPlan
from prime_rl.transports.payload_hook import PayloadHook
from pydantic_config import cli
from renderers.base import load_tokenizer
from verifiers.v1.utils.loaders import load_environment

MODEL = "Qwen/Qwen3.5-0.8B"


async def main():
    tokenizer = load_tokenizer(MODEL)
    cfg = cli(
        RLConfig,
        args=[
            "@",
            str(Path(__file__).resolve().parents[1] / "configs/prime-smoke.toml"),
        ],
    )
    cfg.components()
    orch = cfg.orchestrator
    source = orch.train.source[0]
    assert (
        source.group_size == 1
        and source.env.max_concurrent_agents == source.env.attempts == 2
    )
    env = load_environment(source.env)
    role = SimpleNamespace(
        config=source,
        sampling_at=lambda step: source.sampling,
        requires_sampling_masks=source.sampling.truncates_distribution(),
        requires_sampler_logprobs=source.sampling.logprobs is not None,
        algorithm=GRPOAlgorithm(source.algo, clients=None),
    )
    saved = {}

    class ReplayHook(PayloadHook):
        def keep(self, episode, action_loss_type):
            super().keep(episode, action_loss_type)
            saved[episode.id] = episode

    hook = ReplayHook()
    sink = TrainSink(
        orch,
        train_envs=SimpleNamespace(get=lambda name: role),
        progress=Progress(),
        batch_size=orch.batch_size,
        on_result=lambda episodes: True,
    )
    tasks = {task.data.name.split("/")[0]: task for task in env.taskset}
    started = time.monotonic()
    blocked = asyncio.Event()
    release = asyncio.Event()
    pair_ready = asyncio.Event()
    sessions = {}
    turns = Counter()
    judges = Counter()
    active = peak = 0

    async def generate(request):
        await request.read()
        sid = request.headers["X-Session-ID"]
        idx = sessions.setdefault(sid, len(sessions))
        turn = turns[sid]
        turns[sid] += 1
        if len(sessions) >= 2:
            pair_ready.set()
        await pair_ready.wait()
        if ":equity-" not in sid:
            text = "PEER_OK<|im_end|>"
        elif turn == 0:
            code = f"""from pathlib import Path
from library import Library
import json
assert len(Library().list(form='market'))==6
folder=Path('submission')
folder.mkdir()
folder.joinpath('report.md').write_text('Scripted report {idx}.')
pred={{'stock':[-0.1,0,0.1],'industry':[-0.1,0,0.1],'market':[-0.1,0,0.1],'scenarios':[0.25,0.5,0.25],'drivers':{{}}}}
folder.joinpath('forecast.json').write_text(json.dumps(dict.fromkeys(('3m','6m','1y','5y'),pred)))
print('saved')"""
            if idx == 0:
                code += "\nworker=await rlm.agent.spawn(task='Read the peer',name='peer')\nassert (await worker.result()).answer=='PEER_OK'\nfolder.joinpath('peer.txt').write_text('done')"
            text = f"<tool_call>\n<function=ipython>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call><|im_end|>"
        else:
            text = "Submitted.<|im_end|>"
        ids = tokenizer.encode(text, add_special_tokens=False)
        probs = [{"token": f"token_id:{tok}", "logprob": -0.125} for tok in ids]
        return web.json_response(
            {
                "request_id": f"{sid}-{turn}",
                "choices": [
                    {
                        "token_ids": ids,
                        "finish_reason": "stop",
                        "logprobs": {"content": probs},
                    }
                ],
            }
        )

    async def judge(request):
        nonlocal peak, active
        req = await request.json()
        blocks = req["messages"][1]["content"]
        issuer = json.loads(blocks[0]["text"])["case"]["target"]
        judges[issuer] += 1
        active += 1
        peak = max(peak, active)
        try:
            if issuer == "AAPL" and judges[issuer] == 1:
                blocked.set()
                await release.wait()
            await asyncio.sleep(0.01)
            pair = [
                json.loads(b["text"])[k]["report.md"]
                for b, k in zip(blocks[1:], "AB", strict=True)
            ]
            vote = {
                "winner": "A" if pair[0] < pair[1] else "B",
                "reason": "scripted preference",
            }
            return web.json_response(
                {"choices": [{"message": {"content": json.dumps(vote)}}]}
            )
        finally:
            active -= 1

    async def episode(task):
        head = await client.run(
            client=policy,
            model=MODEL,
            sampling=vf.SamplingConfig(temperature=1.0),
            task_data=task.data.model_dump(mode="json"),
            run=vf.TrainRunInfo(
                id="local",
                work=vf.TrainWorkInfo(step=1, policy=vf.PolicySpan(start=0, end=0)),
            ),
            train=TrainRequest(algo=source.algo.model_dump(mode="json")),
            env_name=source.resolved_name,
            group_id=task.data.id,
        )
        if not head.ok:
            raise RuntimeError((head.last_error, [t.last_error for t in head.traces]))
        ep = saved.pop(head.id)
        batch = await sink.add(head)
        assert batch and len(batch.samples) >= 2
        plan = MicroBatchPlan(samples=batch.samples, trained_version=0, min_version=0)
        shipped = [
            payload.build_sample(payload._fetch(payload.sample_url(ref)), ref, plan)
            for ref in batch.samples
        ]
        assert len({payload.sample_url(ref) for ref in batch.samples}) == len(
            batch.samples
        )
        print(
            "batch",
            len(batch.samples),
            len(batch.cohort.episodes[0].traces),
            flush=True,
        )
        hook.discard(ep)
        advantages = []
        count = 0
        assert len(ep.traces) == 2
        if task.data.name.startswith("AAPL/"):
            assert any(
                (
                    Path(os.environ["STREETVIEW_RUNS"])
                    / trace.info["streetview_run"]
                    / "work/submission/peer.txt"
                ).is_file()
                for trace in ep.traces
            )
        for trace, h in zip(ep.traces, head.traces, strict=True):
            samples = trace_to_samples(trace)
            assert all(
                len(s.logprobs) == len(s.token_ids) == len(s.mask) for s in samples
            )
            total = sum(int(s.mask.sum()) for s in samples)
            assert total == h.trainable_tokens > 0
            assert total < sum(len(s.token_ids) for s in samples)
            assert "stock" in trace.rewards and "report" in trace.rewards
            assert len(trace.rewards) == 6
            count += total
            advantages.append(h.info["advantage"])
        assert count == sum(int(sample.mask.sum()) for sample in shipped)
        assert min(advantages) < 0 < max(advantages)
        print(
            task.data.name,
            round(time.monotonic() - started, 3),
            count,
            advantages,
            flush=True,
        )

    app = web.Application()
    app.router.add_post("/inference/v1/generate", generate)
    app.router.add_post("/v1/chat/completions", judge)
    async with TestServer(app) as server:
        url = str(server.make_url("/v1"))
        os.environ.update(
            STREETVIEW_JUDGE_URL=url,
            STREETVIEW_JUDGE_MODEL="scripted",
            STREETVIEW_JUDGE_KEY="",
            LOCAL_REPLAY_KEY="scripted",
        )
        policy = vf.TrainClientConfig(
            base_url=url, api_key_var="LOCAL_REPLAY_KEY", renderer_model_name=MODEL
        )
        worker = EnvWorker(source.env, "tcp://127.0.0.1:0", source.serve.max_concurrent)
        client = EnvClient(worker.address)
        set_episode_hook(hook)
        try:
            async with asyncio.timeout(120), asyncio.TaskGroup() as tg:
                serving = tg.create_task(worker.run())
                try:
                    slow = tg.create_task(episode(tasks["AAPL"]))
                    await blocked.wait()
                    await episode(tasks["GOOG"])
                    assert not slow.done()
                    release.set()
                    await slow
                finally:
                    release.set()
                    serving.cancel()
        finally:
            await client.close()
            set_episode_hook(None)
    print(dict(judges), sorted(turns.values()), peak)
    assert judges == {"GOOG": 10, "AAPL": 10} and peak <= 3 and len(sessions) == 5
    assert sorted(turns.values()) == [1, 2, 2, 2, 2]


if __name__ == "__main__":
    asyncio.run(main())
