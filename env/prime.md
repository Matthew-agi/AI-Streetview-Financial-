# Running Streetview on Prime RL

One episode represents one issuer, evidence version and cutoff. The [Streetview environment](streetview_env/prime.py) runs independent analysts as separate trainable traces within that episode. Each analyst has its own research container. Prime intercepts the analyst and researcher calls. The host owns historical labels, scoring and the external judge.

## What was verified

The [offline replay](tests/prime_replay.py) used the June 2021 Apple and Google tasks with two attempts per company. The policy endpoint returned scripted tool calls and synthetic log probabilities. A local HTTP server supplied scripted preferences. No weights were loaded. Qwen/Qwen3.5-0.8B supplied the tokenizer and renderer because Prime includes a matching small-model launch recipe.

- The replay parsed the [one-update configuration](configs/prime-smoke.toml), started a Prime environment worker and sent both companies through its environment client over a local socket. It held the first policy request until the second analyst entered inference.
- It held one Apple judgment open, then launched Google. Google's two traces reached Prime's TrainSink and produced a complete batch while Apple was still waiting. Only then did the test release Apple.
- The two batches contained four analyst traces. One Apple analyst also launched a child researcher, giving a total of five training branches. The replay fetched the payloads, checked token masks and log probabilities, and verified opposite GRPO advantages within each company. The four scripted forecasts were identical within company, so the difference came from the report reward.
- Twenty section requests were made. At most three were active concurrently across the worker. No factual dispute was injected in this replay. Separate unit tests cover pending disputes and ready pairs within a larger cohort.

The test drives dispatch order explicitly and accepts both cohorts into the curriculum. It exercises the real Verifiers training client, worker, payload store, GRPO and batch assembly. It does not measure vLLM throughput, hosted judge latency, optimizer progress or policy staleness under load.

## Prepare a release

Start from the Streetview repository root. Follow the [data and Docker setup](README.md) to build the dated view, private cases, pinned nano-RLM checkout and worker image. These commands assume the example June paths. Run the staging command once per dated view, serially, on each Docker host that will run the environment.

```sh
cd env
export STREETVIEW_ENV="$PWD"
export STREETVIEW_NANO_PYTHON="$STREETVIEW_ENV/outputs/nano-rlm/.venv/bin/python"
export STREETVIEW_RELEASE="$STREETVIEW_ENV/outputs/prime/train"
export STREETVIEW_TASKS="$STREETVIEW_RELEASE/tasks.jsonl"
export STREETVIEW_RUNS="$STREETVIEW_ENV/outputs/prime/runs"

.venv/bin/python -m research_run.prime_stage outputs/market21 outputs/private21 \
  "$STREETVIEW_RELEASE" --image streetview-worker:local
```

The [stager](research_run/prime_stage.py) checks packet and label consistency, hashes the dated evidence and populates a shared read-only Docker volume. Rollouts reuse the volume without scanning the archive. Different views occupy different volumes. Storage grows with the sum of staged views, even for overlapping history. Keep the original dated directories immutable. The verifier reads them. Use separate release directories for training and held-out data. Build a new release when changing cases, labels or analyst instructions.

The sampler reads only tasks.jsonl. Every worker needs the corresponding local release, Docker volume and image, host Docker access, the separate nano-RLM interpreter, and writable run storage. When using multiple hosts, paths can be host-local but public task IDs must agree. Run directories contain reports, code, model sessions and cohort decisions. No grade files are mounted in analyst containers.

The June release has market labels only. A full release needs historical return observations and dated reference populations. Seven driver targets additionally require the reconciled trailing statements described in the [financial data contract](README.md). Downloading filings alone does not construct those records. The pilot sector mapping and mixed peer basket remain pilot-specific limitations.

## Install the training stack

The tested source is [Prime RL 97e943f](https://github.com/PrimeIntellect-ai/prime-rl/tree/97e943f13c649ee0170f3a6ae657cfa199ac9065) with [Verifiers cb3f8a0](https://github.com/PrimeIntellect-ai/verifiers/tree/cb3f8a0afedb339f0b3e5e7afeac2cefc48fd362). From the same shell on the Linux training machine, install the pinned stack with Python 3.12. Keep nano-RLM in its own environment because it uses a different MCP dependency.

```sh
git clone https://github.com/PrimeIntellect-ai/prime-rl.git "$STREETVIEW_ENV/outputs/prime-rl"
cd "$STREETVIEW_ENV/outputs/prime-rl"
git checkout 97e943f13c649ee0170f3a6ae657cfa199ac9065
git -c 'url.https://github.com/.insteadOf=git@github.com:' submodule update --init -- \
  deps/verifiers deps/renderers deps/prime-envs deps/pydantic-config deps/prime-kernels
uv sync --locked --extra gpu --python 3.12
uv pip install --python .venv/bin/python "$STREETVIEW_ENV"
```

Use the installed executables after installing Streetview. A fresh project sync can remove the separately installed plugin. To run the scripted integration check against a prepared June release, cache the Qwen/Qwen3.5-0.8B tokenizer and run the command below. The script routes inference and judging to loopback.

```sh
.venv/bin/python "$STREETVIEW_ENV/tests/prime_replay.py"
```

## Launch the one-update GPU check

The example follows Prime's [64k model recipe](https://github.com/PrimeIntellect-ai/prime-rl/blob/97e943f13c649ee0170f3a6ae657cfa199ac9065/recipes/qwen3.5-0.8b/rl.toml) and [two-H100 layout](https://github.com/PrimeIntellect-ai/prime-rl/blob/97e943f13c649ee0170f3a6ae657cfa199ac9065/recipes/qwen3.5-0.8b/gpu/rl/h100.toml). This is a compatibility example. Production policy choice, GPU fit and throughput remain open. The example sets one trainer GPU and one inference GPU and needs the model weights. Its context window and the analyst's cumulative output budget are independent.

Supply STREETVIEW_JUDGE_URL, STREETVIEW_JUDGE_MODEL and any required STREETVIEW_JUDGE_KEY in the environment worker's shell. The endpoint must accept images. No judge is selected automatically. Enabling env.fact_check also requires the separate verifier settings in [.env.example](../.env.example). The Prime analyst uses the training policy through interception. It requires no OpenRouter analyst credential.

The following command runs real training and sends real judge requests.

```sh
.venv/bin/rl @ "$STREETVIEW_ENV/configs/prime-smoke.toml"
```

## Where waiting occurs

| Setting | Value in the integration recipe | Effect |
|---|---:|---|
| group_size | 1 | Prime draws one complete episode per task selection. A larger value creates additional episodes and an outer wait. |
| env.attempts | 2 | Two trainable reports share one case. Each gets its own forecast and report reward. |
| env.max_concurrent_agents | 2 | Both analysts can start together. The underlying Verifiers default of one would serialize them. |
| In-flight episodes | 2 | Two cases can overlap. The example can occupy four 1-core, 2 GiB analyst containers and up to eight policy calls including child agents. Reserve additional capacity for host processes and the training stack. |
| batch_size | 2 | Two usable analyst traces can supply one batch. A child branch contributes tokens to its parent's trace. |
| env.judge_concurrency | 3 | Shared per worker process, including verification. Multiple processes multiply the possible endpoint load. |

The [dispatcher](https://github.com/PrimeIntellect-ai/prime-rl/blob/97e943f13c649ee0170f3a6ae657cfa199ac9065/src/prime_rl/orchestrator/dispatcher.py) counts episodes. An episode occupies a permit during grading, even after releasing its research containers. A ready pair can start judging before later attempts finish. A waiting pair holds no judge slot. A fully busy judge pool can queue other requests. A training batch still waits for enough usable traces. A full pool of unfinished episodes leaves no room to start another.

Each episode with n attempts makes 10 × n × (n − 1) / 2 section requests. Two, four and eight attempts therefore require 10, 60 and 280 requests respectively. A flagged disagreement with evidence adds one verifier request. At two attempts, three judge slots and mean request time L seconds, the judge capacity ceiling is 3 / (10 × L) cohorts per second per worker before endpoint rate limits. A single otherwise idle pair needs four waves of equal-duration requests. These are capacity calculations, not latency measurements.

An interrupted analyst fails its episode. A pending dispute saves the comparison and financial scores and excludes the cohort from training. There is no automatic later insertion into a training batch. Neither path assigns a zero reward. [GRPO](https://github.com/PrimeIntellect-ai/prime-rl/blob/97e943f13c649ee0170f3a6ae657cfa199ac9065/src/prime_rl/orchestrator/algo/grpo.py) skips equal-reward groups. Prime's pinned default of strict staleness at 16 versions can drop slow groups. These filters can reduce the number of training samples that arrive.

For a live throughput check, measure completed and admitted cohorts, per-episode analyst and grading times, actual concurrent generations, judge queueing, stale drops, trainer wait for batches and optimizer steps. Compare at the same batch size and training stage. The two-episode integration bounds show independence only.
