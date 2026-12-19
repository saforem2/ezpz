# 🛰️ vLLM on Sunspot

`scripts/vllm_sunspot.sh` submits a `vllm serve` job on Sunspot, forwards its
OpenAI-compatible port to a laptop, and benchmarks it. It was written to drive
coding agents from `DeepSeek-V4-Flash` and `Kimi-K2.7-Code`.

> [!NOTE]
> Tested on `frameworks/2026.1.0` (`vllm 0.26.1.dev0+xpu`, `ray 2.56.1`).
> `DeepSeek-V4-Flash` serves at about 3 tok/s. `Kimi-K2.7-Code` serves at 8.6
> tok/s single-stream and 22-23 tok/s at 4 concurrent requests, and died at 8
> concurrent. The defaults match the author's setup; every path and name below
> is overridable.

## Quickstart

```bash
ssh sunspot                       # opens the ControlMaster (bastion MFA)
scripts/vllm_sunspot.sh push      # copies the script and vllm_sunspot_patches/
scripts/vllm_sunspot.sh stage deepseek-v4-flash   # login node: has internet

scripts/vllm_sunspot.sh submit deepseek-v4-flash -n 1 -t 04:00:00 -p 4 \
  -e ZE_ENABLE_API_TRACING=0 -e NEO_CACHE_PERSISTENT=1 \
  -e 'NEO_CACHE_DIR=$HOME/vllm-serve/neo_cache'
scripts/vllm_sunspot.sh wait <jobid>
ENDPOINT_MODEL=deepseek-v4-flash scripts/vllm_sunspot.sh tunnel -p 8000
eval "$(ENDPOINT_MODEL=deepseek-v4-flash scripts/vllm_sunspot.sh env)"
```

Compute nodes have no internet, so weights are staged on a login node first.
`stage` calls `huggingface_hub.snapshot_download` from the frameworks Python
(the `hf` shim on Sunspot has a stale shebang).

## Subcommands

| Subcommand | Runs on | Does |
| --- | --- | --- |
| `push` | laptop | copies the script and `vllm_sunspot_patches/*.py` to `~/vllm-serve/` |
| `stage <preset>` | login node | downloads weights to `$MODEL_ROOT` |
| `submit <preset> [-n N] [-t HH:MM:SS] [-p TP] [-P PP] [-e K=V]... [-a ARG]...` | laptop | `qsub` on `workq` |
| `serve` | job | `ezpz_setup_env`, Ray cluster, `vllm serve` |
| `tunnel -p PORT` | laptop | `ssh -L` to the head node through `sunspot` |
| `expose -p LOCAL -r REMOTE -H HOST` | laptop | `ssh -R`, so another machine reaches the tunnel |
| `keepalive` | laptop | re-creates `tunnel` and `expose` when the server stops answering |
| `wait <jobid> [secs]` | laptop | blocks until `/health` is 200 or the job ends |
| `bench -c C -n TOK -r ROUNDS` | laptop | tok/s through the tunnel |
| `status`, `env` | laptop | `qstat` plus log tail; `OPENAI_BASE_URL` / `OPENAI_API_KEY` exports |

Presets: `deepseek-v4-flash`, `deepseek-v4-pro`, `kimi-k2.5`, `kimi-k2.6`,
`kimi-k2.7-code`, or any `org/name`. `kimi-k3` has no preset: the installed
`vllm` does not register `kimi_k3`.

`keepalive` cannot redo bastion MFA. If the `sunspot` ControlMaster dies it logs
that and waits for `ssh sunspot`.

## Environment

| Variable | Default | Meaning |
| --- | --- | --- |
| `SUNSPOT_HOST` | `sunspot` | ssh alias |
| `ACCOUNT`, `QUEUE`, `FILESYSTEMS` | `datascience`, `workq`, `tegu:home` | PBS flags |
| `SERVE_WORK` | `$HOME/vllm-serve` | logs, endpoints, `api_key`, `runs.log` |
| `MODEL_ROOT` | `$HOME/datascience/models` | where `stage` writes |
| `SERVE_PORT` | `8000` | local port for `tunnel`, `bench`, `env` |
| `ENDPOINT_MODEL` | unset | read `endpoints/<name>.env` instead of the latest |
| `MAX_MODEL_LEN`, `GPU_MEM_UTIL` | `65536`, `0.90` | passed to `vllm serve` |
| `RAY_NUM_CPUS` | `32` | Ray CPUs per node; the 2-node Kimi runs that worked used `8` |
| `EXPOSE_HOST`, `EXPOSE_PORT` | `mbph`, `28000` | target of `expose` |
| `REMOTE_REPO` | `$HOME/projects/saforem2/ezpz` | checkout on Sunspot, for `src/ezpz/bin/utils.sh` |
| `SERVE_PYTHONPATH_PREPEND` | unset | directory prepended to `PYTHONPATH` in the job |

Job settings use the `SERVE_*` prefix on purpose. `vllm` reads `VLLM_PORT` as the
base for its internal ports, and a job-level `VLLM_PORT=8000` made ranks collide
on `8001` (`EADDRINUSE`).

The server key is generated once into `$SERVE_WORK/api_key` (mode 600) and reused
by every job, so downstream configs do not change between submissions.

## Layouts and results

`DeepSeek-V4-Flash` (149 GiB), 1 node, tok/s through the tunnel:

| Layout / env | `c=1` | `c=4` aggregate |
| --- | --- | --- |
| TP=8 | 2.28 | 2.12 |
| TP=4 | 2.49 | 3.12 |
| TP=4 + `NEO_CACHE_PERSISTENT=1` + `ZE_ENABLE_API_TRACING=0` | 2.55-2.60 | 3.32 |

Decode is bound by `mhc_pre_torch`, an unfused PyTorch fallback for V4's
hyper-connection layers (47% of decode in `py-spy`). TP and driver-cache changes
do not move it.

`Kimi-K2.7-Code` (555 GiB), 2 nodes, `--enable-expert-parallel`:

| Layout | Result |
| --- | --- |
| TP=8 x PP=2 | `c=1` 8.6 and 7.8 tok/s; deadlocks at `c=4` |
| TP=8 x PP=2 + `sitecustomize` one-batch patch | `c=4` 22-23 tok/s aggregate; `c=8` dies with `TimeoutError: RPC call to execute_model timed out` |
| TP=16 (`-P 1`) | stalls in sampler warmup behind one slow rank |

Expert parallel cuts the weight load from an estimated 75 minutes to 983-1121 s:
with plain TP every rank loads a slice of all 384 experts in every layer.

## Failure modes

| Symptom | Cause | Fix in the script |
| --- | --- | --- |
| `AF_UNIX path length cannot exceed 107 bytes` | PBS `TMPDIR` too long for Ray sockets | Ray `--temp-dir /tmp/ray<jobid>` |
| `raylet with 12 GPU, but ONEAPI_DEVICE_SELECTOR contains ['gpu']` | ALCF default selector parses as one device | `ONEAPI_DEVICE_SELECTOR=level_zero:0,...,11` |
| `attention heads (64) must be divisible by tensor parallel size (12)` | TP=12 | TP is the largest divisor of `num_attention_heads` that fits |
| `fp8_ds_mla layout only supports fp8 kv-cache, got auto` | KV dtype | `--kv-cache-dtype fp8` in the DeepSeek presets |
| Ray workers die before registering | 208 prestarted workers x 64 BLAS threads | `--num-cpus`, `OPENBLAS_NUM_THREADS=1` |
| `port 8001 ... EADDRINUSE` | job-level `VLLM_PORT` | `SERVE_*` settings, `VLLM_*` unset in the job |
| 12 workers on one node, 4 on the other | Ray packs by GPU count | `ray start --num-gpus <tp>` per node |
| `mat2 is on xpu:3, different from other tensors on xpu:7` | shared AOT compile cache has a device index baked in | `-e VLLM_DISABLE_COMPILE_CACHE=1 -e VLLM_USE_AOT_COMPILE=0` and a fresh `VLLM_CACHE_ROOT` |
| head node drops `sshd`, API server never binds | PBS cgroup `pids.max = 8192`; probable thread exhaustion | `-e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8`, `RAY_NUM_CPUS=8` |
| engine stops at 4 concurrent requests; stage-0 ranks in `isend_tensor_dict`, stage-1 in `irecv_tensor_dict` | two micro-batches in flight over `xccl` point-to-point | `vllm_sunspot_patches/sitecustomize.py` (below) |

The thread-exhaustion cause is probable, not confirmed: the head node could not
be reached to count threads. The deadlock cause is a theory; the patch fixed
`c=4` and did not fix `c=8`.

### One in-flight batch under PP

`vllm` sets `VllmConfig.max_concurrent_batches` to the pipeline size, so two
batches overlap across stages. The patch returns 1 instead. Concurrent requests
still batch together inside each step. It loads through an import hook, only
when `SERVE_FORCE_SINGLE_BATCH=1`.

Set this only when you see the cross-stage hang (stage-0 in `isend_tensor_dict`,
stage-1 in `irecv_tensor_dict`). Every pipeline-parallel run that picks up this
`sitecustomize` gets batches serialized, including runs that have nothing to do
with the hang, so do not set it as a default and remove it once the upstream fix
lands. It also logs rather than fails if patching fails — if the job log has no
`[sitecustomize] VllmConfig.max_concurrent_batches forced to 1` line, the patch
did not apply and the hang will still be there.

```bash
SERVE_PYTHONPATH_PREPEND='$HOME/vllm-serve/patches' RAY_NUM_CPUS=8 \
scripts/vllm_sunspot.sh submit kimi-k2.7-code -n 2 -t 03:00:00 \
  -a --enable-expert-parallel -a --max-num-batched-tokens -a 4096 \
  -e SERVE_FORCE_SINGLE_BATCH=1 -e VLLM_DISABLE_COMPILE_CACHE=1 \
  -e VLLM_USE_AOT_COMPILE=0 -e 'VLLM_CACHE_ROOT=$HOME/vllm-serve/vllm_cache_kimi' \
  -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e ZE_ENABLE_API_TRACING=0
```

Single-quote any `$HOME` in `-e` values and `SERVE_PYTHONPATH_PREPEND`. Unquoted,
your laptop's shell expands it to `/Users/...` before `submit` runs. Quoted, the
job expands a leading `$HOME` or `~` to your Sunspot home, and stops if the
prepended directory does not exist there.

The job log shows `[sitecustomize] VllmConfig.max_concurrent_batches forced to 1`
from the engine core and from each worker when it applied.
`--max-num-batched-tokens 32768` does not fit: the profiling pass leaves no KV
cache (`No available memory for the cache blocks`); the default here is 2048.

## Verification

Through the tunnel, with the persistent key:

| Check | `deepseek-v4-flash` | `kimi-k2.7-code` |
| --- | --- | --- |
| streaming | 29 chunks, first token 3.7 s | 40 chunks, first token 2.7 s |
| tool call | `get_weather({"city":"Chicago"})`, `finish_reason=tool_calls` | same |
| `/v1/messages` | works with `Authorization: Bearer`; 401 with `x-api-key` | works with Bearer |

Claude Code against the endpoint directly needs `ANTHROPIC_AUTH_TOKEN`, not
`ANTHROPIC_API_KEY`.

Not verified: a prompt longer than 8k tokens (chunked prefill under the patch),
Kimi past `c=4`, and an agent driving the endpoint. Kimi's reasoning text arrives
in `content`; no reasoning parser was found for it.

## Debugging

- `py-spy` is not installed on Sunspot. Install it into a private directory
  (`pip install --target ~/vllm-serve/tools py-spy` from the frameworks Python on
  a login node) and run `py-spy dump --pid <worker> [--native] [--locals]` on the
  compute node. A crashed worker is invisible in the engine log until the others
  time out; the stacks of the survivors found the compile-cache crash.
- `cat /sys/fs/cgroup/jobs/<jobid>/pids.current` on each node shows the thread
  budget against `pids.max`.
- `ssh -n <node> "cmd"` from the login node works; `ssh -n` with a heredoc
  silently discards the heredoc.
- Compute nodes refuse SSH for about a minute after a job starts. An
  "unreachable" probe at `+0m` is not exhaustion.
