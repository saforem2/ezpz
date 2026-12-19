#!/usr/bin/env bash
# vllm_sunspot.sh -- serve an LLM with vLLM on Sunspot (ezpz env) and
# port-forward it to a laptop so local coding agents can use it.
#
#   push                                (laptop)      copy this script (and vllm_sunspot_patches/) to Sunspot
#   stage   <preset|hf-id>              (login node)  download weights to tegu
#   submit  <preset|hf-id> [-n N] [-t HH:MM:SS]       qsub the server job
#   serve                               (job body)    ray + `vllm serve`
#   tunnel  [-p LOCAL_PORT]             (laptop)      ssh -L to the head node
#   expose  [-p LOCAL] [-r REMOTE] [-H HOST]  (laptop)      reverse-forward the tunnel to mbph
#   keepalive [-p LOCAL] [-i SECS] [-X]       (laptop)      supervise tunnel + expose (foreground)
#   wait    <jobid> [timeout_s]                       block until /health is 200
#   bench   [-c CONC] [-n TOK] [-r ROUNDS]           tok/s through the tunnel
#   status                                            qstat + endpoint file
#   env                                 (laptop)      print agent env exports
#
# Typical flow:
#   scripts/vllm_sunspot.sh push
#   scripts/vllm_sunspot.sh stage deepseek-v4-flash   # runs on the login node via ssh
#   (laptop)     ->  scripts/vllm_sunspot.sh submit deepseek-v4-flash -n 2 -t 04:00:00
#   (laptop)     ->  scripts/vllm_sunspot.sh tunnel      # leave running
#   (laptop)     ->  eval "$(scripts/vllm_sunspot.sh env)"
#
# NOT set -u: the module system is not set -u clean (see SKILL.md).
set -o pipefail

# ---- config (override via environment) --------------------------------------
SUNSPOT_HOST="${SUNSPOT_HOST:-sunspot}"
ACCOUNT="${ACCOUNT:-datascience}"
QUEUE="${QUEUE:-workq}"
FILESYSTEMS="${FILESYSTEMS:-tegu:home}"
# Remote (Sunspot) paths. Must be on a shared filesystem.
REMOTE_REPO="${REMOTE_REPO:-\$HOME/projects/saforem2/ezpz}" # only for src/ezpz/bin/utils.sh
REMOTE_SCRIPT="${REMOTE_SCRIPT:-\$HOME/vllm-serve/vllm_sunspot.sh}"
MODEL_ROOT="${MODEL_ROOT:-\$HOME/datascience/models}"
WORK="${SERVE_WORK:-\$HOME/vllm-serve}"
PORT="${SERVE_PORT:-8000}"
RAY_PORT="${RAY_PORT:-6379}"
TILES_PER_NODE=12 # Sunspot: 6 PVC x 2 tiles
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
# Ray prestarts one worker per CPU (208 here); each spawning 64 BLAS threads
# exhausts the job's thread limit and workers die before registering.
RAY_NUM_CPUS="${RAY_NUM_CPUS:-32}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
PBS_BIN=/opt/pbs/bin

die() {
    echo "ERROR: $*" >&2
    exit 1
}
log() { echo "[vllm_sunspot $(date +%H:%M:%S)] $*" >&2; }

# Expand a LEADING `$HOME`, `${HOME}` or `~` against this machine's HOME.
# Values written on the laptop arrive verbatim in the job; anything else is
# returned unchanged (no eval).
expand_home() {
    local v="$1"
    # shellcheck disable=SC2016
    case "${v}" in
    '$HOME'*) v="${HOME}${v#'$HOME'}" ;;
    '${HOME}'*) v="${HOME}${v#'${HOME}'}" ;;
    '~'/* | '~') v="${HOME}${v#'~'}" ;;
    esac
    printf '%s' "${v}"
}

# Values land inside a single-quoted `qsub -v '...'` list: a `,` splits the
# list and a `'` breaks out of the quoting. Reject both.
reject_qsub_unsafe() { # name value
    case "$2" in
    *,* | *\'* | *$'\n'* | *$'\r'*) die "$1 contains ',' or a quote/newline, which qsub -v cannot carry: $2" ;;
    esac
}

# Argument interpolated into a remote `bash --login -c '...'` string: allow only
# characters that can't break the quoting.
reject_arg_unsafe() { # name value
    case "$2" in
    *[!A-Za-z0-9._/-]*) die "$1 contains characters outside [A-Za-z0-9._/-]: $2" ;;
    esac
}

# ---- model presets ----------------------------------------------------------
# preset -> "<hf id>|<extra vllm args>|<served name>"
# Hub IDs verified 2026-10-14. frameworks/2026.1.0 (vllm 0.26.1.dev0+xpu) registers
# DeepseekV4ForCausalLM and KimiK25ForConditionalGeneration; Kimi-K3 (kimi_k3)
# is not registered, so it has no preset. Parser names read from that install.
resolve_preset() {
    local ds="--trust-remote-code --kv-cache-dtype fp8 --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4"
    local kimi="--trust-remote-code --tool-call-parser kimi_k2"
    case "$1" in
    deepseek-v4-flash) echo "deepseek-ai/DeepSeek-V4-Flash|${ds}|deepseek-v4-flash" ;;
    deepseek-v4-pro) echo "deepseek-ai/DeepSeek-V4-Pro|${ds}|deepseek-v4-pro" ;;
    kimi-k2.5) echo "moonshotai/Kimi-K2.5|${kimi}|kimi-k2.5" ;;
    kimi-k2.6) echo "moonshotai/Kimi-K2.6|${kimi}|kimi-k2.6" ;;
    kimi-k2.7-code) echo "moonshotai/Kimi-K2.7-Code|${kimi}|kimi-k2.7-code" ;;
    */*) echo "$1|--trust-remote-code|$(basename "$1" | tr '[:upper:]' '[:lower:]')" ;;
    *) die "unknown preset '$1' (try: deepseek-v4-flash deepseek-v4-pro kimi-k2.5 kimi-k2.6 kimi-k2.7-code, or an org/name HF id)" ;;
    esac
}

# ---- push: copy this script to Sunspot (leaves the remote git checkout alone) --
cmd_push() {
    local rwork
    rwork="$(ssh "${SUNSPOT_HOST}" "mkdir -p ${WORK} && cd ${WORK} && pwd")" || die "ssh failed"
    scp -q "$0" "${SUNSPOT_HOST}:${rwork}/vllm_sunspot.sh" || die "scp failed"
    ssh "${SUNSPOT_HOST}" "chmod +x ${rwork}/vllm_sunspot.sh"
    log "pushed to ${SUNSPOT_HOST}:${rwork}/vllm_sunspot.sh"
    # Optional runtime patches (see vllm_sunspot_patches/sitecustomize.py).
    local here
    here="$(cd "$(dirname "$0")" && pwd)"
    if [ -d "${here}/vllm_sunspot_patches" ]; then
        ssh "${SUNSPOT_HOST}" "mkdir -p ${rwork}/patches" || die "ssh failed"
        scp -q "${here}"/vllm_sunspot_patches/*.py "${SUNSPOT_HOST}:${rwork}/patches/" || die "scp of patches failed"
        log "pushed patches to ${SUNSPOT_HOST}:${rwork}/patches/"
    fi
}

# ---- stage: login node, has internet ---------------------------------------
cmd_stage() {
    [ -n "$1" ] || die "usage: stage <preset|hf-id>"
    IFS='|' read -r hf_id _ _ <<<"$(resolve_preset "$1")"
    local dest
    dest="$(eval echo "${MODEL_ROOT}")/${hf_id}"
    if [ "$(hostname -s | cut -c1-11)" != "sunspot-uan" ]; then
        reject_arg_unsafe "model preset" "$1"
        case "${REMOTE_SCRIPT}" in
        *\'* | *$'\n'*) die "REMOTE_SCRIPT must not contain a single quote or newline: ${REMOTE_SCRIPT}" ;;
        esac
        log "not on a Sunspot login node; re-running over ssh ${SUNSPOT_HOST}"
        exec ssh "${SUNSPOT_HOST}" "bash --login -c '${REMOTE_SCRIPT} stage $1'"
    fi
    mkdir -p "${dest}" || die "cannot create ${dest}"
    log "downloading ${hf_id} -> ${dest}"
    # The ~/.local/bin/hf shim can have a stale shebang; call the library directly.
    local py="${STAGE_PYTHON:-/opt/aurora/default/frameworks/aurora_frameworks-2026.1.0/bin/python3}"
    "${py}" -c 'import sys; from huggingface_hub import snapshot_download as d; print(d(sys.argv[1], local_dir=sys.argv[2], max_workers=8))' "${hf_id}" "${dest}" ||
        die "download failed (STAGE_PYTHON=${py})"
    du -sh "${dest}"
}

# ---- submit -----------------------------------------------------------------
cmd_submit() {
    local model="" nodes=2 wall="02:00:00" tp_ov="" pp_ov="" extra_env="" extra_args=""
    model="$1"
    shift
    [ -n "${model}" ] || die "usage: submit <preset|hf-id> [-n N] [-t HH:MM:SS] [-p TP] [-e KEY=VAL]... [-a ARG]..."
    while getopts "n:t:p:P:e:a:" o; do
        case "$o" in
        n) nodes="$OPTARG" ;;
        t) wall="$OPTARG" ;;
        p) tp_ov="$OPTARG" ;;
        P) pp_ov="$OPTARG" ;;                                     # pipeline stages (default: one per node); 1 => TP spans all nodes
        e) extra_env="${extra_env:+${extra_env}+}${OPTARG}" ;;    # '+'-joined (PBS -v splits on ',')
        a) extra_args="${extra_args:+${extra_args} }${OPTARG}" ;; # extra `vllm serve` args (no commas)
        *) die "bad option" ;;
        esac
    done
    resolve_preset "${model}" >/dev/null # validate early
    reject_arg_unsafe "model" "${model}"
    # These are interpolated into a single-quoted qsub -v list; reject chars
    # that would split it or break the quoting.
    local vname
    for vname in MODEL_ROOT SERVE_WORK WORK REMOTE_REPO REMOTE_SCRIPT SERVE_PYTHONPATH_PREPEND SERVE_MODEL; do
        reject_qsub_unsafe "${vname}" "${!vname}"
    done
    for vname in tp_ov pp_ov extra_env extra_args SERVE_PORT RAY_PORT MAX_MODEL_LEN GPU_MEM_UTIL RAY_NUM_CPUS; do
        reject_qsub_unsafe "${vname}" "${!vname}"
    done
    case "${REMOTE_SCRIPT} ${WORK} ${MODEL_ROOT} ${REMOTE_REPO}" in
    *[[:space:]]*) die "REMOTE_SCRIPT/SERVE_WORK/MODEL_ROOT/REMOTE_REPO must not contain whitespace (they are unquoted in the remote command)" ;;
    esac
    local script="${REMOTE_SCRIPT}"
    local vars="SERVE_MODEL=${model},SERVE_PORT=${PORT},RAY_PORT=${RAY_PORT},MAX_MODEL_LEN=${MAX_MODEL_LEN},GPU_MEM_UTIL=${GPU_MEM_UTIL},MODEL_ROOT=${MODEL_ROOT},SERVE_WORK=${WORK},REMOTE_REPO=${REMOTE_REPO},RAY_NUM_CPUS=${RAY_NUM_CPUS},SERVE_PYTHONPATH_PREPEND=${SERVE_PYTHONPATH_PREPEND:-},TP_OVERRIDE=${tp_ov},PP_OVERRIDE=${pp_ov},SERVE_EXTRA_ENV=${extra_env},SERVE_EXTRA_ARGS=${extra_args}"
    # shellcheck disable=SC2016
    local ts
    ts="$(date +%Y%m%d-%H%M%S)"
    local cmd="mkdir -p ${WORK}/logs && ${PBS_BIN}/qsub -l select=${nodes} -l walltime=${wall} -l filesystems=${FILESYSTEMS} -A ${ACCOUNT} -q ${QUEUE} -N vllm-${model##*/} -v '${vars}' -o ${WORK}/logs/${ts}.o -e ${WORK}/logs/${ts}.e -- /bin/bash ${script} serve"
    log "submitting: ${nodes} node(s), ${wall}, tp=${tp_ov:-auto}, extra_env=${extra_env:-none}, extra_args=${extra_args:-none}"
    local jobid
    jobid="$(ssh "${SUNSPOT_HOST}" "${cmd}")" || die "qsub failed"
    log "jobid: ${jobid}"
    ssh "${SUNSPOT_HOST}" "ln -sfn ${WORK}/logs/${ts}.o ${WORK}/job.o; ln -sfn ${WORK}/logs/${ts}.e ${WORK}/job.e; ln -sfn ${WORK}/logs/${ts}.o ${WORK}/logs/${jobid%%.*}.o; ln -sfn ${WORK}/logs/${ts}.e ${WORK}/logs/${jobid%%.*}.e"
    ssh "${SUNSPOT_HOST}" "echo \"\$(date -u +%FT%TZ) ${jobid%%.*} model=${model} nodes=${nodes} tp=${tp_ov:-auto} pp=${pp_ov:-nodes} env=${extra_env:-none} args=${extra_args:-none}\" >> ${WORK}/runs.log"
    echo "${jobid}"
    log "logs: ${WORK}/job.o  (endpoint file appears at ${WORK}/endpoint.env once ready)"
}

# ---- serve: runs inside the PBS job ----------------------------------------
cmd_serve() {
    # vLLM reads VLLM_PORT as the *base* for internal ports (every process scans up
    # from it and they collide across ranks/nodes), so never leak our own settings
    # into the VLLM_* namespace.
    unset VLLM_PORT VLLM_MODEL VLLM_WORK VLLM_EXTRA_ENV VLLM_EXTRA_ARGS

    # 1. non-login-shell preamble (SKILL.md: PBS gives a shell with no `module`)
    source /etc/profile 2>/dev/null || true
    command -v module >/dev/null 2>&1 || die "no module cmd after /etc/profile"
    [ -n "${MODULEPATH:-}" ] || die "MODULEPATH empty after /etc/profile"

    local work model_spec hf_id extra served model_dir
    work="$(eval echo "${SERVE_WORK:-\$HOME/vllm-serve}")"
    mkdir -p "${work}" && chmod 700 "${work}"
    mkdir -p "${work}/endpoints"
    model_spec="$(resolve_preset "${SERVE_MODEL}")" || exit 1
    IFS='|' read -r hf_id extra served <<<"${model_spec}"
    rm -f "${work}/endpoints/${served}.env" # never leave a stale endpoint from a dead job
    model_dir="$(eval echo "${MODEL_ROOT}")/${hf_id}"
    [ -f "${model_dir}/config.json" ] || die "weights not staged at ${model_dir}; run: vllm_sunspot.sh stage ${SERVE_MODEL}"

    # 2. ezpz env (repo copy of utils.sh: compute nodes have no internet)
    local repo
    repo="$(eval echo "${REMOTE_REPO:-\$HOME/projects/saforem2/ezpz}")"
    # shellcheck disable=SC1091
    source "${repo}/src/ezpz/bin/utils.sh" || die "cannot source utils.sh"
    ezpz_setup_env || die "ezpz_setup_env failed"

    command -v vllm >/dev/null 2>&1 || python3 -c 'import vllm' 2>/dev/null ||
        die "vLLM not importable in this env. Install into the ezpz venv from a login node (has internet), then resubmit."
    python3 -c 'import ray' 2>/dev/null || die "ray not importable (needed for multi-node)"

    # 3. topology
    local nodes head nnodes pp tp
    mapfile -t nodes <"${PBS_NODEFILE}"
    # unique, order-preserving
    mapfile -t nodes < <(printf '%s\n' "${nodes[@]}" | awk '!s[$0]++')
    head="${nodes[0]}"
    nnodes="${#nodes[@]}"
    # TP must divide the attention-head count (V4: 64 heads -> TP=12 is invalid).
    local heads
    heads="$(python3 -c 'import json,sys;c=json.load(open(sys.argv[1]));c=c.get("text_config",c);print(c["num_attention_heads"])' "${model_dir}/config.json")" ||
        die "cannot read num_attention_heads from config.json"
    tp="${TP_OVERRIDE:-}"
    if [ -z "${tp}" ]; then
        tp="${TILES_PER_NODE}"
        while [ "${tp}" -gt 1 ] && [ $((heads % tp)) -ne 0 ]; do tp=$((tp - 1)); done
    fi
    log "attention heads=${heads} -> tp=${tp} per node"
    # tp = tensor-parallel size PER NODE; pp = pipeline stages (default one per node).
    # With PP_OVERRIDE=1 the tensor group spans every node (tp_total = tp * nnodes).
    pp="${PP_OVERRIDE:-${nnodes}}"
    [ $((nnodes % pp)) -eq 0 ] || die "PP_OVERRIDE=${pp} must divide node count ${nnodes}"
    local tp_total=$((tp * nnodes / pp))
    [ $((heads % tp_total)) -eq 0 ] || die "tensor-parallel ${tp_total} does not divide ${heads} attention heads"
    log "nodes=${nnodes} head=${head} tp/node=${tp} tp_total=${tp_total} pp=${pp}"

    # Weights must fit. Fail early with numbers, not an OOM 20 min in.
    local wbytes hbm_total
    wbytes="$(du -sb "${model_dir}" | cut -f1)"
    hbm_total=$((nnodes * tp * 64 * 1024 * 1024 * 1024)) # 64 GiB / tile (PVC 1550)
    log "weights: $((wbytes / 1024 / 1024 / 1024)) GiB; HBM: $((hbm_total / 1024 / 1024 / 1024)) GiB (before KV cache)"
    if [ "${wbytes}" -gt $((hbm_total * 8 / 10)) ]; then
        die "weights exceed 80% of HBM on ${nnodes} node(s); submit with more nodes"
    fi

    # 4. env for vLLM on XPU, offline
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export VLLM_TARGET_DEVICE=xpu
    # Ray's Intel-GPU manager parses ids after "level_zero:" as a comma list, so
    # ALCF's default "opencl:gpu;level_zero:gpu" reads as one device ('gpu').
    local ids
    ids="$(seq -s, 0 $((TILES_PER_NODE - 1)))"
    export ONEAPI_DEVICE_SELECTOR="level_zero:${ids}"
    local node_csv
    node_csv="$(printf '%s,' "${nodes[@]}")"
    export no_proxy="${no_proxy:-},localhost,127.0.0.1,${node_csv}"
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
    # Per-run experiment knobs (submit -e KEY=VAL). Must be set before `ray start`
    # on every node so the raylet and its workers inherit them.
    # Values arrive verbatim from `submit` (qsub -v, single-quoted), so a literal
    # `$HOME` / `~` written on the laptop means the job's home. Expand only a leading
    # home reference; never eval arbitrary values.
    local extra_exports="" kv key val
    if [ -n "${SERVE_EXTRA_ENV:-}" ]; then
        local IFS_SAVE="${IFS}"
        IFS='+'
        set -f # no glob expansion of KEY=VAL entries
        for kv in ${SERVE_EXTRA_ENV}; do
            key="${kv%%=*}"
            val="$(expand_home "${kv#*=}")"
            export "${key}=${val}"
            extra_exports="${extra_exports}export ${key}=$(printf '%q' "${val}")"$'\n'
            log "extra env: ${key}=${val}"
        done
        set +f
        IFS="${IFS_SAVE}"
    fi

    # Prepend (not replace) PYTHONPATH: the module env sets its own, and the sitecustomize
    # patch dir must come first. Workers get the same line through worker_env.sh.
    # `${PYTHONPATH:+:...}`: an empty PYTHONPATH must not leave a trailing ':' (= cwd on sys.path).
    if [ -n "${SERVE_PYTHONPATH_PREPEND:-}" ]; then
        local prepend
        prepend="$(expand_home "${SERVE_PYTHONPATH_PREPEND}")"
        [ -d "${prepend}" ] || die "SERVE_PYTHONPATH_PREPEND=${prepend} does not exist on $(hostname)"
        export PYTHONPATH="${prepend}${PYTHONPATH:+:${PYTHONPATH}}"
        extra_exports="${extra_exports}export PYTHONPATH=$(printf '%q' "${prepend}")\${PYTHONPATH:+:\${PYTHONPATH}}"$'\n'
        log "PYTHONPATH prepended with ${prepend}"
    fi

    # 5. ray cluster (head here; workers over ssh with the same env)
    # Per-job file: concurrent jobs share ${work}, and a shared name let one job's
    # workers source another job's PBS_JOBID/PBS_NODEFILE/env.
    local env_file="${work}/worker_env.${PBS_JOBID%%.*}.sh"
    cat >"${env_file}" <<EOF
source /etc/profile 2>/dev/null || true
export PBS_JOBID="${PBS_JOBID}" PBS_NODEFILE="${PBS_NODEFILE}"
source "${repo}/src/ezpz/bin/utils.sh"
ezpz_setup_env >/dev/null 2>&1 || exit 1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VLLM_TARGET_DEVICE=xpu HF_HUB_OFFLINE=1
export ONEAPI_DEVICE_SELECTOR="level_zero:${ids}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
${extra_exports}
EOF
    # Advertise only `tp` GPUs per node (not all 12 tiles): otherwise Ray packs 12
    # workers onto the first node and 4 onto the second, splitting TP groups across
    # nodes. With tp per node, each pipeline stage lands on exactly one node.
    # Ray unix sockets cap at 107 bytes; PBS TMPDIR is far longer. Use a short dir.
    local rtmp="/tmp/ray${PBS_JOBID%%.*}"
    mkdir -p "${rtmp}"
    ray stop --force >/dev/null 2>&1 || true # our own job's nodes only
    ray start --head --temp-dir="${rtmp}" --node-ip-address="${head}" --port="${RAY_PORT}" --num-gpus="${tp}" --num-cpus="${RAY_NUM_CPUS}" --disable-usage-stats ||
        die "ray head failed"
    local n
    for n in "${nodes[@]:1}"; do
        log "ray worker on ${n}"
        ssh -o StrictHostKeyChecking=no "${n}" "bash -c 'source ${env_file} && ray start --temp-dir=${rtmp} --address=${head}:${RAY_PORT} --num-gpus=${tp} --num-cpus=${RAY_NUM_CPUS} --disable-usage-stats'" ||
            die "ray worker failed on ${n}"
    done
    ray status || true

    # 6. flag sanity check against the installed vLLM (fail loud, not silent)
    # Capture the help once: `vllm serve --help=all | grep -q` under pipefail fails
    # when grep exits early and vllm takes SIGPIPE, reporting a present flag as missing.
    local f help_text
    help_text="$(vllm serve --help=all 2>&1)" || true
    [ -n "${help_text}" ] || die "vllm serve --help=all printed nothing"
    for f in $(printf '%s\n' ${SERVE_EXTRA_ARGS:-} | grep -E '^--[a-z]' || true); do
        grep -q -- "${f%%=*}" <<<"${help_text}" || die "installed vllm lacks requested ${f%%=*}"
    done
    for f in --tensor-parallel-size --pipeline-parallel-size --distributed-executor-backend --served-model-name --max-model-len; do
        grep -q -- "${f}" <<<"${help_text}" || die "installed vllm lacks ${f}"
    done

    # 7. serve
    local key
    # Persistent key: downstream configs (e.g. llm-rosetta) reference it, so it
    # must survive across jobs. Generated once, 0600, never printed.
    local keyfile="${work}/api_key"
    if [ ! -s "${keyfile}" ]; then
        (
            umask 077
            python3 -c 'import secrets;print(secrets.token_urlsafe(32))' >"${keyfile}"
        )
    fi
    key="$(cat "${keyfile}")"
    (
        umask 077
        cat >"${work}/endpoints/${served}.env" <<EOF
VLLM_HOST=${head}
VLLM_PORT=${SERVE_PORT:-8000}
VLLM_API_KEY=${key}
VLLM_MODEL_NAME=${served}
PBS_JOBID=${PBS_JOBID}
EOF
    )
    cp -p "${work}/endpoints/${served}.env" "${work}/endpoint.env" # "latest"
    log "endpoint file: ${work}/endpoints/${served}.env"
    export VLLM_API_KEY="${key}" # env, not --api-key: vLLM logs argv into job.o
    # shellcheck disable=SC2086
    exec vllm serve "${model_dir}" \
        --served-model-name "${served}" \
        --host 0.0.0.0 --port "${SERVE_PORT:-8000}" \
        --tensor-parallel-size "${tp_total}" \
        --pipeline-parallel-size "${pp}" \
        --distributed-executor-backend ray \
        --max-model-len "${MAX_MODEL_LEN:-65536}" \
        --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}" \
        --enable-auto-tool-choice \
        ${extra} ${SERVE_EXTRA_ARGS:-}
}

# ---- tunnel (laptop) --------------------------------------------------------
read_endpoint() {
    local w f="endpoint.env"
    [ -n "${ENDPOINT_MODEL:-}" ] && f="endpoints/${ENDPOINT_MODEL}.env"
    w="$(ssh "${SUNSPOT_HOST}" "echo ${WORK}")" || die "ssh to ${SUNSPOT_HOST} failed (bastion MFA? open a master: ssh ${SUNSPOT_HOST})"
    ssh "${SUNSPOT_HOST}" "cat ${w}/${f}" 2>/dev/null || die "no ${f} yet; job not ready (see: status)"
}

cmd_tunnel() {
    local lport="${PORT}"
    while getopts "p:" o; do case "$o" in p) lport="$OPTARG" ;; *) die "bad option" ;; esac done
    local ep VLLM_HOST VLLM_PORT
    ep="$(read_endpoint)" || exit 1
    VLLM_HOST="$(sed -n 's/^VLLM_HOST=//p' <<<"${ep}")"
    VLLM_PORT="$(sed -n 's/^VLLM_PORT=//p' <<<"${ep}")"
    # A previous job's forward lives in the ssh ControlMaster; drop it first.
    local state="${HOME}/.cache/vllm_sunspot/tunnel_${lport}"
    mkdir -p "$(dirname "${state}")"
    if [ -f "${state}" ]; then
        ssh -O cancel -L "$(cat "${state}")" "${SUNSPOT_HOST}" 2>/dev/null && log "cancelled previous forward $(cat "${state}")"
    fi
    echo "${lport}:${VLLM_HOST}:${VLLM_PORT}" >"${state}"
    log "forwarding localhost:${lport} -> ${VLLM_HOST}:${VLLM_PORT} via ${SUNSPOT_HOST} (Ctrl-C to stop)"
    exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
        -L "${lport}:${VLLM_HOST}:${VLLM_PORT}" "${SUNSPOT_HOST}"
}

cmd_env() {
    local ep key name lport="${PORT}"
    ep="$(read_endpoint)" || exit 1
    key="$(sed -n 's/^VLLM_API_KEY=//p' <<<"${ep}")"
    name="$(sed -n 's/^VLLM_MODEL_NAME=//p' <<<"${ep}")"
    cat <<EOF
export OPENAI_BASE_URL=http://localhost:${lport}/v1
export OPENAI_API_KEY=${key}
export VLLM_MODEL=${name}
EOF
}

cmd_status() {
    ssh "${SUNSPOT_HOST}" "${PBS_BIN}/qstat -u \$USER; echo ---; tail -n 15 ${WORK}/job.o 2>/dev/null; echo ---; sed 's/^VLLM_API_KEY=.*/VLLM_API_KEY=<redacted>/' ${WORK}/endpoint.env 2>/dev/null"
}

# ---- expose: reverse-forward the local tunnel to another machine -------------
# Lets a service on that machine (llm-rosetta on mbph) reach the Sunspot server
# through THIS machine's already-authenticated tunnel -- no second bastion login.
cmd_expose() {
    local lport="${PORT}" rport="${EXPOSE_PORT:-28000}" host="${EXPOSE_HOST:-mbph}"
    while getopts "p:r:H:" o; do
        case "$o" in
        p) lport="$OPTARG" ;;
        r) rport="$OPTARG" ;;
        H) host="$OPTARG" ;;
        *) die "bad option" ;;
        esac
    done
    curl -s -m 5 -o /dev/null "http://localhost:${lport}/health" || log "WARN: localhost:${lport} not answering yet (is the tunnel up and the job healthy?)"
    log "reverse forward: ${host} 127.0.0.1:${rport} -> this machine localhost:${lport} (Ctrl-C to stop)"
    exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ControlPath=none \
        -R "127.0.0.1:${rport}:127.0.0.1:${lport}" "${host}"
}

# ---- keepalive: supervise tunnel + expose for a long-running server ------------
# Foreground loop (run it under nohup/tmux). Re-creates the local forward when the
# server stops answering and respawns `expose` when it dies. It cannot re-do bastion
# MFA: if the ssh ControlMaster is gone it says so and waits for `ssh sunspot`.
cmd_keepalive() {
    local lport="${PORT}" every=30 expose_pid="" tunnel_pid="" fails=0
    local do_expose=1
    while getopts "p:i:X" o; do
        case "$o" in
        p) lport="$OPTARG" ;;
        i) every="$OPTARG" ;;
        X) do_expose=0 ;;
        *) die "bad option" ;;
        esac
    done
    trap '[ -n "${expose_pid}" ] && kill "${expose_pid}" 2>/dev/null; [ -n "${tunnel_pid}" ] && kill "${tunnel_pid}" 2>/dev/null; exit 0' INT TERM
    log "keepalive: local port ${lport}, check every ${every}s, expose=${do_expose}"
    while true; do
        if curl -s -m 8 -o /dev/null -f "http://localhost:${lport}/health"; then
            [ "${fails}" -gt 0 ] && log "keepalive: server reachable again"
            fails=0
        else
            fails=$((fails + 1))
            if ! ssh -O check "${SUNSPOT_HOST}" 2>/dev/null; then
                log "keepalive: no ssh master for ${SUNSPOT_HOST}; run 'ssh ${SUNSPOT_HOST}' (MFA) -- waiting"
            elif [ "${fails}" -ge 2 ]; then
                log "keepalive: health failing (${fails}x); re-reading endpoint and re-forwarding"
                [ -n "${tunnel_pid}" ] && kill "${tunnel_pid}" 2>/dev/null
                "$0" tunnel -p "${lport}" >/dev/null 2>&1 &
                tunnel_pid=$!
                sleep 5
            fi
        fi
        if [ "${do_expose}" -eq 1 ] && { [ -z "${expose_pid}" ] || ! kill -0 "${expose_pid}" 2>/dev/null; }; then
            "$0" expose -p "${lport}" >/dev/null 2>&1 &
            expose_pid=$!
            log "keepalive: expose (re)started pid ${expose_pid}"
        fi
        sleep "${every}"
    done
}

# ---- wait: block until the server answers /health (or the job dies) ----------
cmd_wait() {
    local jobid="$1" limit="${2:-1800}" t0=$SECONDS r
    [ -n "${jobid}" ] || die "usage: wait <jobid> [timeout_s]"
    jobid="${jobid%%.*}"
    while [ $((SECONDS - t0)) -lt "${limit}" ]; do
        r="$(
            ssh "${SUNSPOT_HOST}" bash -s "${jobid}" <<'REMOTE' 2>&1 | tail -1
j=$1
if ! /opt/pbs/bin/qstat "$j" >/dev/null 2>&1; then echo ENDED; exit; fi
st=$(/opt/pbs/bin/qstat -f "$j" 2>/dev/null | grep -m1 job_state | awk '{print $3}')
if [ "$st" = Q ]; then echo QUEUED; exit; fi
found=0
for e in ~/vllm-serve/endpoints/*.env; do
    [ -f "$e" ] || continue
    . "$e"
    case "$PBS_JOBID" in
    "$j".*)
        c=$(curl -s -o /dev/null -m 5 -w '%{http_code}' "http://$VLLM_HOST:$VLLM_PORT/health")
        echo "state=$st health=$c"
        found=1
        break
        ;;
    esac
done
[ "$found" = 0 ] && echo "state=$st starting"
REMOTE
        )"
        log "job ${jobid}: ${r}"
        case "${r}" in
        *health=200*) return 0 ;;
        ENDED*) return 1 ;;
        esac
        sleep 30
    done
    return 2
}

# ---- bench: tok/s through the tunnel (run after `tunnel`) --------------------
cmd_bench() {
    local conc=1 ntok=128 reqs=3
    while getopts "c:n:r:" o; do
        case "$o" in
        c) conc="$OPTARG" ;;
        n) ntok="$OPTARG" ;;
        r) reqs="$OPTARG" ;;
        *) die "bad option" ;;
        esac
    done
    local ep key name
    ep="$(read_endpoint)" || exit 1
    key="$(sed -n 's/^VLLM_API_KEY=//p' <<<"${ep}")"
    name="$(sed -n 's/^VLLM_MODEL_NAME=//p' <<<"${ep}")"
    BENCH_KEY="${key}" BENCH_MODEL="${name}" BENCH_URL="http://localhost:${PORT}/v1/chat/completions" BENCH_CONC="${conc}" BENCH_NTOK="${ntok}" BENCH_REQS="${reqs}" python3 - <<'PY'
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
url, key, model = os.environ["BENCH_URL"], os.environ["BENCH_KEY"], os.environ["BENCH_MODEL"]
conc, ntok, reqs = int(os.environ["BENCH_CONC"]), int(os.environ["BENCH_NTOK"]), int(os.environ["BENCH_REQS"])
def one(i):
    body = json.dumps({"model": model, "max_tokens": ntok, "temperature": 0, "ignore_eos": True,
        "messages": [{"role": "user", "content": f"Explain, in detail, how hash maps work (variant {i})."}]}).encode()
    rq = urllib.request.Request(url, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(rq, timeout=900) as r:
        d = json.load(r)
    return d["usage"]["completion_tokens"], time.time() - t
print(f"warmup (1 req, {ntok} tok) ...", flush=True)
n, dt = one(0); print(f"  warmup: {n} tok in {dt:.1f}s = {n/dt:.2f} tok/s")
for rnd in range(reqs):
    t = time.time()
    with ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(one, range(1, conc + 1)))
    wall = time.time() - t
    tot = sum(r[0] for r in res)
    print(f"round {rnd+1}: conc={conc} total {tot} tok in {wall:.1f}s = {tot/wall:.2f} tok/s aggregate; per-req {tot/conc/wall:.2f} tok/s")
PY
}

# ---- dispatch ---------------------------------------------------------------
sub="${1:-}"
[ -n "${sub}" ] && shift
case "${sub}" in
push) cmd_push ;;
stage) cmd_stage "$@" ;;
submit) cmd_submit "$@" ;;
serve) cmd_serve ;;
tunnel) cmd_tunnel "$@" ;;
expose) cmd_expose "$@" ;;
keepalive) cmd_keepalive "$@" ;;
wait) cmd_wait "$@" ;;
bench) cmd_bench "$@" ;;
env) cmd_env ;;
status) cmd_status ;;
*)
    sed -n '2,24p' "$0"
    exit 2
    ;;
esac
