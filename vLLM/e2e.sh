#!/usr/bin/env bash
# DeepSeek V4 end-to-end A/B on the MI350P box: aiter main vs main + Lamport all-reduce branch.
# Run on the host.
#
#   ./e2e.sh build             # build both aiter images (./Dockerfile), then IMAGE_A and IMAGE_B (the vLLM fork on each)
#   ./e2e.sh build-fork        # only the fork layer: IMAGE_A on AITER_A, IMAGE_B on AITER_B (aiter images must exist)
#   ./e2e.sh check             # preflight: images, vLLM all-reduce path, model
#   ./e2e.sh run               # check, then the A/B benchmark, then the summary
#   ./e2e.sh profile           # check, then one torch-profiled run per server
#   ./e2e.sh smoke             # check, then only start each server, smoke-test it, stop it
#   ./e2e.sh eval              # check, then the accuracy eval (lm-eval) of the arms in ARMS_EVAL
#   ./e2e.sh summary <dir>     # summary table of a finished run
#   ./e2e.sh eval-summary <dir> # accuracy table of a finished eval run
#   ./e2e.sh all               # build + run
#
# Settings are environment variables, e.g. TPS="8" ./e2e.sh run. See below.
# GPUs are taken through gpuq (waits in the queue; GPUS=0,1,.. for exact GPUs, GPUQ=0 to bypass).
# The defaults are for MI350P. On MI350X (8 XCDs, 256 CUs, 252 GiB), every image
# built for it, the baseline too, and the model in ~/huggingface/hub
# (hf download deepseek-ai/DeepSeek-V4-Pro-0813 --cache-dir ~/huggingface/hub):
#   export AITER_CU_NUM=256 AITER_NUM_XCDS=8 GPU_GIB=252 HF_HUB=~/huggingface/hub \
#     AITER_A=vllm-aiter-main-mi350x AITER_B=vllm-aiter-lamport-mi350x \
#     IMAGE_A=vllm-aiter-main-prefill-mi350x IMAGE_B=vllm-aiter-lamport-prefill-mi350x
#   ./e2e.sh build
#   ./e2e.sh eval                                      # TP8, RULER at 64k
#   TPS=4 GPU_MEM_UTIL=0.92 MAX_MODEL_LEN=65536 ./e2e.sh eval   # fits 2.4 64k prompts
#
# For every (TP, image) "run" starts one server, checks that it answers,
# records which all-reduce path vLLM took, runs the benchmark scenarios and
# stops the server. "smoke" does the same without the benchmark scenarios. The images alternate per TP so that slow drift does not
# favour one of them.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

MODEL=${MODEL:-deepseek-ai/DeepSeek-V4-Pro-0813}
# A hub cache that already holds the model: a fresh download is ~830 GiB and
# may not finish within READY_TIMEOUT.
HF_HUB=${HF_HUB:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
CACHE_ROOT=${CACHE_ROOT:-$HOME/.cache/vllm-e2e}
# Bare aiter images from ./Dockerfile: A = aiter main, B = main + Lamport branch.
AITER_A=${AITER_A:-vllm-aiter-main}
AITER_B=${AITER_B:-vllm-aiter-lamport}
# The images the arms run: the bare ones + the vLLM fork (Dockerfile.vllm-fork),
# which dispatches all-reduce to aiter's quick-allreduce. Both arms get the same
# vLLM changes, so they differ only by aiter. The fork image also has lm-eval.
IMAGE_A=${IMAGE_A:-vllm-aiter-main-prefill}
IMAGE_B=${IMAGE_B:-vllm-aiter-lamport-prefill}
# The arms to compare: "tag,image[,VAR=value...]" separated by spaces. Each arm
# gets its own server; VAR=value overrides the image's environment for that arm.
# The first arm is the reference the summary's deltas are against. Tags are \w+.
# Default: the A/B of aiter main vs main + the Lamport all-reduce branch, both with the vLLM fork.
ARMS=${ARMS:-"main,$IMAGE_A lamport,$IMAGE_B"}
# The accuracy eval. base is the baseline: aiter main with the vLLM fork (IMAGE_A),
# quick-reduce off; it is the reference the deltas are against, so the summary
# answers "did the Lamport changes move accuracy". Then both images with INT4
# quick-reduce, plus the Lamport image with it off.
# exact turns quick-reduce off, so every all-reduce is exact (aiter's
# CustomAllreduce, FlyDSL one-shot included). flyqr is the image as built: the
# FlyDSL INT4 mesh/ring serves plain all-reduce, and the quantized fused AR+RMSNorm
# serves its own windows. flyqr_floor is flyqr with the mesh floor raised to
# EVAL_FLOOR_BYTES, above a decode step's payload, so decode stays exact (the
# one-shot) and only larger payloads (prefill) are INT4. The fused window has its
# own floor, raised as well: the fused AR+RMSNorm is DeepSeek V4's main decode
# all-reduce, and its default mesh window (from 128 KiB at TP8/PCIe) would
# otherwise still quantize decode. The ring window starts at 24 MiB (none on xGMI),
# far above decode, so its floor is left alone: raising it past the mesh window's
# end would open a gap. exact2 repeats exact, last, so that exact vs exact2 is
# the run-to-run noise (batch composition at concurrency 64, drift over the run):
# the yardstick for the other arms' discordant questions and identical outputs.
# 8 MiB is the HIP quick-reduce's own floor for INT4 at TP8 (_QR_MIN_SIZE in
# aiter/dist/device_communicators/quick_all_reduce.py: the (float16, 8) row, which
# applies to bf16 too, as AITER_QUICK_REDUCE_CAST_BF16_TO_FP16 defaults to 1), so
# this arm quantizes the same payloads the HIP kernel would. It is far above a
# decode step (896 KiB at 64 tokens). Payloads from the plain one-shot's 1216 KiB
# to 8 MiB are served by the stock path, as with the HIP kernel.
EVAL_FLOOR_BYTES=${EVAL_FLOOR_BYTES:-8388608}
QR_OFF=VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE,AITER_QUICK_REDUCE_QUANTIZATION=NONE
ARMS_EVAL=${ARMS_EVAL:-"base,$IMAGE_A,$QR_OFF exact,$IMAGE_B,$QR_OFF flyqr_main,$IMAGE_A flyqr_lamport,$IMAGE_B flyqr_floor,$IMAGE_B,AITER_FLY_AR_MESH_MIN_BYTES=$EVAL_FLOOR_BYTES,AITER_FLY_AR_FUSED_MESH_MIN_BYTES=$EVAL_FLOOR_BYTES exact2,$IMAGE_B,$QR_OFF"}
# lm-eval settings for "eval". The concurrency sets the decode batch: one
# DeepSeek V4 token is 14 KiB of all-reduce payload, so at 64 concurrent
# requests a decode step moves up to 896 KiB, inside the FlyDSL INT4 mesh
# window (from 384 KiB on gfx950/xGMI, 96 KiB on gfx950/PCIe at TP8).
EVAL_TASKS=${EVAL_TASKS:-gsm8k}
EVAL_FEWSHOT=${EVAL_FEWSHOT:-5}
EVAL_CONCURRENCY=${EVAL_CONCURRENCY:-64}
EVAL_LIMIT=${EVAL_LIMIT:-}            # questions per task; empty = all (quick check: 100)
# Long-context eval: a second lm-eval run after EVAL_TASKS. GSM8K prompts are ~1k
# tokens, so INT4 error written into the KV cache by prefill has little to act on.
# These RULER tasks send prompts of a whole length through chunked prefill (8192-token
# chunks, 112 MiB per all-reduce: the INT4 ring window, as in the recipe's 60k-token
# case), and the answer has to be retrieved from that KV cache through the
# sparse attention's top-k selection. The tasks are ones not at the ceiling at 16k
# (needle retrieval and variable tracking scored 1.0 on every arm there): multi-hop
# and single-document QA among distractor documents, and the 10 most common / most
# frequent words of a long list, which score partial credit. Zero-shot, greedy. The
# prompts are generated once, before the first server starts, with lm-eval's RULER
# generator seeded with EVAL_SEED, and cached under RULER_CACHE (see
# e2e_ruler_prep.py): every arm reads the same files. Empty EVAL_LONG_TASKS skips it.
EVAL_LONG_TASKS=${EVAL_LONG_TASKS-ruler_qa_hotpot,ruler_qa_squad,ruler_cwe,ruler_fwe}
# Prompt lengths, one lm-eval run each: RULER lists its samples length by length,
# so one --limit over several lengths would keep only the first. Each one must be
# a RULER length (4096 8192 16384 32768 65536 131072) and at most MAX_MODEL_LEN.
EVAL_LONG_LENGTHS=${EVAL_LONG_LENGTHS:-65536}
# Questions per task and length that are run, the first of the 500 RULER generates
# (and caches); empty = all 500.
EVAL_LONG_LIMIT=${EVAL_LONG_LIMIT:-50}
# Prefill-bound; each request holds a whole prompt of KV cache, and more just queue.
EVAL_LONG_CONCURRENCY=${EVAL_LONG_CONCURRENCY:-8}
# Only sizes the haystacks (vLLM tokenizes the prompts itself), so any close
# tokenizer will do if the model's does not load with AutoTokenizer.
EVAL_LONG_TOKENIZER=${EVAL_LONG_TOKENIZER:-$MODEL}
EVAL_SEED=${EVAL_SEED:-15}            # lm-eval's seeds, and RULER's prompts
RULER_CACHE=${RULER_CACHE:-}          # generated RULER prompts; default under CACHE_ROOT
# V4-Pro (~830 GiB) fits on 144 GiB GPUs only at TP=8; preflight rejects
# TPs whose per-GPU weight share does not fit.
TPS=${TPS:-8}
GPU_GIB=${GPU_GIB:-144}               # memory per GPU (MI350P)
MODEL_GIB=${MODEL_GIB:-}              # checkpoint size; default: measured from the cache
# The Docker images enable shared-expert fusion, but this checkpoint's shared expert
# is block-FP8 and cannot load into the MXFP4 routed slot (KeyError on
# w13_weight_scale_inv). 1 only for checkpoints with MXFP4 shared experts.
FUSE_SHARED_EXPERTS=${FUSE_SHARED_EXPERTS:-0}
# The GPUs are shared through gpuq (source: ~/gpuq-main): each server
# runs as a foreground `docker run` under `gpuq`, so it waits in the queue for free GPUs
# and holds them until its container exits (the lease is released between servers).
# Each server is its own lease: one per (arm, TP), held only from startup to stop.
# Everything else (preflight, RULER prompt generation, summaries) runs in containers
# without /dev/kfd or on the host CPU, so it never touches a GPU.
# GPUS: exact GPUs to wait for (HIP numbering, e.g. GPUS=0,1,2,3), so that runs land on
# the same physical GPUs; empty = any TP free GPUs. GPUQ=0 bypasses gpuq (an
# exclusive box only: GPUs 0..TP-1 are then used unqueued).
GPUS=${GPUS:-}
GPUQ=${GPUQ:-1}
export GPUQ_USER=${GPUQ_USER:-vpietila}   # the lease's owner, shown in `gpuq --top`
PORT=${PORT:-8001}
READY_TIMEOUT=${READY_TIMEOUT:-7200}
START_RETRIES=${START_RETRIES:-2}      # restarts of a server that died at startup with an OOM
# "input:output:concurrencies". The first one is the recipe's prefill-heavy
# case. The decode-heavy cases are where the small all-reduce payloads are.
SCENARIOS=${SCENARIOS:-"60000:100:1,4 1024:1024:1,4,16,64 8192:1024:4,16"}
RANGE_RATIO=${RANGE_RATIO:-0.1}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}
# The model's default 1M-token context needs 14.4 GiB of KV cache per GPU,
# more than 0.85 leaves. The longest scenario is ~67k tokens.
MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
PROMPTS_PER_CONC=${PROMPTS_PER_CONC:-4}   # num_prompts = max(8, conc * this)
NAME=dsv4-e2e
SERVER_PID=    # the foreground gpuq/docker-run process of the current server

MODE=bench
HF_OFFLINE=0   # set by cmd_check when the model is already cached
RUN_DIR=
RULER_DIR=     # set by prep_ruler: this run's RULER prompts, mounted at /ruler

log() {
    local line="[$(date +%H:%M:%S)] $*"
    echo "$line"
    [ -n "$RUN_DIR" ] && echo "$line" >>"$RUN_DIR/run.log"
    return 0
}
die() { log "ERROR: $*"; exit 1; }

stop_server() {
    # Removing the container ends the foreground `docker run`, which ends the gpuq lease.
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    if [ -n "$SERVER_PID" ]; then
        kill "$SERVER_PID" 2>/dev/null || true   # leaves the queue if still waiting
        wait "$SERVER_PID" 2>/dev/null || true
        SERVER_PID=
    fi
}

# ---------------------------------------------------------------- build ----

cmd_build() {
    log "building $AITER_B (main + Lamport branch)"
    docker build -t "$AITER_B" $(build_args) --build-arg WITH_LAMPORT=1 -f "$HERE/Dockerfile" "$HERE"
    log "building $AITER_A (main only)"
    docker build -t "$AITER_A" $(build_args) -f "$HERE/Dockerfile" "$HERE"
    cmd_build_fork
}

# ./Dockerfile needs BuildKit (RUN --mount); the legacy builder rejects it.
export DOCKER_BUILDKIT=1

# Target build options for ./Dockerfile; empty = its defaults (MI350P).
build_args() {
    [ -n "${AITER_CU_NUM:-}" ] && echo "--build-arg AITER_CU_NUM=$AITER_CU_NUM"
    [ -n "${AITER_NUM_XCDS:-}" ] && echo "--build-arg AITER_NUM_XCDS=$AITER_NUM_XCDS"
    # Ceiling on parallel compiler jobs in the aiter AOT build (Dockerfile default 192,
    # i.e. up to 0.8 x the host's CPUs). Lower it to leave the machine usable.
    [ -n "${AITER_BUILD_JOBS:-}" ] && echo "--build-arg AITER_BUILD_JOBS=$AITER_BUILD_JOBS"
    return 0
}

cmd_build_fork() {
    local base image
    for pair in "$AITER_A:$IMAGE_A" "$AITER_B:$IMAGE_B"; do
        base=${pair%%:*}; image=${pair#*:}
        docker image inspect "$base" >/dev/null 2>&1 || die "$base missing: ./e2e.sh build"
        log "building $image ($base + vLLM fork)"
        docker build -t "$image" --build-arg BASE="$base" -f "$HERE/Dockerfile.vllm-fork" "$HERE"
    done
}

# ---------------------------------------------------------------- check ----

in_image() {  # image cmd...
    local image=$1
    shift
    docker run --rm --entrypoint "" "$image" "$@"
}

gpu_target() {  # "<CUs> <XCDs>" of the first GPU, from the KFD topology
    local p cus xcds
    for p in /sys/class/kfd/kfd/topology/nodes/*/properties; do
        read -r cus xcds < <(awk '$1 == "simd_count" {s = $2} $1 == "simd_per_cu" {c = $2}
            $1 == "num_xcc" {x = $2} END {if (c) print s / c, x}' "$p")
        [ -n "${cus:-}" ] && [ "$cus" -gt 0 ] && { echo "$cus $xcds"; return 0; }
    done
    return 0
}

cmd_check() {
    command -v docker >/dev/null || die "docker not found: run this on the host"
    local ok=1 image
    local arm tag env v fly built gpu
    gpu=$(gpu_target)
    for arm in $ARMS; do
        IFS=, read -r tag image env <<<"$arm"
        docker image inspect "$image" >/dev/null 2>&1 \
            || die "image $image missing: ./e2e.sh build / build-fork"
        # aiter compiles in only the build target's tuned kernels; on GPUs with another
        # CU count the server dies at its first GEMM, after loading the weights.
        built=$(docker image inspect -f '{{index .Config.Labels "aiter.cu_num"}} {{index .Config.Labels "aiter.num_xcds"}}' "$image")
        if [ "$built" = " " ]; then
            log "WARNING $tag: $image does not say which GPU it was built for (built before the label): rebuild it"
            ok=0
        elif [ -n "$gpu" ] && [ "$built" != "$gpu" ]; then
            die "$tag: $image is built for ${built% *} CUs / ${built#* } XCDs, the GPUs have ${gpu% *} / ${gpu#* }:" \
                "build and use images for them (MI350X: see the top of this script)"
        fi
        log "$tag = $image: $(in_image "$image" sh -c \
            'echo "aiter $(git -C /opt/aiter log -1 --format=%h), AITER_FLY_AR=$AITER_FLY_AR, vllm $(python3 -c "import vllm; print(vllm.__version__)" 2>/dev/null), fork $(cat /opt/vllm-fork-ref 2>/dev/null || echo none)"')${env:+, overrides: $env}"
        # vLLM reaches aiter's CustomAllreduce (and through it the FlyDSL
        # one-shot and fused AR+RMSNorm) only if it has this switch.
        if ! in_image "$image" python3 -c \
            "import vllm.envs as e, sys; sys.exit(0 if e.VLLM_ROCM_USE_AITER_CUSTOM_AR else 1)" 2>/dev/null; then
            log "WARNING $tag: vLLM has no VLLM_ROCM_USE_AITER_CUSTOM_AR (or it is off);" \
                "it will not call aiter's all-reduce, so the comparison measures nothing"
            ok=0
        fi
        # An override the image's vLLM does not know is silently ignored.
        for v in ${env//,/ }; do
            case "$v" in VLLM_*=*)
                in_image "$image" python3 -c \
                    "import vllm.envs as e, sys; sys.exit(0 if '${v%%=*}' in e.environment_variables else 1)" 2>/dev/null \
                    || { log "WARNING $tag: vLLM in $image has no ${v%%=*}"; ok=0; } ;;
            esac
        done
        # Effective AITER_FLY_AR: the override, else the image's.
        fly=$(in_image "$image" sh -c 'echo $AITER_FLY_AR')
        for v in ${env//,/ }; do case "$v" in AITER_FLY_AR=*) fly=${v#*=} ;; esac; done
        if [ "$fly" = 1 ]; then
            in_image "$image" sh -c 'AITER_AOT_IMPORT=1 python3 -c "from aiter.ops.flydsl import allreduce_policy"' \
                || die "$tag: FlyDSL all-reduce does not import in $image"
        fi
        if [ "$MODE" = eval ]; then
            in_image "$image" test -x /opt/lm-eval/bin/lm_eval \
                || die "$tag: $image has no lm-eval: ./e2e.sh build-fork"
        fi
    done
    if [ "$MODE" = eval ] && [ -n "$EVAL_LONG_TASKS" ]; then
        local len
        for len in $EVAL_LONG_LENGTHS; do
            # RULER's metrics are named by these lengths; any other is dropped.
            case " 4096 8192 16384 32768 65536 131072 " in
                *" $len "*) ;;
                *) die "EVAL_LONG_LENGTHS: $len is not a RULER length (4096 8192 ... 131072)" ;;
            esac
            [ "$len" -le "$MAX_MODEL_LEN" ] \
                || die "EVAL_LONG_LENGTHS: $len is above MAX_MODEL_LEN=$MAX_MODEL_LEN"
        done
    fi

    mkdir -p "$CACHE_ROOT" 2>/dev/null && [ -w "$CACHE_ROOT" ] \
        || die "$CACHE_ROOT is not writable: set CACHE_ROOT to a writable directory"
    local model_dir="$HF_HUB/models--${MODEL//\//--}"
    local model_gib=$MODEL_GIB
    if [ -d "$model_dir/snapshots" ]; then
        # A cached model only has to be readable (/raid is shared); the server
        # runs offline so it loads exactly this snapshot and never re-downloads.
        [ -r "$model_dir/snapshots" ] || die "$model_dir is not readable"
        HF_OFFLINE=1
        log "model cached: $model_dir ($(du -shL "$model_dir/snapshots" 2>/dev/null | cut -f1)), serving offline"
        # The index lists every shard's size; a partial download (shards
        # missing) fails at load time, so catch it here.
        local index have want
        index=$(ls "$model_dir"/snapshots/*/model.safetensors.index.json 2>/dev/null | head -1)
        have=$(du -sbL "$model_dir/snapshots" 2>/dev/null | cut -f1)
        want=$(grep -o '"total_size": *[0-9]*' "$index" 2>/dev/null | grep -o '[0-9]*$' || true)
        if [ -n "$want" ]; then
            [ "$have" -ge "$want" ] \
                || die "model download incomplete: $((have >> 30)) of $((want >> 30)) GiB in $model_dir"
            [ -n "$model_gib" ] || model_gib=$((want >> 30))
        else
            [ -n "$model_gib" ] || model_gib=$((have >> 30))
        fi
    else
        mkdir -p "$HF_HUB" 2>/dev/null && [ -w "$HF_HUB" ] \
            || die "model not in $HF_HUB and it is not writable: set HF_HUB to the cache that holds it"
        log "WARNING model not in $HF_HUB ($(df -h --output=avail "$HF_HUB" | tail -1 | tr -d ' ') free)," \
            "the first server start downloads it (set HF_TOKEN)"
        ok=0
    fi
    # Weights alone must leave room for activations and KV cache on each GPU.
    local tp
    if [ -n "$model_gib" ] && [ "$model_gib" -gt 0 ]; then
        for tp in $TPS; do
            [ $((model_gib / tp)) -le $((GPU_GIB * 9 / 10)) ] \
                || die "TP=$tp: $model_gib GiB of weights is $((model_gib / tp)) GiB per GPU," \
                       "more than 90% of $GPU_GIB GiB: drop it from TPS"
        done
    else
        log "WARNING checkpoint size unknown, not checking that TPs $TPS fit (set MODEL_GIB)"
        ok=0
    fi
    if docker ps -a -q -f name="^$NAME$" | grep -q .; then
        log "WARNING a $NAME container exists; it will be replaced"
    fi
    [ $ok = 1 ] && log "preflight ok" || log "preflight finished with warnings"
}

# ------------------------------------------------------------------ run ----

start_server() {  # image tag tp out_dir [VAR=value...]
    local image=$1 tag=$2 tp=$3 out=$4
    shift 4
    local extra_env=() v
    for v in "$@"; do extra_env+=(-e "$v"); done
    # gpuq grants the GPUs and sets ROCR_VISIBLE_DEVICES (their UUIDs) and
    # HIP_VISIBLE_DEVICES (0..N-1) in the environment of the command it runs.
    local gq=()
    if [ "$GPUQ" = 1 ]; then
        command -v gpuq >/dev/null || die "gpuq not found: install it (see ~/gpuq-main) or GPUQ=0"
        if [ -n "$GPUS" ]; then
            [ "$(tr ',' '\n' <<<"$GPUS" | wc -l)" -eq "$tp" ] || die "GPUS=$GPUS is not $tp GPUs"
            gq=(env "HIP_VISIBLE_DEVICES=$GPUS" gpuq)
        else
            gq=(gpuq "--num-gpus=$tp")
        fi
    else
        export HIP_VISIBLE_DEVICES=${GPUS:-$(seq -s, 0 $((tp - 1)))}
        export ROCR_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES
    fi
    local profile_args=()
    if [ "$MODE" = profile ]; then
        profile_args=(
            --profiler-config.profiler torch
            --profiler-config.torch_profiler_dir /traces
            --profiler-config.torch_profiler_record_shapes true
            --profiler-config.torch_profiler_with_stack false
        )
    fi
    local ruler=()
    [ -n "$RULER_DIR" ] && ruler=(-v "$RULER_DIR":/ruler:ro)
    # Per-image cache: torch.compile, triton and FlyDSL caches survive restarts,
    # and the two aiter builds never share compiled artifacts.
    mkdir -p "$CACHE_ROOT/$tag" "$out/traces"

    # VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA: off by default in the nightly since f2f9edcac3,
    # and --kv-cache-dtype fp8_e4m3 on DeepSeek V4 refuses to load without it (gfx950).
    # The image sets VLLM_ROCM_USE_AITER*, AITER_FLY_AR* and
    # AITER_QUICK_REDUCE_QUANTIZATION; only the run-specific settings go here.
    # Foreground (no -d): the lease lasts as long as this process, i.e. the container.
    # Its output (gpuq's queue position, then the server's log) goes to server.log.
    # The container's processes are children of the Docker daemon, not of gpuq, so
    # gpuqd attributes them to the lease only through GPUQ_LEASE_ID in their
    # environment; without it the server is "outside" work on its own GPUs, and is
    # evicted when gpuqd runs with --outside=evict. `docker exec` sessions (the
    # benchmark and lm-eval clients) inherit the container's environment, so they
    # belong to the lease too.
    "${gq[@]}" docker run \
        --name "$NAME" \
        --entrypoint "" \
        -e HIP_VISIBLE_DEVICES -e ROCR_VISIBLE_DEVICES \
        -e GPUQ_LEASE_ID -e GPUQ_GPUS -e GPUQ_USER \
        -e VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \
        -e VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1 \
        -e VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS="$FUSE_SHARED_EXPERTS" \
        -e HF_TOKEN="${HF_TOKEN:-}" \
        -e HF_HUB_OFFLINE="$HF_OFFLINE" \
        "${extra_env[@]}" \
        --network host --ipc host \
        -v "$CACHE_ROOT/$tag":/root/.cache \
        -v "$HF_HUB":/root/.cache/huggingface/hub \
        -v "$out/traces":/traces \
        "${ruler[@]}" \
        --device /dev/dri:/dev/dri --device /dev/kfd:/dev/kfd \
        --security-opt seccomp=unconfined \
        --shm-size 128G \
        "$image" \
        vllm serve "$MODEL" \
            --async_scheduling \
            --no-enable_log_requests \
            --block_size 256 \
            --max-num-batched-tokens 8192 \
            --compilation_config '{"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY"}' \
            --distributed-executor-backend mp \
            --gpu_memory_utilization "$GPU_MEM_UTIL" \
            --max-model-len "$MAX_MODEL_LEN" \
            --no_enable_prefix_caching \
            --port "$PORT" \
            --tensor_parallel_size "$tp" \
            --trust_remote_code \
            --kv-cache-dtype fp8_e4m3 \
            --tokenizer-mode deepseek_v4 \
            --tool-call-parser deepseek_v4 \
            --enable-auto-tool-choice \
            --reasoning-parser deepseek_v4 \
            "${profile_args[@]}" >"$out/server.log" 2>&1 &
    SERVER_PID=$!
}

gpu_mem() {  # file: used/free VRAM per GPU, if amd-smi is there
    command -v amd-smi >/dev/null || return 0
    amd-smi metric -m 2>/dev/null | grep -E "GPU:|USED_VRAM|FREE_VRAM" | paste - - - >"$1" || true
}

wait_ready() {
    local t=0 queued=0
    # Queued behind other gpuq users: there is no container yet, and the wait does not
    # count against READY_TIMEOUT. Look at server.log or `gpuq --top` for the position.
    until docker ps -q -f name="^$NAME$" | grep -q .; do
        kill -0 "$SERVER_PID" 2>/dev/null || { log "server exited before starting, see server.log"; return 1; }
        if [ $queued = 0 ]; then log "waiting in the gpuq queue for GPUs (gpuq --top; position in server.log)"; fi
        queued=$((queued + 1))
        sleep 5
    done
    if [ $queued -gt 0 ]; then log "GPUs granted after ~$((queued * 5))s in the queue"; fi
    until curl -sf "localhost:$PORT/health" >/dev/null; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null || ! docker ps -q -f name="^$NAME$" | grep -q .; then
            log "server exited during startup, see server.log"
            return 1
        fi
        if [ $t -ge "$READY_TIMEOUT" ]; then
            log "server not ready after ${t}s"
            return 1
        fi
        sleep 15
        t=$((t + 15))
    done
    log "ready after ${t}s"
}

smoke() {  # out_dir
    curl -sf "localhost:$PORT/v1/completions" -H 'Content-Type: application/json' \
        -d "{\"model\": \"$MODEL\", \"prompt\": \"The capital of France is\", \"max_tokens\": 32, \"temperature\": 0, \"logprobs\": 5}" \
        >"$1/smoke.json" || return 1
    log "smoke: $(grep -o '"text": *"[^"]*"' "$1/smoke.json" | head -1)"
    # Per-token greedy picks and how close each was to the runner-up.
    run_py e2e_smoke.py "$1" >"$1/smoke_tokens.txt" 2>&1 \
        && log "smoke $(tail -1 "$1/smoke_tokens.txt") (all tokens: $1/smoke_tokens.txt)" \
        || log "smoke logprobs unavailable, see $1/smoke_tokens.txt"
}

record_ar_path() {  # out_dir
    # The all-reduce backends vLLM enabled, and what aiter's FlyDSL code said.
    grep -iE "all.?reduce|quick.?reduce|flydsl|fly_ar|AITER_CUSTOM|QUICK_REDUCE" "$1/server.log" \
        | grep -v "^DEBUG" | sort | uniq -c | sort -rn >"$1/ar_path.txt" || true
    log "all-reduce log lines: $(wc -l <"$1/ar_path.txt") ($1/ar_path.txt)"
}

bench() {  # in out conc out_dir [extra args]
    local in=$1 outl=$2 conc=$3 dir=$4
    shift 4
    local n=$((conc * PROMPTS_PER_CONC))
    [ $n -lt 8 ] && n=8
    local file="bench_${in}x${outl}_c${conc}.json"
    docker exec "$NAME" vllm bench serve \
        --backend vllm \
        --model "$MODEL" \
        --port "$PORT" \
        --dataset-name random \
        --random-input-len "$in" \
        --random-output-len "$outl" \
        --random-range-ratio "$RANGE_RATIO" \
        --ignore-eos \
        --request-rate inf \
        --max-concurrency "$conc" \
        --num-prompts "$n" \
        --num-warmups "$conc" \
        --seed 15 \
        --percentile-metrics ttft,tpot,itl,e2el \
        --save-result \
        --result-dir /traces \
        --result-filename "$file" \
        "$@" >>"$dir/bench.log" 2>&1 || return 1
    mv "$dir/traces/$file" "$dir/"
}

run_one() {  # image tag tp [VAR=value...]
    local image=$1 tag=$2 tp=$3
    shift 3
    local out="$RUN_DIR/${tag}_tp${tp}"
    mkdir -p "$out"
    log "=== $tag TP=$tp${*:+ [$*]} ($image $(docker image inspect -f '{{.Id}}' "$image" | cut -c8-19))"
    # A server can die at startup with a CUDA OOM while loading the weights when
    # something outside it holds memory on one GPU (seen: ~38 GiB on a single rank,
    # a different one each time). Retry those; any other startup failure is final.
    local attempt=1
    while :; do
        stop_server
        gpu_mem "$out/gpu_mem_start$attempt.txt"
        start_server "$image" "$tag" "$tp" "$out" "$@"
        wait_ready && break
        stop_server
        gpu_mem "$out/gpu_mem_failed$attempt.txt"   # still used with no server up = not ours
        if [ "$attempt" -le "$START_RETRIES" ] && grep -q "OutOfMemoryError" "$out/server.log"; then
            log "startup OOM (attempt $attempt), GPU memory in gpu_mem_failed$attempt.txt; retrying"
            mv "$out/server.log" "$out/server.failed$attempt.log"
            attempt=$((attempt + 1))
            continue
        fi
        return 0
    done
    if [ "$GPUQ" = 1 ]; then
        local lease
        lease=$(docker exec "$NAME" sh -c 'echo "$GPUQ_LEASE_ID $GPUQ_GPUS"' 2>/dev/null || true)
        if [ -n "${lease// /}" ]; then
            log "gpuq lease ${lease% *} on GPUs ${lease#* }"
        else
            log "WARNING the server has no GPUQ_LEASE_ID: gpuqd counts it as outside work (gpuqd not running?)"
        fi
    fi
    smoke "$out" || log "smoke request FAILED"
    record_ar_path "$out"
    case "$MODE" in
        profile) bench 60000 100 4 "$out" --profile || log "profile run FAILED" ;;
        bench) run_scenarios "$out" ;;
        eval) run_eval "$out" ;;
        smoke) ;;
    esac
    record_ar_path "$out"   # again: the fused engines may log after warmup
    stop_server
}

run_scenarios() {  # out_dir
    local out=$1 s in outl concs c
    for s in $SCENARIOS; do
        IFS=: read -r in outl concs <<<"$s"
        for c in ${concs//,/ }; do
            log "bench ${in}x${outl} c=$c"
            bench "$in" "$outl" "$c" "$out" || log "bench ${in}x${outl} c=$c FAILED, see bench.log"
            if ! docker ps -q -f name="^$NAME$" | grep -q .; then
                log "server died, skipping the remaining scenarios, see server.log"
                return 0
            fi
        done
    done
}

lm_eval_run() {  # log_file concurrency lm_eval_args...
    # lm-eval runs in the server's container, against its completions API.
    # Greedy (the tasks' defaults). The server may be offline; lm-eval needs the
    # hub only for the datasets, cached per arm under CACHE_ROOT. Every run
    # writes its own results_*.json and samples next to the others' (left where
    # the container wrote them: the directory is root's, so the host user may
    # not be able to move them).
    local log_file=$1 conc=$2
    shift 2
    docker exec \
        -e HF_HUB_OFFLINE=0 -e HF_DATASETS_OFFLINE=0 -e HF_ALLOW_CODE_EVAL=1 \
        "$NAME" /opt/lm-eval/bin/lm_eval \
        --model local-completions \
        --model_args "model=$MODEL,base_url=http://localhost:$PORT/v1/completions,num_concurrent=$conc,max_retries=3,timeout=3600,tokenized_requests=False,tokenizer_backend=None" \
        --batch_size 1 \
        --seed "$EVAL_SEED" \
        --output_path /traces/lm_eval \
        --log_samples \
        "$@" >>"$log_file" 2>&1
}

run_eval() {  # out_dir
    local out=$1 len
    log "quick-reduce in the server: $(docker exec "$NAME" sh -c \
        'echo "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=$VLLM_ROCM_QUICK_REDUCE_QUANTIZATION, VLLM_ROCM_QUICK_REDUCE_USE_FLYDSL=$VLLM_ROCM_QUICK_REDUCE_USE_FLYDSL, AITER_FLY_AR=$AITER_FLY_AR, AITER_FLY_AR_MESH_MIN_BYTES=${AITER_FLY_AR_MESH_MIN_BYTES:-default}, AITER_FLY_AR_FUSED_MESH_MIN_BYTES=${AITER_FLY_AR_FUSED_MESH_MIN_BYTES:-default}"')"
    log "eval $EVAL_TASKS, ${EVAL_FEWSHOT}-shot, concurrency $EVAL_CONCURRENCY${EVAL_LIMIT:+, limit $EVAL_LIMIT}"
    if lm_eval_run "$out/eval.log" "$EVAL_CONCURRENCY" \
        --tasks "$EVAL_TASKS" --num_fewshot "$EVAL_FEWSHOT" ${EVAL_LIMIT:+--limit "$EVAL_LIMIT"}; then
        log "eval done (traces/lm_eval): $(grep -E '^\|' "$out/eval.log" | grep -m2 -E 'exact_match|acc' | tr -s ' ' || true)"
    else
        log "eval FAILED, see eval.log"
    fi
    [ -n "$EVAL_LONG_TASKS" ] || return 0
    for len in $EVAL_LONG_LENGTHS; do
        if ! docker ps -q -f name="^$NAME$" | grep -q .; then
            log "server died, skipping the long-context eval, see server.log"
            return 0
        fi
        log "eval $EVAL_LONG_TASKS at $len tokens, concurrency $EVAL_LONG_CONCURRENCY${EVAL_LONG_LIMIT:+, limit $EVAL_LONG_LIMIT}"
        # The tasks of the same name under /ruler/$len replace the built-in ones,
        # which would generate their prompts again.
        if lm_eval_run "$out/eval_long_$len.log" "$EVAL_LONG_CONCURRENCY" \
            --tasks "$EVAL_LONG_TASKS" ${EVAL_LONG_LIMIT:+--limit "$EVAL_LONG_LIMIT"} \
            --include_path "/ruler/$len"; then
            # One table row per task and length; the other lengths' rows are -1.
            log "eval $len done: $(grep -E "^\|.*\| *$len *\|" "$out/eval_long_$len.log" | tr -s ' ' | paste -sd ' ' || true)"
        else
            log "eval $len FAILED, see eval_long_$len.log"
        fi
    done
}

prep_ruler() {
    # RULER's prompts, generated on the CPU before any server holds the GPUs, once
    # per tokenizer, seed and lm-eval version (the generator's); later runs reuse
    # them. It also checks that the tokenizer loads: without it every arm's
    # long-context eval would fail, and only after its short tasks.
    local tag image env ver
    IFS=, read -r tag image env <<<"${ARMS%% *}"
    ver=$(in_image "$image" /opt/lm-eval/bin/python -c \
        "from importlib.metadata import version; print(version('lm_eval'))")
    RULER_DIR=${RULER_CACHE:-$CACHE_ROOT/ruler}/${EVAL_LONG_TOKENIZER//\//--}-seed$EVAL_SEED-lm_eval$ver
    mkdir -p "$RULER_DIR"
    log "RULER prompts: $EVAL_LONG_TASKS at $EVAL_LONG_LENGTHS tokens, tokenizer $EVAL_LONG_TOKENIZER, in $RULER_DIR"
    # Online: the essays and HotpotQA are downloaded.
    docker run --rm --entrypoint "" -e HF_HUB_OFFLINE=0 -e HF_TOKEN="${HF_TOKEN:-}" \
        -v "$HF_HUB":/root/.cache/huggingface/hub -v "$RULER_DIR":/ruler -v "$HERE":/e2e:ro \
        "$image" /opt/lm-eval/bin/python /e2e/e2e_ruler_prep.py /ruler \
        "$EVAL_LONG_TOKENIZER" "$EVAL_LONG_TASKS" "$EVAL_LONG_LENGTHS" "$EVAL_SEED" \
        >>"$RUN_DIR/ruler_prep.log" 2>&1 \
        || die "RULER prompt generation failed, see ruler_prep.log. If the tokenizer" \
               "$EVAL_LONG_TOKENIZER does not load, set EVAL_LONG_TOKENIZER to a close one," \
               "or EVAL_LONG_TASKS= to skip the long-context eval"
    log "RULER prompts ready (ruler_prep.log)"
}

cmd_run() {
    RUN_DIR=${RUN_DIR_OVERRIDE:-$HERE/results/$(date +%Y%m%d-%H%M%S)-$MODE}
    mkdir -p "$RUN_DIR"
    trap stop_server EXIT
    cmd_check
    if [ "$MODE" = eval ] && [ -n "$EVAL_LONG_TASKS" ]; then
        prep_ruler
    fi
    log "run dir $RUN_DIR, mode $MODE, TPs $TPS"
    local arms=($ARMS) i=0 tp k arm tag image env
    : >"$RUN_DIR/arms.txt"
    for arm in "${arms[@]}"; do echo "${arm%%,*}" >>"$RUN_DIR/arms.txt"; done
    for tp in $TPS; do
        # Rotate the order per TP so that slow drift does not favour one arm.
        for ((k = 0; k < ${#arms[@]}; k++)); do
            arm=${arms[$(((k + i) % ${#arms[@]}))]}
            IFS=, read -r tag image env <<<"$arm"
            run_one "$image" "$tag" "$tp" ${env//,/ }
        done
        i=$((i + 1))
    done
    if [ "$MODE" = profile ]; then
        log "traces under $RUN_DIR/*/traces"
    elif [ "$MODE" = eval ]; then
        run_py e2e_eval_summary.py "$RUN_DIR" | tee "$RUN_DIR/summary.md"
    else
        cmd_summary "$RUN_DIR" | tee "$RUN_DIR/summary.md"
    fi
}

# -------------------------------------------------------------- summary ----

run_py() {  # script.py dir: run a helper next to this script on a result dir
    local script=$1 dir
    dir=$(cd "$2" && pwd)
    if command -v python3 >/dev/null; then
        python3 "$HERE/$script" "$dir"
    else
        # The server images have python3; the host may not. Any built one will do.
        local image
        for image in "$IMAGE_A" "$IMAGE_B"; do
            docker image inspect "$image" >/dev/null 2>&1 && break
        done
        docker run --rm --entrypoint "" -v "$HERE":/e2e:ro -v "$dir":/r \
            "$image" python3 "/e2e/$script" /r
    fi
}

cmd_summary() {  # run_dir
    run_py e2e_summary.py "${1:?usage: ./e2e.sh summary <run dir>}"
}

# ----------------------------------------------------------------- main ----

case "${1:-}" in
    build) cmd_build ;;
    build-fork) cmd_build_fork ;;
    build-eval) cmd_build ;;
    check) cmd_check ;;
    run) MODE=bench; cmd_run ;;
    profile) MODE=profile; cmd_run ;;
    smoke) MODE=smoke; cmd_run ;;
    eval) MODE=eval; ARMS=$ARMS_EVAL; cmd_run ;;
    summary) cmd_summary "${2:-}" ;;
    eval-summary) run_py e2e_eval_summary.py "${2:?usage: ./e2e.sh eval-summary <run dir>}" ;;
    all) cmd_build; MODE=bench; cmd_run ;;
    *) sed -n '2,26p' "$0"; exit 1 ;;
esac
