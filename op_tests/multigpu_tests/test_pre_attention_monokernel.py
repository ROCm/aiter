# SPDX-License-Identifier: MIT
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

"""Multi-rank correctness and timing for the pre-attention monokernel.

One row per (world_size, profile, rows, heads, K, prep, gemm, hadamard), hadamard being the
Q/K Hadamard of the prep: the profile's, or on for a profile without one (int8-e4m3). Every
row checks, on every rank and for four consecutive calls (both receive-buffer parities
twice; with --wrap, the first two take a set of counters across their 32-bit wrap; the last
two run on new activations whose amax differs, so that a scale left from the call before
fails):
  - the fused projections against the host GEMM's standalone prep and maxima GEMMs, bit for
    bit;
  - Q's and K's row factors (the prep's row-factor op) against PyTorch;
  - every role's received payload and scale bytes against AttentionA2AIntraNodeOp's packed
    push of the same projections, bit for bit;
then times one call. A call on another device's stream, and one after close(), must be
refused without moving the session on. Each world first checks that a setup failure, and a
first-call compile failure, on one rank raise on every rank. Configurations the monokernel
refuses are skipped. Before the worlds run, MORI_ENABLE_SDMA off, a cached MORI window
(CCO_UNCACHED_WINDOW=0, or a HIP runtime before 7.14) and a prep without the Hadamard of a
profile that has one must be refused, a MORI that only AITER_MORI_PATH reaches accepted,
and shapes past the host GEMM's 32-bit offsets refused.

A world reruns, up to three times, when no rank reports an error and every rank that died
by a signal was bootstrapping MORI (its shmem or a session's communicator), as in MORI's
bootstrap port race. A death after that fails the run.
"""

from __future__ import annotations

import argparse
import itertools
import os
import queue
import socket
import time
import traceback
from multiprocessing import freeze_support, get_context
from types import SimpleNamespace

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

HEAD_DIM = 128
EPS = 1e-6
# Global tokens past the valid sequence for profiles with direct K/V output, as Wan2.2
# 720p (75600 valid of 75776 on 8 ranks).
KV_TRIM = 176
ATTEMPTS = 3

_CTX = SimpleNamespace()


def _prep(name, hadamard):
    from aiter.ops.flydsl.pre_attention_monokernel import PrepSpec

    if name == "wan":
        return PrepSpec("rms_across_heads", "interleaved", True, hadamard, EPS)
    if name == "per_head":
        return PrepSpec("rms_per_head", "rotate_half", True, hadamard, EPS)
    if name == "flux3":
        return PrepSpec("rms_per_head", "interleaved", False, hadamard, EPS)
    raise ValueError(f"unknown prep {name!r}")


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _quantize_rows(x):
    """Symmetric INT8 per row, as the INT8 linear does."""
    scale = x.float().abs().amax(1).clamp(min=1e-8) / 127.0
    q = torch.round(x.float() / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def _exact(actual, expected, label):
    """Zero tolerance: any differing element fails."""
    a = actual.reshape(-1)
    b = expected.reshape(-1)
    assert a.numel() == b.numel(), f"{label}: {a.numel()} vs {b.numel()} elements"
    if a.element_size() == 1:
        a, b = a.view(torch.uint8), b.view(torch.uint8)
    if not torch.equal(a, b):
        checkAllclose(a.float(), b.float(), rtol=0, atol=0, msg=f"{label}: ")
        raise AssertionError(f"{label}: mismatch")


def _build(profile_name, rows, heads, K, prep_name, gemm, hadamard):
    """The monokernel, its reference and a timed call for one case on this rank."""
    import flydsl.expr as fx

    from aiter.ops.flydsl.attention_a2a_intranode import AttentionA2AIntraNodeOp
    from aiter.ops.flydsl.attention_a2a_profiles import attention_a2a_profile
    from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import compile_a6w6_host_4w
    from aiter.ops.flydsl.kernels.gemm_a8w8_int8_4wave import compile_int8_gemm_4w
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
    from aiter.ops.flydsl.pre_attention_monokernel import (
        PreAttentionMonokernel,
        host_weight_order,
    )
    from aiter.ops.shuffle import shuffle_weight

    rank, world, device = _CTX.rank, _CTX.world_size, _CTX.device
    profile = attention_a2a_profile(profile_name)
    prep = _prep(prep_name, hadamard)
    R = heads * HEAD_DIM
    seq_full = rows * world
    valid_kv_len = seq_full - KV_TRIM if profile.direct_kv_output else None
    row_factor = prep.row_factor

    # Weights are the same on every rank, tokens and positions are not.
    gen = torch.Generator(device=device).manual_seed(0)
    raw, weights, scales, biases, params = [], [], [], [], []
    for role in range(3):
        w = torch.randn(R, K, device=device, generator=gen, dtype=torch.bfloat16) * 0.02
        raw.append(w)
        w_q, w_s = _quantize_rows(w)
        weights.append(w_q)
        scales.append(w_s)
        biases.append(torch.randn(R, device=device, generator=gen).bfloat16().float())
        # Q's and K's norm weights; V's draw keeps the later draws in place.
        weight = 1 + 0.1 * torch.randn(R, device=device, generator=gen)
        params.append({"weight": weight.bfloat16().float()})
    params = params[:2]
    gen = torch.Generator(device=device).manual_seed(100 + rank)
    x = torch.randn(rows, K, device=device, generator=gen, dtype=torch.bfloat16)
    angles = torch.rand(rows, HEAD_DIM // 2, device=device, generator=gen) * 6.28
    tables = prep.pack_tables({"cos": angles.cos(), "sin": angles.sin()})
    cu = get_cu_num()
    if gemm == "a6w6":
        # MXFP6 operands; the weights' rows in the host layout. The A6W6 host applies
        # no column scales, so its column operands hold none.
        scales = [None] * 3
        x_op, x_scale = aiter.quant_mxfp6_gemm(x)
        order = host_weight_order(3 * R).to(device)
        fused, fused_scale = aiter.quant_mxfp6_gemm(torch.cat(raw)[order].contiguous())
        order = host_weight_order(R).to(device)
        role_ops = [aiter.quant_mxfp6_gemm(w[order].contiguous()) for w in raw]
        K_PAD = -(-K // 128) * 128
        prep_gemm = compile_a6w6_host_4w(K=K_PAD, xcd_swizzle=8, num_cu=cu, prep=prep)
        amax_gemm = compile_a6w6_host_4w(
            K=K_PAD, xcd_swizzle=8, num_cu=cu, bias=prep.bias, amax=True
        )
    else:
        x_op, x_scale = _quantize_rows(x)
        fused = shuffle_weight(torch.cat(weights), layout=(16, 16)).contiguous()
        fused_scale = None
        role_ops = [
            (shuffle_weight(w, layout=(16, 16)).contiguous(), None) for w in weights
        ]
        prep_gemm = compile_int8_gemm_4w(K=K, xcd_swizzle=8, num_cu=cu, prep=prep)
        amax_gemm = compile_int8_gemm_4w(
            K=K, xcd_swizzle=8, num_cu=cu, bias=prep.bias, amax=True
        )
    inputs = SimpleNamespace(x_op=x_op, x_scale=x_scale)
    # Per column: the INT8 host's scales, the biases with a bias, then the prep's columns.
    fused_scales = None if gemm == "a6w6" else torch.cat(scales)
    columns = prep.pack_columns(fused_scales, torch.cat(biases), params, heads, n=3 * R)

    _CTX.bootstrapping[rank] = 1
    mono = PreAttentionMonokernel(
        rank=rank,
        world_size=world,
        rows=rows,
        K=K,
        heads=heads,
        profile=profile,
        group=_CTX.cpu_group,
        prep=prep,
        valid_kv_len=valid_kv_len,
        gemm=gemm,
    )
    _CTX.bootstrapping[rank] = 0

    # The standalone GEMMs of the same host.
    outs = [
        torch.full((rows * R,), float("nan"), device=device, dtype=torch.bfloat16)
        for _ in range(3)
    ]
    parts = [
        torch.full((2, rows, heads), float("nan"), device=device) for _ in range(3)
    ]
    role_columns = [
        prep.pack_columns(scales[r], biases[r], [params[r]], heads, n=R)
        for r in range(2)
    ]
    v_columns = [
        s for s in (scales[2], biases[2] if prep.bias else None) if s is not None
    ]
    role_columns.append(
        torch.cat(v_columns) if v_columns else torch.zeros(1, device=device)
    )

    def reference():
        stream = fx.Stream(torch.cuda.current_stream())
        for role in range(3):
            w_op, w_scale = role_ops[role]
            # The GEMMs read the tables only with a prep.
            table_args = (
                (tables if tables is not None else role_columns[role]).view(-1),
            )
            _run_compiled(
                prep_gemm if role < 2 else amax_gemm,
                inputs.x_op.view(-1),
                w_op.view(-1),
                outs[role],
                *((inputs.x_scale, w_scale) if gemm == "a6w6" else (inputs.x_scale,)),
                role_columns[role],
                *table_args,
                parts[role].view(-1),
                rows,
                R,
                stream,
            )

    def draw(seed, amplitude):
        """New activations on this rank, scaled so that every role's amax moves, and the
        standalone GEMMs' outputs for them."""
        g = torch.Generator(device=device).manual_seed(seed + rank)
        x = torch.randn(rows, K, device=device, generator=g, dtype=torch.bfloat16)
        x = (x.float() * amplitude).to(torch.bfloat16)
        if gemm == "a6w6":
            inputs.x_op, inputs.x_scale = aiter.quant_mxfp6_gemm(x)
        else:
            inputs.x_op, inputs.x_scale = _quantize_rows(x)
        reference()

    reference()

    def call():
        return mono(
            inputs.x_op,
            inputs.x_scale,
            fused,
            columns,
            tables,
            weight_scale=fused_scale,
        )

    # The A2A op's packed push of the standalone projections, as a framework builds it.
    per_tensor_qk = profile.codecs[0] in ("int8", "e4m3")
    op = AttentionA2AIntraNodeOp(
        rank=rank,
        world_size=world,
        shape=(1, rows, heads, HEAD_DIM),
        block_num=profile.block_num,
        quant=profile.quant,
        return_packed=True,
        v_pack=profile.v_pack,
        softmax_scale=HEAD_DIM**-0.5,
        hadamard=False,
        valid_kv_len=valid_kv_len,
        row_scaled_qk=per_tensor_qk and row_factor is not None,
        group=_CTX.cpu_group,
    )
    side = torch.cuda.Stream(device=device)

    def check(label):
        results = call()
        torch.cuda.synchronize()
        for r in range(3):
            _exact(mono.projection(r), outs[r], f"{label} {'QKV'[r]} projection")
        factors = [None, None]
        if row_factor is not None:
            for r in range(2):
                factors[r] = mono.factors(r).clone()
                # The kernel adds the heads' partials in order.
                total = torch.zeros(rows, device=device)
                for h in range(heads):
                    total = total + parts[r][0, :, h]
                expected = row_factor.reference_finish(total, R)
                err = checkAllclose(
                    expected,
                    factors[r],
                    rtol=1e-6,
                    atol=0,
                    msg=f"{label} {'QK'[r]} factors: ",
                )
                assert err == 0, f"{label} {'QK'[r]} row factors differ from PyTorch"
        inputs = []
        for r in range(3):
            value = outs[r].view(rows, R)
            if r < 2 and row_factor is not None and not per_tensor_qk:
                # MX Q/K take BF16 values that include the row factor.
                value = (value.float() * factors[r][:, None]).to(torch.bfloat16)
            inputs.append(value.view(1, rows, heads, HEAD_DIM))
        # The push reads inputs made on this stream.
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            ref = [
                op.submit_role(
                    r,
                    inputs[r],
                    stream=side,
                    row_scale=(
                        factors[r]
                        if r < 2 and per_tensor_qk and row_factor is not None
                        else None
                    ),
                )
                for r in range(3)
            ]
        torch.cuda.synchronize()
        for r in range(3):
            _exact(results[r].payload, ref[r].payload, f"{label} {'QKV'[r]} payload")
            _exact(results[r].scale, ref[r].scale, f"{label} {'QKV'[r]} scale")

    return mono, call, check, draw


def _agree(world_size, failure, label):
    """Every rank raises if any failed: a call waits on every peer, so no rank may go on
    alone."""
    flags = torch.zeros(world_size, dtype=torch.int32)
    flags[_CTX.rank] = failure is not None
    dist.all_reduce(flags, group=_CTX.cpu_group)
    failed = flags.nonzero().flatten().tolist()
    if failed:
        raise RuntimeError(f"{label}: failed on rank(s) {failed}")


def _check_one_rank_failures():
    """A failure on the last rank, in the session's setup or in its first call's compile,
    raises on every rank, so no rank waits on a peer that gave up. After the failed first
    compile, the retry runs as the first call: bit-exact, at generation 1."""
    import contextlib
    from unittest import mock

    import aiter.ops.flydsl.pre_attention_monokernel as monokernel
    from aiter.ops.flydsl.kernels import pre_attention_monokernel_hooks as hooks

    rank, last = _CTX.rank, _CTX.world_size - 1
    case = ("e4m3-e4m3", 1024, 16, 2048, "wan", "int8", True)

    def inject(owner, name, what):
        if rank != last:
            return contextlib.nullcontext()
        return mock.patch.object(owner, name, side_effect=RuntimeError(what))

    def expect(error, own, action):
        if rank == last:
            assert error is not None and own in str(error), error
        else:
            peer = f"rank(s) [{last}] failed to {action}"
            assert isinstance(error, RuntimeError) and peer in str(error), error

    def setup_failure():
        error = None
        with inject(hooks, "make_hooks", "injected setup failure"):
            try:
                _build(*case)
            except Exception as exc:  # noqa: BLE001
                error = exc
        _CTX.bootstrapping[rank] = 0
        expect(error, "injected setup failure", "set up the pre-attention monokernel")

    def compile_failure():
        mono, _, check, _ = _build(*case)
        error = None
        with inject(monokernel, "_compile_only", "injected compile failure"):
            try:
                check("first call, compile failing on the last rank")
            except Exception as exc:  # noqa: BLE001
                error = exc
        expect(
            error,
            "injected compile failure",
            "prepare the pre-attention monokernel's first call",
        )
        assert mono.generation == 0, mono.generation
        check("retry of the first call")
        assert mono.generation == 1, mono.generation
        mono.close()

    for label, step in (("setup", setup_failure), ("compile", compile_failure)):
        failure = None
        try:
            step()
        except Exception as exc:  # noqa: BLE001
            failure = exc
            traceback.print_exc()
        _agree(_CTX.world_size, failure, f"a {label} failure on the last rank")


def _before_wrap(mono, counters):
    """Moves a new session on so that its next two calls take ``counters`` ("blocks": the
    GEMM's block counters, "workgroups": the per-workgroup counters) across 2**31."""
    per_call = mono.blocks_per_role if counters == "blocks" else mono.workgroups
    mono._skip_calls(-(-(2**31) // per_call) - 2)


def _refused(mono, call, expected, label):
    """``call`` raises ``expected`` before its launch and leaves the session as it was."""
    generation = mono.generation
    try:
        call()
    except expected:
        pass
    else:
        raise AssertionError(f"{label}: the call was not refused")
    assert mono.generation == generation, f"{label}: the refused call moved on"


# A case's checked calls: two on the first activations (both receive parities), then one
# each on new ones whose amax differs, so that a scale left from the call before fails.
STEPS = (
    ("call 1", None),
    ("call 2", None),
    ("call 3", (1000, 4.0)),
    ("call 4", (2000, 0.25)),
)


@benchmark()
def test_monokernel(world_size, profile, rows, heads, K, prep, gemm, hadamard, wrap):
    label = (
        f"{profile} rows={rows} heads={heads} K={K} {prep} {gemm} "
        f"hadamard={hadamard} wrap={wrap}"
    )
    mono = None
    for step, new_inputs in STEPS:
        failure = None
        try:
            if mono is None:
                mono, call, check, draw = _build(
                    profile, rows, heads, K, prep, gemm, hadamard
                )
                if wrap is not None:
                    _before_wrap(mono, wrap)
            if step == "call 3":
                other = (_CTX.rank + 1) % torch.cuda.device_count()
                with torch.cuda.device(other):
                    _refused(
                        mono, call, ValueError, f"{label} on cuda:{other}'s stream"
                    )
            if new_inputs is not None:
                draw(*new_inputs)
            check(step)
        except Exception as exc:  # noqa: BLE001
            failure = exc
            traceback.print_exc()
        _agree(world_size, failure, f"{label} {step}")
    _, us = run_perftest(call, num_iters=20, use_cuda_event=True)
    mono.close()
    failure = None
    try:
        _refused(mono, call, RuntimeError, f"{label} after close")
    except Exception as exc:  # noqa: BLE001
        failure = exc
        traceback.print_exc()
    _agree(world_size, failure, f"{label} after close")
    flops = 2 * rows * 3 * heads * HEAD_DIM * K
    return {"gfx": get_gfx_runtime(), "us": us, "TFLOPS": flops / us / 1e6, "err": 0.0}


def _run_rank(rank, world_size, port, cases, results, bootstrapping):
    os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "12G")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    import mori.shmem as ms

    dist.init_process_group(
        "cpu:gloo,cuda:nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )
    _CTX.rank, _CTX.world_size, _CTX.device = rank, world_size, device
    _CTX.bootstrapping = bootstrapping
    try:
        _CTX.cpu_group = dist.new_group(backend="gloo")
        torch._C._distributed_c10d._register_process_group("mori", _CTX.cpu_group)
        ms.shmem_torch_process_group_init("mori")
        bootstrapping[rank] = 0
        rows = []
        with torch.inference_mode():
            _check_one_rank_failures()
            for case in cases:
                rows.append(test_monokernel(world_size, *case))
        results.put((rank, rows, None))
    except Exception:
        results.put((rank, None, traceback.format_exc()))
        raise
    finally:
        try:
            ms.shmem_finalize()
        finally:
            dist.destroy_process_group()


def _wait(procs, results, reports, grace=120):
    """Exit codes when the first rank failed (or all finished); the rest are killed after
    ``grace`` seconds, since they wait on the failed rank."""
    first = None
    failed_at = None
    while True:
        try:
            rank, rows, error = results.get(timeout=1)
            reports[rank] = (rows, error)
            continue
        except queue.Empty:
            pass
        codes = [proc.exitcode for proc in procs]
        if all(code is not None for code in codes):
            return first or codes
        if failed_at is None and any(code not in (None, 0) for code in codes):
            first, failed_at = codes, time.monotonic()
        if failed_at is not None and time.monotonic() - failed_at > grace:
            for proc in procs:
                if proc.exitcode is None:
                    proc.kill()
            for proc in procs:
                proc.join()
            return first


def _run_world(world_size, cases):
    if torch.cuda.device_count() < world_size:
        aiter.logger.warning(
            "requires %d GPUs, found %d; skipping",
            world_size,
            torch.cuda.device_count(),
        )
        return []
    context = get_context("spawn")
    for attempt in range(1, ATTEMPTS + 1):
        results = context.Queue()
        # Per rank, set while it bootstraps MORI. Shared memory rather than the queue, as
        # a rank's last messages are lost when it dies.
        bootstrapping = context.Array("b", [1] * world_size, lock=False)
        port = _free_port()
        procs = [
            context.Process(
                target=_run_rank,
                args=(rank, world_size, port, cases, results, bootstrapping),
            )
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()
        reports = {}
        codes = _wait(procs, results, reports)
        if all(code == 0 for code in codes):
            return reports[0][0]
        errors = [error for _, error in reports.values() if error]
        died = [
            rank for rank, code in enumerate(codes) if code is not None and code < 0
        ]
        if errors or not died or not all(bootstrapping[rank] for rank in died):
            raise RuntimeError(
                f"world {world_size} failed, exit codes {codes}:\n" + "\n".join(errors)
            )
        aiter.logger.warning(
            "world %d attempt %d: rank(s) %s died by a signal while bootstrapping MORI "
            "(exit codes %s), likely its bootstrap port race; rerunning",
            world_size,
            attempt,
            died,
            codes,
        )
    raise RuntimeError(f"world {world_size}: ranks died in all {ATTEMPTS} attempts")


def _unsupported(**overrides):
    from aiter.ops.flydsl.pre_attention_monokernel import (
        pre_attention_monokernel_unsupported,
    )

    case = {
        "world_size": 2,
        "rows": 1024,
        "K": 2048,
        "heads": 16,
        "profile": "e4m3-e4m3",
        "gemm": "int8",
    }
    return pre_attention_monokernel_unsupported(**{**case, **overrides})


def _check_env_refusals():
    """MORI_ENABLE_SDMA off leaves the communicator without the SDMA queue the session's
    puts need, and CCO_UNCACHED_WINDOW=0 or a HIP runtime before 7.14 leaves its window
    cached: each is refused, not run with puts that move no bytes or reads of stale lines.
    A CU mask, which is refused first, is lifted for the check."""
    from unittest import mock

    from aiter.ops.flydsl.pre_attention_monokernel import _CU_MASK_ENV

    names = ("MORI_ENABLE_SDMA", "CCO_UNCACHED_WINDOW", *_CU_MASK_ENV)
    saved = {name: os.environ.pop(name, None) for name in names}
    try:
        for name, value in (
            ("MORI_ENABLE_SDMA", "0"),
            ("MORI_ENABLE_SDMA", "off"),
            ("CCO_UNCACHED_WINDOW", "0"),
        ):
            os.environ[name] = value
            reason = _unsupported()
            assert reason is not None and name in reason, (name, value, reason)
            del os.environ[name]
        for hip, refused in (("7.2.53211", True), ("7.14.0", False)):
            with mock.patch.object(torch.version, "hip", hip):
                reason = _unsupported()
            assert (reason is not None and "HIP" in reason) == refused, (hip, reason)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _check_mori_path():
    """A MORI that only AITER_MORI_PATH reaches is found, as the session finds it: the
    check imports it under the shared ``_mori_env``."""
    import builtins
    import contextlib
    from unittest import mock

    from aiter.ops import communication

    entered = []
    real_import = builtins.__import__

    @contextlib.contextmanager
    def mori_env():
        entered.append(True)
        try:
            yield
        finally:
            entered.pop()

    def importer(name, *args, **kwargs):
        if name.split(".")[0] == "mori" and not entered:
            raise ImportError("MORI is reachable only through AITER_MORI_PATH")
        return real_import(name, *args, **kwargs)

    with (
        mock.patch.object(communication, "_mori_env", mori_env),
        mock.patch.object(builtins, "__import__", importer),
    ):
        reason = _unsupported()
    assert reason is None, reason


def _check_extents():
    """Shapes whose operands the host GEMM cannot address with its signed 32-bit byte
    offsets are refused before a session allocates them; Wan2.2's are not."""
    for gemm in ("int8", "a6w6"):
        shape = {"world_size": 8, "heads": 40, "K": 5120, "gemm": gemm}
        reason = _unsupported(rows=139904, **shape)
        assert reason is not None and "2**31" in reason, (gemm, reason)
        reason = _unsupported(rows=9472, **shape)
        assert reason is None, (gemm, reason)


def _check_hadamard_refusal():
    """A prep may add the Q/K Hadamard to a profile without one, not drop a profile's."""
    added = _unsupported(profile="int8-e4m3", prep=_prep("wan", True))
    assert added is None, added
    dropped = _unsupported(profile="e4m3-e4m3", prep=_prep("wan", False))
    assert dropped is not None and "Hadamard" in dropped, dropped


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Pre-attention monokernel correctness and timing",
    )
    parser.add_argument(
        "-w",
        "--world-sizes",
        type=int,
        nargs="*",
        choices=(2, 4, 8),
        default=[2],
        help="ranks per run",
    )
    parser.add_argument(
        "-p",
        "--profiles",
        type=str,
        nargs="*",
        default=[
            "e4m3-e4m3",
            "int8-e4m3",
            "mxfp8-e4m3",
            "e4m3-mxfp6",
            "mxfp6-e4m3",
            "mxfp6-mxfp6",
            "mxfp4-mxfp4",
            "mxfp6-mxfp4",
        ],
        help="Attention A2A profiles",
    )
    parser.add_argument(
        "-s",
        "--shapes",
        type=str,
        nargs="*",
        default=["1024,16,2048"],
        help="rows per rank, heads and K (Wan2.2 A14B 720p on 8 ranks: -w 8 -s "
        "9472,40,5120)",
    )
    parser.add_argument(
        "--preps",
        type=str,
        nargs="*",
        choices=("wan", "per_head", "flux3"),
        default=["wan"],
        help="Q/K prep: wan (RMSNorm across heads, interleaved RoPE, bias), per_head "
        "(RMSNorm per head, rotate-half RoPE, bias) or flux3 (RMSNorm per head, "
        "interleaved RoPE, no bias)",
    )
    parser.add_argument(
        "--gemms",
        type=str,
        nargs="*",
        choices=("int8", "a6w6"),
        default=["int8"],
        help="host GEMM: int8 (INT8 4-wave) or a6w6 (MXFP6 A6W6 4-wave)",
    )
    parser.add_argument(
        "--hadamards",
        type=str,
        nargs="*",
        choices=("profile", "on"),
        default=["profile", "on"],
        help="Q/K Hadamard of the prep: the profile's (profile) or on (on), which "
        "differ on a profile without one (int8-e4m3)",
    )
    parser.add_argument(
        "--wrap",
        choices=("blocks", "workgroups"),
        default=None,
        help="start each case where its two checked calls take the GEMM's block counters "
        "(blocks) or the per-workgroup counters (workgroups) across 2**31",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx950":
        aiter.logger.warning("the pre-attention monokernel needs gfx950; skipping")
        return 0
    from aiter.ops.flydsl.attention_a2a_profiles import attention_a2a_profile
    from aiter.ops.flydsl.pre_attention_monokernel import (
        pre_attention_monokernel_unsupported,
    )

    hadamards = {
        name: sorted(
            {attention_a2a_profile(name).hadamard or h == "on" for h in args.hadamards}
        )
        for name in args.profiles
    }
    shapes = [tuple(int(v) for v in shape.split(",")) for shape in args.shapes]
    worlds = []
    for world_size in args.world_sizes:
        cases = []
        for (m, heads, k), profile, prep, gemm in itertools.product(
            shapes, args.profiles, args.preps, args.gemms
        ):
            spec = attention_a2a_profile(profile)
            for hadamard in hadamards[profile]:
                case = (profile, m, heads, k, prep, gemm, hadamard, args.wrap)
                reason = pre_attention_monokernel_unsupported(
                    world_size=world_size,
                    rows=m,
                    K=k,
                    heads=heads,
                    profile=spec,
                    gemm=gemm,
                    prep=_prep(prep, hadamard),
                    valid_kv_len=(
                        m * world_size - KV_TRIM if spec.direct_kv_output else None
                    ),
                )
                if reason is None:
                    cases.append(case)
                else:
                    aiter.logger.warning(
                        "skipping world %d, case %s: %s", world_size, case, reason
                    )
        if cases:
            worlds.append((world_size, cases))
    if not worlds:
        return 0
    _check_env_refusals()
    _check_hadamard_refusal()
    _check_mori_path()
    _check_extents()
    rows = []
    for world_size, cases in worlds:
        rows += _run_world(world_size, cases)
    df = pd.DataFrame(rows)
    aiter.logger.info(
        "pre-attention monokernel summary (markdown):\n%s", df.to_markdown(index=False)
    )
    print(f"completed rows={len(rows)} failures=0", flush=True)
    return 0


if __name__ == "__main__":
    freeze_support()
    raise SystemExit(main())
