# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import ctypes
import mmap
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import torch

from aiter import ActivationType, dtypes, fmoe_g1u1, get_gfx, pertoken_quant
from aiter.fused_moe import fused_topk, torch_moe
from aiter.fused_moe_bf16_asm import asm_moe, moe_sorting_ck
from aiter.int4_utils import *
from aiter.jit.utils.hip_runtime import load_hip_runtime
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import checkAllclose, perftest

BLOCK_SIZE_M = 32


def permute_weight_a(x: torch.Tensor) -> torch.Tensor:
    # Hardcode BLOCK_K and BLOCK_N
    BK = 128
    BN = 128
    x_ = x
    x_ = x_.view(
        x.shape[0], x.shape[1] // BN, BN // 16, 16, x.shape[2] // BK, BK // 32, 4, 8
    )
    x_ = x_.permute(0, 1, 5, 2, 6, 4, 3, 7)
    x_ = x_.contiguous()
    x_ = x_.view(x.shape[0], x.shape[1], x.shape[2])
    return x_


@perftest(num_warmup=1, num_iters=2)
def torch_moe_test(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    # following for int8 quant
    fc1_scale=None,  # [expert, inter_dim, 1]
    fc2_scale=None,  # [expert, model_dim, 1]
    fc1_smooth_scale=None,  # [expert, 1, model_dim]
    fc2_smooth_scale=None,  # [expert, 1, inter_dim]
    activation=ActivationType.Silu,
):
    return torch_moe(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        fc1_scale,
        fc2_scale,
        fc1_smooth_scale,
        fc2_smooth_scale,
        None,
        activation,
    )


@perftest()
def asm_moe_test(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    # following for int8 quant
    fc1_scale=None,  # [expert, inter_dim, 1]
    fc2_scale=None,  # [expert, model_dim, 1]
    fc1_smooth_scale=None,  # [expert, 1, model_dim]
    fc2_smooth_scale=None,  # [expert, 1, inter_dim]
    a16=False,
    activation=ActivationType.Silu,
):
    return asm_moe(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        fc1_scale,
        fc2_scale,
        fc1_smooth_scale,
        fc2_smooth_scale,
        a16,
        None,
        None,
        None,
        activation,
    )


@perftest()
def vllm_moe(hidden_states, w1, w2, topk_weight, topk_ids):
    return fused_experts(hidden_states, w1, w2, topk_weight, topk_ids, inplace=False)


quant_algo = [
    "No",  # g1u0/ck(g1ux) support
    "int8quant",  # g1u1 support
    "fp8quant",  # g1u1 support
    "int8smoothquant",  # g1u1/g1u0 support
    "fp8smoothquant",  # g1u1 support
    "wint4afp8smoothquant",  # g1u1 support
]


def test_fmoe(
    dtype,
    token,
    model_dim,
    inter_dim,
    E,
    topk,
    quant="No",
    use_g1u1=False,
    shared_E=0,
    activation=ActivationType.Silu,
):
    quantAlgoId = quant_algo.index(quant)
    if quantAlgoId not in [0, 3] and not use_g1u1:
        print("g1u0 only could test no quant and int8smoothquant")
        return

    quantstr = quant_algo[quantAlgoId]
    use_int4 = "wint4" in quantstr
    quant_dtype = dtypes.i8 if use_int4 or quantstr.startswith("int8") else dtypes.fp8
    use_smooth = "smooth" in quantstr
    input = torch.randn((token, model_dim), dtype=dtype, device="cuda")
    if use_g1u1:
        w1 = (
            torch.randn(
                (E + shared_E, inter_dim * 2, model_dim), dtype=dtype, device="cuda"
            )
            / 10.0
        )
    else:
        w1 = torch.randn(
            (E + shared_E, inter_dim, model_dim), dtype=dtype, device="cuda"
        )
    w2 = torch.randn((E + shared_E, model_dim, inter_dim), dtype=dtype, device="cuda")
    score = torch.randn((token, E), device="cuda", dtype=dtype)
    topk_weights, topk_ids = fused_topk(input, score, topk, True)

    if shared_E > 0:
        shared_E_score = 0.5
        s_topk_weights = torch.tensor(
            [
                [shared_E_score, shared_E_score],
            ]
            * token,
            dtype=dtypes.fp32,
            device=input.device,
        )
        topk_weights = torch.cat((topk_weights, s_topk_weights), dim=1)
        s_topk_ids = torch.tensor(
            [
                [E, E + 1],
            ]
            * token,
            dtype=dtypes.i32,
            device=input.device,
        )
        topk_ids = torch.cat((topk_ids, s_topk_ids), dim=1)

    # ref implement
    # w1a = permute_weight_a(w1)
    # w2a = permute_weight_a(w2)
    # ref1, avg_a = vllm_moe(input,
    #                        w1a,
    #                        w2a,
    #                        topk_weights,
    #                        topk_ids)
    # print(f'{ref1=}')

    if quantAlgoId == 0:
        # ref2 implement
        ref2, avg_c = torch_moe_test(input, w1, w2, topk_weights, topk_ids)

        # b implement
        w1b = shuffle_weight(w1)
        w2b = shuffle_weight(w2)

        if use_g1u1:
            out_b = ref2
            avg_b = 9999
            print("asm g1u1 only support quant/smoothquant Now")
        elif get_gfx() != "gfx942":
            out_b = ref2
            avg_b = 9999
            print(f"skip asm g1u0 no-quant on {get_gfx()}: only runs on gfx942")
        else:
            out_b, avg_b = asm_moe_test(
                input, w1b, w2b, topk_weights, topk_ids, activation=activation
            )

        msg = f"[perf] {token=}, quant={quantstr}, {model_dim=}, {inter_dim=}, {E=}, {topk=}, dtype: {dtype}, torch_avg: {avg_c:<8.2f} us, asm_avg: {avg_b:>8.2f} us, uplift: {avg_c/avg_b-1:.1%}"
        checkAllclose(ref2, out_b, rtol=0.01, atol=100, msg=msg)
    else:
        dtypeMax = 7 if use_int4 else None
        w1, fc1_scale = pertoken_quant(w1, quant_dtype=quant_dtype, dtypeMax=dtypeMax)
        w2, fc2_scale = pertoken_quant(w2, quant_dtype=quant_dtype, dtypeMax=dtypeMax)

        sp1 = (E + shared_E, inter_dim)
        sp2 = (E + shared_E, model_dim)

        if not use_smooth:
            fc1_smooth_scale = None
            fc2_smooth_scale = None
        else:
            if use_int4:
                # fixme @felix: hack here, int4 kernel need this buffer but not used, so ones.
                # [expert, 1, model_dim]
                fc1_smooth_scale = torch.ones(sp2, dtype=dtypes.fp32, device="cuda")
                # [expert, 1, inter_dim]
                fc2_smooth_scale = torch.ones(sp1, dtype=dtypes.fp32, device="cuda")
            else:
                # [expert, 1, model_dim]
                fc1_smooth_scale = torch.randn(sp2, dtype=dtypes.fp32, device="cuda")
                # [expert, 1, inter_dim]
                fc2_smooth_scale = torch.randn(sp1, dtype=dtypes.fp32, device="cuda")

        # ref2 implement
        ref2, avg_c = torch_moe_test(
            input,
            w1,
            w2,
            topk_weights,
            topk_ids,
            fc1_scale,
            fc2_scale,
            fc1_smooth_scale,
            fc2_smooth_scale,
            activation,
        )

        # b implement
        if use_int4:
            w1 = rearrange_4bit_elements(convert_int8_to_uint32_int4(w1))
            w2 = rearrange_4bit_elements(convert_int8_to_uint32_int4(w2))
        w1b = shuffle_weight(w1)
        w2b = shuffle_weight(w2)
        out_b, avg_b = asm_moe_test(
            input,
            w1b,
            w2b,
            topk_weights,
            topk_ids,
            fc1_scale,
            fc2_scale,
            fc1_smooth_scale,
            fc2_smooth_scale,
            a16=False,
            activation=activation,
        )

        def calculateTensorsSize(*args):
            num_btype = 0
            for el in args:
                if isinstance(el, torch.Tensor):
                    num_btype += el.element_size() * el.numel()
            return num_btype

        num_tb = calculateTensorsSize(
            input,
            input,
            w1b,
            w2b,
            topk_weights,
            topk_ids,
            fc1_scale,
            fc2_scale,
            fc1_smooth_scale,
            fc2_smooth_scale,
        ) / (1024 * 1024 * 1024 * 1024.0)
        bw = num_tb * 1e6 / avg_b
        print(
            f"[BW  ] {token=}, quant={quantstr}, {model_dim=}, {inter_dim=}, {E=}, {shared_E=}, {topk=}, dtype: {dtype}, asm_bandwidth: {bw:>8.2f}TB/s"
        )

        if (
            use_smooth
            and (
                (
                    (inter_dim % 512 == 0 or inter_dim % 320 == 0)
                    and (w1b.dtype == dtypes.fp8 and inter_dim * 2 == w1b.shape[1])
                )
                or (
                    (inter_dim % 320 == 0 or inter_dim % 256 == 0)
                    and (w1b.dtype == dtypes.i8 and inter_dim * 2 == w1b.shape[1])
                )
                or (
                    (inter_dim % 512 == 0)
                    and (w1b.dtype == dtypes.i8 and inter_dim == w1b.shape[1])
                )
            )
            and input.dtype == dtypes.bf16
        ):
            out_b2, avg_b2 = asm_moe_test(
                input,
                w1b,
                w2b,
                topk_weights,
                topk_ids,
                fc1_scale,
                fc2_scale,
                fc1_smooth_scale,
                fc2_smooth_scale,
                a16=True,
                activation=activation,
            )
            msg = f"[perf] a8w8 asm: {avg_b:>8.2f} vs a16w8 asm: {avg_b2:>8.2f} ......"
            checkAllclose(ref2, out_b2, atol=100, msg=msg)

        msg = f"[perf] {use_g1u1=} {token=}, quant={quantstr}, {model_dim=}, {inter_dim=}, {E=}, {shared_E=}, {topk=}, dtype: {dtype}, torch_avg: {avg_c:<8.2f} us, asm_avg: {avg_b:>8.2f} us ...... uplift: {avg_c/avg_b-1:.1%}"
        checkAllclose(ref2, out_b, rtol=0.01, atol=100, msg=msg)


# Child test -> weight dtype and kernel. Named, since the default choice may be another kernel.
XNACK_FAULT = {
    "g1u1_xnack_fault_int8": (
        dtypes.i8,
        "_ZN5aiter49fmoe_bf16_pertokenInt8_g1u1_vs_silu_1tg_ps_32x256E",
    ),
    "g1u1_xnack_fault_fp8": (
        dtypes.fp8,
        "_ZN5aiter48fmoe_bf16_pertokenFp8_g1u1_vs_silu_1tg_ps_32x256E",
    ),
}


def launch_with_xnack_fault(quant_dtype, kernel):
    """Page-fault the kernel's load of num_valid_ids[1] but not its load of num_valid_ids[0].

    The pair straddles two pages of managed memory, and the second page is moved to the
    host before each launch. Under XNACK the GPU replays the load that faulted, which goes
    wrong if a load next to it has overwritten its address register by then.
    """
    M, dim, inter_dim, E, topk = 1024, 4096, 256, 32, 1
    x = torch.randn((M, dim), device="cuda")
    w1 = torch.randn((E, inter_dim * 2, dim), device="cuda") / 10.0
    w2 = torch.randn((E, dim, inter_dim), device="cuda")
    (x, x_scale), (w1, w1_scale), (w2, w2_scale) = (
        pertoken_quant(t, quant_dtype=quant_dtype) for t in (x, w1, w2)
    )
    w1, w2 = shuffle_weight(w1), shuffle_weight(w2)
    topk_weights, topk_ids = torch.rand((M, E), device="cuda").topk(topk)
    *sorted_args, num_valid_ids, out = moe_sorting_ck(
        topk_ids.int(), topk_weights, E, dim, dtypes.bf16
    )

    def launch(valid_ids):
        out.zero_()
        torch.cuda.synchronize()
        start = time.perf_counter()
        args = (*sorted_args, valid_ids, topk, x_scale, w1_scale, w2_scale, kernel)
        fmoe_g1u1(out, x, w1, w2, *args)
        torch.cuda.synchronize()
        return out.clone(), (time.perf_counter() - start) * 1e6

    ref, _ = launch(num_valid_ids)  # its time includes loading the kernel
    # No assert in this case: `python -O` would drop it, along with any call inside it.
    if not ref.any():
        raise RuntimeError("the reference launch wrote nothing")
    us = statistics.median(launch(num_valid_ids)[1] for _ in range(5))

    hip, page, base = load_hip_runtime(), mmap.PAGESIZE, ctypes.c_void_p()
    size = ctypes.c_size_t(2 * page)
    err = hip.hipMallocManaged(ctypes.byref(base), size, 1)
    if err:
        raise RuntimeError(f"hipMallocManaged returned {err}")

    def prefetch(addr, size, device):
        addr, size = ctypes.c_void_p(addr), ctypes.c_size_t(size)
        err = hip.hipMemPrefetchAsync(addr, size, device, None)
        if err:
            raise RuntimeError(f"hipMemPrefetchAsync returned {err}")

    data = (base.value + page - 4, False)
    pair = {"shape": (2,), "typestr": "<i4", "version": 3, "data": data}
    pair = SimpleNamespace(__cuda_array_interface__=pair)
    pair = torch.as_tensor(pair, device="cuda").copy_(num_valid_ids)
    times = []
    for i in range(20):
        prefetch(base.value, 2 * page, torch.cuda.current_device())
        prefetch(base.value + page, page, -1)  # -1 is the host
        got, fault_us = launch(pair)
        times.append(fault_us)
        msg = f"[xnack fault] launch {i}: {fault_us:.0f} us, {us:.0f} us without fault"
        if checkAllclose(ref, got, tol_err_ratio=0, msg=f"{msg} ") > 0:
            raise RuntimeError(f"wrong output: {msg}")
    # A served fault costs milliseconds; without one a launch takes about `us`.
    fault_us = statistics.median(times)
    if fault_us <= 3 * us:
        raise RuntimeError(
            f"no page fault was served, or too fast to tell: median {fault_us:.0f} us with "
            f"the page on the host, {us:.0f} us without. The outputs are right but prove nothing"
        )


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawTextHelpFormatter,
    description="select test",
)
parser.add_argument(
    "-t",
    "--test",
    type=str,
    choices=[
        "test_fmoe_16_bit",
        "g1u1_no_quant",
        "g1u1_int8quant",
        "g1u1_fp8quant",
        "g1u0_int8smoothquant",
        "g1u1_int8smoothquant",
        "g1u1_fp8smoothquant",
        "g1u1_int4",
        "g1u1_xnack_fault",
        *XNACK_FAULT,
    ],
    default=[
        "test_fmoe_16_bit",
        "g1u1_no_quant",
        "g1u1_int8quant",
        "g1u1_fp8quant",
        "g1u0_int8smoothquant",
        "g1u1_int8smoothquant",
        "g1u1_fp8smoothquant",
        "g1u1_int4",
        "g1u1_xnack_fault",
    ],
    nargs="*",
    help="""Select test to run.
    e.g.: -t test_fmoe_16_bit
          or  -t test_fmoe_16_bit
          or  -t g1u1_no_quant
          or  -t g1u1_int8quant
          or  -t g1u1_fp8quant
          or  -t g1u0_int8smoothquant
          or  -t g1u1_int8smoothquant
          or  -t g1u1_fp8smoothquant
          or  -t g1u1_int4
          or  -t g1u1_xnack_fault""",
)
parser.add_argument(
    "-d",
    "--dtype",
    type=dtypes.str2Dtype,
    nargs="*",
    default=[dtypes.d_dtypes["bf16"]],
    help="""Data type.
    e.g.: -d bf16""",
)
parser.add_argument(
    "-m",
    "--token",
    type=int,
    nargs="*",
    default=[128],
    help="""Token Num.
    e.g.: -m 128""",
)
parser.add_argument(
    "-hd",
    "--hidden_dim",
    type=int,
    nargs="*",
    default=[4096],
    help="""Hidden states dim.
    e.g.: -hd 4096""",
)
parser.add_argument(
    "-id",
    "--inter_dim",
    type=int,
    nargs="*",
    default=[1024],
    help="""Intermediate dim.
    e.g.: -id 1024""",
)
parser.add_argument(
    "-e",
    "--expert",
    type=int,
    nargs="?",
    default=None,
    help="""Number of experts.
    e.g.: -e 32""",
)
parser.add_argument(
    "-k",
    "--topk",
    type=int,
    nargs="?",
    default=None,
    help="""Top-k value.
    e.g.: -k 5""",
)
parser.add_argument(
    "-a",
    "--activation",
    type=str,
    choices=[
        "silu",
        "gelu",
    ],
    default="silu",
    help="""Activation function.
    e.g.: -a silu
          or -a gelu
    """,
)

args = parser.parse_args()
args.activation = dtypes.str2ActivationType(args.activation)


for test in args.test:
    print(f"\nRunning test: {test}")
    if test == "test_fmoe_16_bit":
        print("test test_fmoe 16 bit")
        print("\ng1u0 no quant")
        for dtype in args.dtype:
            for m in args.token:
                for hdim in args.hidden_dim:
                    for idim in args.inter_dim:
                        expert = 32 if args.expert is None else args.expert
                        topk = 5 if args.topk is None else args.topk
                        test_fmoe(
                            dtype,
                            m,
                            hdim,
                            idim,
                            expert,
                            topk,
                            quant="No",
                            activation=args.activation,
                        )
    elif test == "g1u1_no_quant":
        for dtype in args.dtype:
            for m in args.token:
                for hdim in args.hidden_dim:
                    for idim in args.inter_dim:
                        expert = 32 if args.expert is None else args.expert
                        topk = 5 if args.topk is None else args.topk
                        test_fmoe(
                            dtype,
                            m,
                            hdim,
                            idim,
                            expert,
                            topk,
                            quant="No",
                            use_g1u1=True,
                            activation=args.activation,
                        )
    elif test == "g1u1_int8quant":
        for dtype in args.dtype:
            for m in args.token:
                for hdim in args.hidden_dim:
                    for idim in args.inter_dim:
                        expert = 32 if args.expert is None else args.expert
                        topk = 5 if args.topk is None else args.topk
                        test_fmoe(
                            dtype,
                            m,
                            hdim,
                            idim,
                            expert,
                            topk,
                            #   quant='int8quant', use_g1u1=True, shared_E=0, activation=ActivationType.Gelu)
                            quant="int8quant",
                            use_g1u1=True,
                            activation=args.activation,
                        )

    elif test == "g1u1_fp8quant":
        for dtype in args.dtype:
            for m in args.token:
                for hdim in args.hidden_dim:
                    for idim in args.inter_dim:
                        expert = 32 if args.expert is None else args.expert
                        topk = 5 if args.topk is None else args.topk
                        test_fmoe(
                            dtype,
                            m,
                            hdim,
                            idim,
                            expert,
                            topk,
                            quant="fp8quant",
                            use_g1u1=True,
                            shared_E=0,
                            activation=args.activation,
                        )
                        #   quant='fp8quant', use_g1u1=True)

    elif test == "g1u0_int8smoothquant":
        if get_gfx() != "gfx942":
            print(f"skip {test} on {get_gfx()}: only runs on gfx942")
            continue
        for dtype in args.dtype:
            for m in args.token:
                for hdim in args.hidden_dim:
                    for idim in args.inter_dim:
                        expert = 32 if args.expert is None else args.expert
                        topk = 5 if args.topk is None else args.topk
                        test_fmoe(
                            dtype,
                            m,
                            hdim,
                            idim,
                            expert,
                            topk,
                            quant="int8smoothquant",
                            use_g1u1=False,
                            activation=args.activation,
                        )

    elif test == "g1u1_int8smoothquant":
        for dtype in args.dtype:
            for m in args.token:
                for hdim in args.hidden_dim:
                    for idim in args.inter_dim:
                        expert = 32 if args.expert is None else args.expert
                        topk = 5 if args.topk is None else args.topk
                        test_fmoe(
                            dtype,
                            m,
                            hdim,
                            idim,
                            expert,
                            topk,
                            quant="int8smoothquant",
                            use_g1u1=True,
                            activation=args.activation,
                        )

    elif test == "g1u1_fp8smoothquant":
        for dtype in args.dtype:
            for m in args.token:
                for hdim in args.hidden_dim:
                    for idim in args.inter_dim:
                        expert = 32 if args.expert is None else args.expert
                        topk = 5 if args.topk is None else args.topk
                        test_fmoe(
                            dtype,
                            m,
                            hdim,
                            idim,
                            expert,
                            topk,
                            quant="fp8smoothquant",
                            use_g1u1=True,
                            activation=args.activation,
                        )
    elif test == "g1u1_int4":
        if get_gfx() != "gfx942":
            print(f"skip {test} on {get_gfx()}: only runs on gfx942")
            continue
        for dtype in args.dtype:
            for m in args.token:
                for hdim in args.hidden_dim:
                    for idim in args.inter_dim:
                        expert = 8 if args.expert is None else args.expert
                        topk = 3 if args.topk is None else args.topk
                        test_fmoe(
                            dtype,
                            m,
                            hdim,
                            idim,
                            expert,
                            topk,
                            quant="wint4afp8smoothquant",
                            use_g1u1=True,
                            activation=args.activation,
                        )

    elif test == "g1u1_xnack_fault":
        gpu = torch.cuda.get_device_properties(0).gcnArchName
        if not gpu.startswith("gfx942") or "xnack+" not in gpu:
            print(
                f"skip {test} on {gpu}: needs gfx942 with HSA_XNACK=1. "
                "Not a pass: no page fault was tested"
            )
            continue
        # A child each, since the failure can be a memory fault that aborts the process.
        failed = []
        for child in XNACK_FAULT:
            cmd = [sys.executable, __file__, "-t", child]
            if subprocess.run(cmd, check=False, timeout=600).returncode:
                failed.append(child)
        if failed:
            raise RuntimeError(f"failed with a page fault forced: {failed}")

    elif test in XNACK_FAULT:
        launch_with_xnack_fault(*XNACK_FAULT[test])

    else:
        raise ValueError(f"Unknown test: {test}")
