import argparse
import dataclasses
import functools
import itertools
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.dao_ai.utils import (
    get_arch,
)
from aiter.ops.triton.attention.mha import (
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    is_gluon_available,
    mha_set_impl,
    mha_set_use_fused_bwd_kernel,
)
from aiter.ops.triton.attention.mha_v3 import (
    flash_attn_fp8_func,
    flash_attn_varlen_fp8_func,
)
from aiter.ops.triton.utils.types import get_fp8_e4m3_dtype
from aiter.test_mha_common import (
    generate_qkv,
    generate_random_padding_mask,
    quantize_fp8_per_bh,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    get_model_configs,
    print_vgpr,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)


@dataclass
class BenchRun:
    configs: list["BenchConfig"]
    torch_dtype: torch.dtype
    unit: str  # "ms", "TFLOPS", "GB/s"
    plot_name: str
    sink: bool
    equal_seqlens: bool
    save_path: str | None
    profile_dir: str | None
    print_vgpr: bool
    bench_torch: bool
    bencher: RotatingBufferBench
    backend: str = "triton"


VALID_FUNCTIONS = {"fwd", "bwd", "fwd_varlen", "bwd_varlen", "fwd_kvcache"}

# Default sweep: dense (-1, -1) and a causal left window (1024, -1).
# Native Triton rejects a right bound other than -1, so (1024, 0) never
# runs on -impl default. With causal=True, (1024, -1) is that window.
# Omit both window flags to run this sweep. Pass either flag to run one
# window. An omitted side is unbounded (-1). For a dense only bench,
# explicitly pass (-1, -1).
DEFAULT_WINDOWS = [(-1, -1), (1024, -1)]


def _resolve_windows(
    window_size_left: int | None, window_size_right: int | None
) -> list[tuple[int, int]]:
    """Return the windows for this run."""
    if window_size_left is None and window_size_right is None:
        return DEFAULT_WINDOWS  # both unspecified, default windows sweep
    left = -1 if window_size_left is None else window_size_left
    right = -1 if window_size_right is None else window_size_right
    return [(left, right)]


@dataclass(frozen=True)
class BenchConfig:
    batch: int
    hq: int
    hk: int
    sq: int
    sk: int
    d_head: int
    d_head_v: int
    causal: bool
    function: str  # "fwd", "bwd", "fwd_varlen", "bwd_varlen", "fwd_kvcache"
    dtype_str: str  # "bf16", "fp16", "fp32", "fp8"
    impl: str = "default"  # "default" or "dao_ai"
    fused: bool = False
    model: str | None = None
    # Sliding window (left, right) for THIS config. (-1, -1) is dense (off); either
    # bound >= 0 makes it a window (-1 on a side means unbounded that side).
    window_size_left: int = -1
    window_size_right: int = -1

    @property
    def has_sliding_window(self) -> bool:
        # dense iff BOTH bounds are off (-1); either set = a window (kernel semantics).
        return self.window_size_left >= 0 or self.window_size_right >= 0

    def __str__(self) -> str:
        label = self.model or "custom"
        window = (
            f" window=({self.window_size_left},{self.window_size_right})"
            if self.has_sliding_window
            else ""
        )
        return (
            f"{label} B={self.batch} HQ={self.hq} HK={self.hk} "
            f"sq={self.sq} sk={self.sk} d={self.d_head} "
            f"{self.function} {self.dtype_str} causal={self.causal}{window}"
        )

    @property
    def is_varlen(self) -> bool:
        return "varlen" in self.function

    @property
    def is_bwd(self) -> bool:
        return self.function.startswith("bwd")

    @property
    def is_decode(self) -> bool:
        return self.function == "fwd_kvcache"

    @property
    def estimated_memory(self) -> int:
        """Estimate GPU memory in bytes for q, k, v, o (and grads for bwd)."""
        elem = {"fp8": 1, "fp16": 2, "bf16": 2, "fp32": 4}.get(self.dtype_str, 2)
        q = self.batch * self.sq * self.hq * self.d_head * elem
        k = self.batch * self.sk * self.hk * self.d_head * elem
        v = self.batch * self.sk * self.hk * self.d_head_v * elem
        o = self.batch * self.sq * self.hq * self.d_head_v * elem
        total = q + k + v + o
        if self.is_bwd:
            total *= 2  # grads are same size as inputs
        return total

    def to_dict(self) -> dict:
        """The row's key columns as {csv_column: value}, in CSV order: the single
        source of truth for the CSV header, the triton x-axis, and each written row
        (the metric is appended separately by the writer, being the measurement, not
        a key). CSV names differ from the field names as they are the boundary contract.
        """
        return {
            "model": self.model,
            "BATCH": self.batch,
            "HQ": self.hq,
            "HK": self.hk,
            "N_CTX_Q": self.sq,
            "N_CTX_K": self.sk,
            "D_HEAD": self.d_head,
            "D_HEAD_V": self.d_head_v,
            "causal": self.causal,
            "function": self.function,
            "dtype": self.dtype_str,
            "impl": self.impl,
            "fused": self.fused,
            "window_left": self.window_size_left,
            "window_right": self.window_size_right,
        }


def _count_valid_attention_elements(
    seqlen_q: int,
    seqlen_k: int,
    causal: bool,
    window_size: tuple[int, int],
) -> int:
    window_size_left, window_size_right = window_size
    shift = seqlen_k - seqlen_q
    total = 0

    for q_idx in range(seqlen_q):
        right = seqlen_k - 1
        if causal:
            right = min(right, q_idx + shift)
        # A finite right edge caps how far ahead a query attends; honor it so the
        # FLOP count is correct for symmetric / right-bounded windows, not just the
        # causal (right=0) case. A negative right is the "off" sentinel -> no cap.
        if window_size_right >= 0:
            right = min(right, q_idx + shift + window_size_right)
        left = 0
        if window_size_left >= 0:
            left = max(left, q_idx + shift - window_size_left)
        if right >= left:
            total += right - left + 1

    return total


def _make_attn_fn(q, k, v, **kw):
    return lambda: flash_attn_func(
        q,
        k,
        v,
        dropout_p=kw["dropout"],
        softmax_scale=kw["sm_scale"],
        causal=kw["causal"],
        window_size=kw.get("window_size", (-1, -1)),
        return_lse=kw["return_lse"],
        return_attn_probs=kw["return_attn_probs"],
        sink=kw["sink"],
        backend=kw.get("backend"),
    )


def _make_varlen_fn(q, k, v, **kw):
    return lambda: flash_attn_varlen_func(
        q,
        k,
        v,
        kw["cu_seqlens_q"],
        kw["cu_seqlens_k"],
        kw["max_seqlen_q"],
        kw["max_seqlen_k"],
        dropout_p=kw["dropout"],
        softmax_scale=kw["sm_scale"],
        causal=kw["causal"],
        window_size=kw.get("window_size", (-1, -1)),
        return_lse=kw["return_lse"],
        return_attn_probs=kw["return_attn_probs"],
        sink=kw["sink"],
        backend=kw.get("backend"),
    )


def _make_fp8_fn(q, k, v, **kw):
    return lambda: flash_attn_fp8_func(
        q,
        k,
        v,
        softmax_scale=kw["sm_scale"],
        causal=kw["causal"],
        window_size=kw.get("window_size", (-1, -1)),
    )


def _make_fp8_varlen_fn(q, k, v, **kw):
    return lambda: flash_attn_varlen_fp8_func(
        q,
        k,
        v,
        kw["cu_seqlens_q"],
        kw["cu_seqlens_k"],
        kw["max_seqlen_q"],
        kw["max_seqlen_k"],
        softmax_scale=kw["sm_scale"],
        causal=kw["causal"],
        window_size=kw.get("window_size", (-1, -1)),
    )


def _make_kvcache_fn(q, k_cache, v_cache, **kw):
    return lambda: flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        cache_seqlens=kw["cache_seqlens"],
        softmax_scale=kw["sm_scale"],
        causal=kw["causal"],
        window_size=kw.get("window_size", (-1, -1)),
    )


# Dispatch: function -> make_fn
# fwd/bwd share the same make_fn (bwd is layered on top via autograd.grad)
_MAKE_FN = {
    "fwd": _make_attn_fn,
    "bwd": _make_attn_fn,
    "fwd_varlen": _make_varlen_fn,
    "bwd_varlen": _make_varlen_fn,
    "fwd_kvcache": _make_kvcache_fn,
}

_MAKE_FN_FP8 = {
    "fwd": _make_fp8_fn,
    "fwd_varlen": _make_fp8_varlen_fn,
}


# Gluon fp8 entry points
# Unlike mha_v3's fp8 wrappers, which take high-precision inputs and quantize on
# every call, the gluon kernel takes pre-quantized fp8 q/k/v plus descales. The
# caller (_make_pool_entry with quantize=True) quantizes q/k/v and passes the
# descales in via kw["q_descale"] / kw["k_descale"] / kw["v_descale"].
def _make_fp8_gluon_fn(q_fp8, k_fp8, v_fp8, **kw):
    return lambda: flash_attn_func(
        q_fp8,
        k_fp8,
        v_fp8,
        softmax_scale=kw["sm_scale"],
        causal=kw["causal"],
        window_size=kw.get("window_size", (-1, -1)),
        q_descale=kw["q_descale"],
        k_descale=kw["k_descale"],
        v_descale=kw["v_descale"],
        backend="gluon",
    )


def _make_fp8_varlen_gluon_fn(q_fp8, k_fp8, v_fp8, **kw):
    return lambda: flash_attn_varlen_func(
        q_fp8,
        k_fp8,
        v_fp8,
        kw["cu_seqlens_q"],
        kw["cu_seqlens_k"],
        kw["max_seqlen_q"],
        kw["max_seqlen_k"],
        softmax_scale=kw["sm_scale"],
        causal=kw["causal"],
        window_size=kw.get("window_size", (-1, -1)),
        q_descale=kw["q_descale"],
        k_descale=kw["k_descale"],
        v_descale=kw["v_descale"],
        backend="gluon",
    )


_MAKE_FN_FP8_GLUON = {
    "fwd": _make_fp8_gluon_fn,
    "fwd_varlen": _make_fp8_varlen_gluon_fn,
}


def get_make_fn(function: str, dtype: str, backend: str = "triton") -> Callable:
    if dtype == "fp8":
        if backend == "gluon":
            return _MAKE_FN_FP8_GLUON[function]
        return _MAKE_FN_FP8[function]
    return _MAKE_FN[function]


PREFILL_FNS = ["fwd", "bwd", "fwd_varlen", "bwd_varlen"]
DECODE_FNS = ["fwd_kvcache"]


def make_workloads(
    num_tokens: int,
    max_num_seqs: int,
) -> tuple[list[tuple], list[tuple]]:
    """Generate realistic workloads from vLLM scheduler parameters.

    Prefill: batch x sq = num_tokens (token budget per step).
    Decode: batch = min(num_tokens, max_num_seqs), sq=1.
    Returns (prefill_workloads, decode_workloads).
    Each entry is (batch, sq, sk, causal, functions).
    """
    prefill_seqlens = [256, 1024, num_tokens]
    prefill = [(num_tokens // sq, sq, sq, True, PREFILL_FNS) for sq in prefill_seqlens]
    # Cross-attention (non-causal, sq != sk)
    prefill.append((num_tokens // 1024, 1024, 4096, False, PREFILL_FNS))

    decode_batch = min(num_tokens, max_num_seqs)
    decode = [(decode_batch, 1, sk, True, DECODE_FNS) for sk in [1024, 4096, 8192]]

    return prefill, decode


def model_benchmark_configs(
    args,
    *,
    dtypes: list[str],
    functions: list[str],
    windows: list[tuple[int, int]],
    impl: str,
    fused: bool,
    model: str | None = None,
) -> list[BenchConfig]:
    config_file = args.model_configs
    configs = get_model_configs(config_path=config_file, models=model or "all")
    fa_configs: list[BenchConfig] = []

    for model_name, config in configs.items():
        HQ = config["num_attention_heads"]
        HK = (
            HQ
            if config["num_key_value_heads"] is None
            else config["num_key_value_heads"]
        )
        HEAD_DIM = config.get("head_dim", config["hidden_size"] // HQ)
        if args.sq:
            b = args.b if args.b else 1
            causal = args.causal if args.causal is not None else True
            workloads = [
                (b, args.sq, args.sk if args.sk else args.sq, causal, functions)
            ]
        else:
            # Realistic serving on MI350 node: 8192 token budget per step, 64 concurrent decodes
            prefill, decode = make_workloads(num_tokens=8192, max_num_seqs=64)
            workloads = prefill + decode
            if args.b:
                workloads = [
                    (args.b, sq, sk, c, fns) for (_, sq, sk, c, fns) in workloads
                ]
            if args.causal is not None:
                workloads = [
                    (b, sq, sk, c, fns)
                    for (b, sq, sk, c, fns) in workloads
                    if c == args.causal
                ]

        for (b, sq, sk, causal, workload_fns), d in itertools.product(
            workloads, dtypes
        ):
            for fn in workload_fns:
                if fn not in functions:
                    continue
                for wl, wr in windows:
                    fa_configs.append(
                        BenchConfig(
                            model=model_name,
                            batch=b,
                            hq=HQ,
                            hk=HK,
                            sq=sq,
                            sk=sk,
                            d_head=HEAD_DIM,
                            d_head_v=HEAD_DIM,
                            causal=causal,
                            function=fn,
                            dtype_str=d,
                            impl=impl,
                            fused=fused and d != "fp8",
                            window_size_left=wl,
                            window_size_right=wr,
                        )
                    )

    return fa_configs


def pad_rearrange_dropout_mask(
    S_dmask,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    seqlen_q,
    seqlen_k,
    num_q_heads,
):
    batch_size = cu_seqlens_q.numel() - 1

    padded_dropout_mask = torch.ones(
        (batch_size, num_q_heads, seqlen_q, seqlen_k),
        device="cuda",
        dtype=torch.float32,
    )
    for b in range(batch_size):
        start_q = cu_seqlens_q[b].item()
        end_q = cu_seqlens_q[b + 1].item()
        start_k = cu_seqlens_k[b].item()
        end_k = cu_seqlens_k[b + 1].item()

        seqlen_q = end_q - start_q
        seqlen_k = end_k - start_k
        for h in range(S_dmask.shape[1]):
            padded_dropout_mask[b, h, :max_seqlen_q, :max_seqlen_k] = S_dmask[
                b, h, :, :
            ]

    return padded_dropout_mask


def _make_triton_benchmark(run: BenchRun) -> list:
    # Row schema (names + order) comes from BenchConfig.to_dict(); configs are
    # non-empty here (run_benchmark returns early otherwise).
    x_names = list(run.configs[0].to_dict())
    return [
        triton.testing.Benchmark(
            x_names=x_names,
            x_vals=[tuple(c.to_dict().values()) for c in run.configs],
            line_arg="provider",
            line_vals=[run.unit],
            line_names=[run.unit],
            styles=[("red", "-")],
            ylabel=run.unit,
            plot_name=run.plot_name,
            args={
                "torch_dtype": run.torch_dtype,
                "unit": run.unit,
            },
        )
    ]


class _CsvWriter:
    """Incrementally writes benchmark results to CSV."""

    def __init__(self, run: BenchRun):
        self._path: str | None = None
        self._written = 0
        self._skipped = 0
        if not run.save_path:
            return
        import os

        os.makedirs(run.save_path, exist_ok=True)
        self._path = os.path.join(run.save_path, f"{run.plot_name}.csv")
        # Header = the row's key columns (from to_dict) + the metric (the unit).
        header = [*run.configs[0].to_dict(), run.unit]
        with open(self._path, "w") as f:
            f.write(",".join(header) + "\n")

    def write(self, config: BenchConfig, value: float | None) -> None:
        if self._path is None:
            return
        if value is None:
            self._skipped += 1
            return
        with open(self._path, "a") as f:
            cells = [*config.to_dict().values(), value]
            f.write(",".join(str(x) for x in cells) + "\n")
        self._written += 1

    def summary(self) -> None:
        if self._path is None:
            return
        msg = f"\nResults written to {self._path} ({self._written} rows"
        if self._skipped:
            msg += f", {self._skipped} skipped"
        msg += ")"
        print(msg, flush=True)


def _rdna_memory_bytes() -> int:
    """Device memory for the RDNA skip check. Fall back to 16 GiB if unknown."""
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        total = int(getattr(props, "total_memory", 0) or 0)
        if total > 0:
            return total
    except Exception:  # noqa: BLE001 -- import-only or no GPU
        pass
    return 16 * 1024**3


def _filter_by_memory(configs: list[BenchConfig]) -> list[BenchConfig]:
    """Skip large configs that would OOM on this RDNA device."""
    if not get_arch().is_rdna:
        return configs
    vram = _rdna_memory_bytes()
    limit = vram * 0.8
    kept = []
    for c in configs:
        if c.estimated_memory > limit:
            print(
                f"[SKIP] {c} -- {c.estimated_memory / 1e9:.1f}GB exceeds {vram // 1024**3}GB VRAM",
                flush=True,
            )
        else:
            kept.append(c)
    return kept


def run_benchmark(run: BenchRun):
    torch.manual_seed(20)
    filtered = _filter_by_memory(run.configs)
    if len(filtered) < len(run.configs):
        run = dataclasses.replace(run, configs=filtered)
    if not run.configs:
        print("[bench] no configs to run (all filtered by memory).", flush=True)
        return
    total = len(run.configs)
    counter = 0
    csv = _CsvWriter(run)

    @triton.testing.perf_report(_make_triton_benchmark(run))
    def bench_mha(
        model,
        BATCH,
        HQ,
        HK,
        N_CTX_Q,
        N_CTX_K,
        D_HEAD,
        D_HEAD_V,
        causal,
        function,
        dtype,
        impl,
        fused,
        window_left,
        window_right,
        torch_dtype,
        unit,
        provider,
        dropout=0.0,
        sm_scale=None,
        device="cuda",
    ):
        nonlocal counter
        counter += 1
        config = run.configs[counter - 1]
        label = model or "custom"
        mem_gb = config.estimated_memory / 1e9
        window_str = (
            f" window=({window_left},{window_right})"
            if window_left >= 0 or window_right >= 0
            else ""
        )
        print(
            f"[{counter}/{total}] {label} B={BATCH} HQ={HQ} HK={HK} "
            f"sq={N_CTX_Q} sk={N_CTX_K} d={D_HEAD} {function} {dtype} "
            f"causal={causal}{window_str} ({mem_gb:.1f}GB)",
            flush=True,
        )
        try:
            value = _run_single_benchmark(
                model,
                BATCH,
                HQ,
                HK,
                N_CTX_Q,
                N_CTX_K,
                D_HEAD,
                D_HEAD_V,
                causal,
                function,
                dtype,
                impl,
                fused,
                window_left,
                window_right,
                torch_dtype,
                unit,
                dropout,
                sm_scale,
                device,
                run,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  [SKIP] {e}", flush=True)
            value = None
        finally:
            torch.cuda.empty_cache()
        csv.write(config, value)
        return value if value is not None else 0

    def _run_single_benchmark(
        model,
        BATCH,
        HQ,
        HK,
        N_CTX_Q,
        N_CTX_K,
        D_HEAD,
        D_HEAD_V,
        causal,
        function,
        dtype,
        impl,
        fused,
        window_size_left,
        window_size_right,
        torch_dtype,
        unit,
        dropout,
        sm_scale,
        device,
        run,
    ):
        assert dropout <= 0.0, "Dropout not supported in this benchmark."
        is_bwd = function.startswith("bwd")
        is_varlen = "varlen" in function
        is_decode = function == "fwd_kvcache"
        is_gluon = run.backend == "gluon"
        requires_grad = is_bwd
        return_lse = True
        return_attn_probs = False
        has_pe = D_HEAD > D_HEAD_V
        window_size = (window_size_left, window_size_right)
        mha_set_impl(impl)
        # Native Triton and Gluon support a left window (and a sink on the native
        # one-kernel path). A right window needs dao_ai or the fp8/FA3 path.
        # Skip that combo cleanly rather than hard-error mid-sweep.
        if is_gluon and not is_gluon_available():
            warnings.warn(
                "Skipping: Gluon MHA backend is not available on this device."
            )
            return 0
        if (
            window_size_right >= 0
            and not is_gluon
            and impl != "dao_ai"
            and dtype != "fp8"
        ):
            warnings.warn(
                "Skipping: right sliding window needs -impl dao_ai (or an fp8 dtype)."
            )
            return 0
        if is_gluon and window_size_right >= 0:
            warnings.warn("Skipping: Gluon backend does not support a right window.")
            return 0
        if (fused or dtype == "fp8") and (has_pe or run.sink):
            warnings.warn("Skipping: PE or sink not supported with fused bwd / fp8.")
            return 0
        # The Gluon kernel is forward-only and has no KV cache path
        # (see aiter.ops.triton.attention.mha gluon backend).
        if is_gluon and (is_bwd or is_decode):
            warnings.warn("Skipping: Gluon backend only supports fwd / fwd_varlen.")
            return 0
        # Fused backward rejects a left window. dao_ai does not use that path.
        if fused and is_bwd and window_size_left > 0 and impl != "dao_ai":
            warnings.warn("Skipping: fused bwd does not support a sliding window.")
            return 0
        mha_set_use_fused_bwd_kernel(fused)
        make_fn = get_make_fn(function, dtype, run.backend)

        # Default softmax scale to match standard attention
        if sm_scale is None:
            sm_scale = 1.0 / (D_HEAD**0.5)

        # FLOPS calculation variables
        total_flops = 0.0
        # Varlen's padding mask must be generated once per benchmark point (not per
        # rotating-buffer pool entry): it fixes cu_seqlens/max_seqlen (and so every
        # entry's unpadded tensor shapes) so a CUDA graph can capture across entries
        # that only vary q/k/v content, not shape.
        query_padding_mask = key_padding_mask = None
        if is_varlen:
            query_padding_mask = generate_random_padding_mask(
                N_CTX_Q, BATCH, device, mode="full" if run.equal_seqlens else "random"
            )
            key_padding_mask = generate_random_padding_mask(
                N_CTX_K, BATCH, device, mode="full" if run.equal_seqlens else "random"
            )
        elif is_decode:
            total_flops += 2.0 * BATCH * HQ * N_CTX_Q * N_CTX_K * (D_HEAD + D_HEAD_V)
        else:
            total_flops += (
                2.0
                * BATCH
                * HQ
                * _count_valid_attention_elements(N_CTX_Q, N_CTX_K, causal, window_size)
                * (D_HEAD + D_HEAD_V)
            )

        def _make_pool_entry(quantize: bool = False):
            """Build one rotating-buffer pool entry.

            If ``quantize`` is set, q/k/v are quantized to fp8 (per batch/head)
            here, outside the timed call; the returned q/k/v inputs are the fp8
            tensors and the descales are forwarded to ``make_fn`` via fn_kwargs.
            """
            q = torch.randn(
                (BATCH, N_CTX_Q, HQ, D_HEAD),
                device=device,
                dtype=torch_dtype,
                requires_grad=requires_grad,
            )
            k = torch.randn(
                (BATCH, N_CTX_K, HK, D_HEAD),
                device=device,
                dtype=torch_dtype,
                requires_grad=requires_grad,
            )
            v = torch.randn(
                (BATCH, N_CTX_K, HK, D_HEAD_V),
                device=device,
                dtype=torch_dtype,
                requires_grad=requires_grad,
            )
            sink = (
                torch.randn(
                    (HQ,), device=device, dtype=torch_dtype, requires_grad=requires_grad
                )
                if run.sink
                else None
            )

            cu_seqlens_q = cu_seqlens_k = None
            if is_decode:
                # KV cache: q is (B, 1, Hq, D), k/v caches are (B, sk, Hk, D)
                q_input = q[:, :N_CTX_Q, :, :]  # (B, sq, Hq, D)
                k_input = k[:, :N_CTX_K, :, :]  # (B, sk, Hk, D)
                v_input = v[:, :N_CTX_K, :, :D_HEAD_V]
                cache_seqlens = torch.full(
                    (BATCH,), N_CTX_K, dtype=torch.int32, device=device
                )
                fn_kwargs = {
                    "sm_scale": sm_scale,
                    "causal": causal,
                    "cache_seqlens": cache_seqlens,
                }
                fwd_fn = make_fn(q_input, k_input, v_input, **fn_kwargs)
            elif is_varlen:
                (
                    q_unpad,
                    k_unpad,
                    v_unpad,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                ) = generate_qkv(
                    q, k, v, query_padding_mask, key_padding_mask, kvpacked=False
                )
                q_unpad.requires_grad = requires_grad
                k_unpad.requires_grad = requires_grad
                v_unpad.requires_grad = requires_grad

                q_input, k_input, v_input = q_unpad, k_unpad, v_unpad

                fn_kwargs = {
                    "sm_scale": sm_scale,
                    "causal": causal,
                    "dropout": dropout,
                    "return_lse": return_lse,
                    "return_attn_probs": return_attn_probs,
                    "sink": sink,
                    "window_size": window_size,
                    "has_pe": has_pe,
                    "has_sink": run.sink,
                    "backend": run.backend,
                    "cu_seqlens_q": cu_seqlens_q,
                    "cu_seqlens_k": cu_seqlens_k,
                    "max_seqlen_q": max_seqlen_q,
                    "max_seqlen_k": max_seqlen_k,
                }
            else:
                q_input, k_input, v_input = q, k, v
                fn_kwargs = {
                    "sm_scale": sm_scale,
                    "causal": causal,
                    "dropout": dropout,
                    "return_lse": return_lse,
                    "return_attn_probs": return_attn_probs,
                    "sink": sink,
                    "window_size": window_size,
                    "has_pe": has_pe,
                    "has_sink": run.sink,
                    "backend": run.backend,
                }

            if quantize:
                fp8_dtype = get_fp8_e4m3_dtype()
                q_input, q_descale = quantize_fp8_per_bh(
                    q_input, fp8_dtype, cu_seqlens_q
                )
                k_input, k_descale = quantize_fp8_per_bh(
                    k_input, fp8_dtype, cu_seqlens_k
                )
                v_input, v_descale = quantize_fp8_per_bh(
                    v_input, fp8_dtype, cu_seqlens_k
                )
                fn_kwargs.update(
                    q_descale=q_descale, k_descale=k_descale, v_descale=v_descale
                )

            if not is_decode:
                fwd_fn = make_fn(q_input, k_input, v_input, **fn_kwargs)

            if is_bwd:
                with torch.enable_grad():
                    triton_out = fwd_fn()[0]
                    d_out = torch.randn_like(triton_out)

                    grad_inputs = (q_input, k_input, v_input)
                    if sink is not None:
                        grad_inputs += (sink,)

                    def call():
                        return torch.autograd.grad(
                            triton_out,
                            grad_inputs,
                            d_out,
                            retain_graph=True,
                        )

            else:
                call = fwd_fn

            return q_input, k_input, v_input, call, cu_seqlens_q, cu_seqlens_k

        _out_val_keys = [
            "q_input",
            "k_input",
            "v_input",
            "call",
            "cu_seqlens_q",
            "cu_seqlens_k",
        ]

        # The gluon fp8 kernel takes pre-quantized fp8 q/k/v plus descales, so
        # quantize once per pool entry, outside the timed call.
        quantize_inputs = is_gluon and dtype == "fp8"
        make_pool_entry = functools.partial(_make_pool_entry, quantize=quantize_inputs)

        if run.profile_dir is not None:
            import os

            entry = dict(zip(_out_val_keys, make_pool_entry()))
            call = entry["call"]

            # Warmup
            for _ in range(3):
                call()
                torch.cuda.synchronize()

            prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                with_stack=True,
            )
            prof.start()
            for _ in range(5):
                call()
                torch.cuda.synchronize()
            prof.stop()

            shape_str = (
                f"{model}_B{BATCH}_HQ{HQ}_HK{HK}_SQ{N_CTX_Q}_SK{N_CTX_K}_D{D_HEAD}"
            )
            print(f"\n--- Profile: {function} {shape_str} ---")
            print(
                prof.key_averages().table(
                    sort_by="self_cuda_time_total",
                    row_limit=30,
                )
            )
            trace_dir = os.path.join(run.profile_dir, f"{function}_{shape_str}")
            os.makedirs(trace_dir, exist_ok=True)
            prof.export_chrome_trace(os.path.join(trace_dir, "trace.json"))
            return 0

        if is_bwd:
            if not hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
                raise RuntimeError(
                    "torch.autograd.graph.set_override_stale_capture_stream is not available "
                    f"(found torch {torch.__version__}); PyTorch >= 2.13 is required."
                )
            # autograd.grad's graph is built on the default stream; let CUDA graph
            # capture (on its own side stream) adopt that stale reference.
            torch.autograd.graph.set_override_stale_capture_stream(True)

        # mha_v3's non-gluon fp8 wrappers (flash_attn_fp8_func / _varlen_fp8_func)
        # quantize their high-precision inputs on every call, by design (see the
        # module docstring). That quantization does a CPU->GPU copy, which CUDA
        # graph capture disallows mid-capture, so this one combo can't use the
        # rotating-buffer/capture path -- fall back to the original single-buffer
        # plain do_bench. The gluon fp8 path pre-quantizes outside the returned
        # call (see _make_pool_entry's quantize flag) and has no such restriction.
        needs_plain_do_bench = dtype == "fp8" and not is_gluon

        # Pool length floor is lowered to 2 in parse_args (--rot-bufs-min-pool-len).
        if not needs_plain_do_bench:
            rot_bufs = run.bencher.build_pool(
                [make_pool_entry],
                [_out_val_keys],
            )
            sample = rot_bufs[0]
        else:
            sample = dict(zip(_out_val_keys, make_pool_entry()))

        base_elem = torch.tensor([], dtype=torch_dtype).element_size()
        if is_varlen:
            num_contexts = len(sample["cu_seqlens_q"]) - 1
            for i in range(num_contexts):
                seqlen_q = (
                    sample["cu_seqlens_q"][i + 1] - sample["cu_seqlens_q"][i]
                ).item()
                seqlen_k = (
                    sample["cu_seqlens_k"][i + 1] - sample["cu_seqlens_k"][i]
                ).item()
                total_flops += (
                    _count_valid_attention_elements(
                        seqlen_q, seqlen_k, causal, window_size
                    )
                    * HQ
                    * (D_HEAD + D_HEAD_V)
                    * 2.0
                )
            total_num_tokens_q = sample["cu_seqlens_q"][-1].item()
            total_num_tokens_k = sample["cu_seqlens_k"][-1].item()
        else:
            total_num_tokens_q = BATCH * N_CTX_Q
            total_num_tokens_k = BATCH * N_CTX_K

        if needs_plain_do_bench:
            ms = triton.testing.do_bench(sample["call"])
        else:

            def _run(call, **_):
                call()

            ms = run.bencher.bench(_run)

        if is_bwd:
            total_flops *= 2.5  # 2.0(bwd) + 0.5(recompute)

        q_size = total_num_tokens_q * HQ * D_HEAD * base_elem
        k_size = total_num_tokens_k * HK * D_HEAD * base_elem
        v_size = total_num_tokens_k * HK * D_HEAD_V * base_elem
        o_size = total_num_tokens_q * HQ * D_HEAD_V * base_elem
        if is_bwd:
            # read q, k, v, do
            mem_read = q_size + k_size + v_size + o_size
            # write dq, dk, dv
            mem_write = q_size + k_size + v_size
        else:
            # read q, k, v
            mem_read = q_size + k_size + v_size
            # write o
            mem_write = o_size
        mem = mem_read + mem_write

        if unit == "ms":
            return ms
        elif unit == "TFLOPS":
            return total_flops / ms * 1e-9
        else:  # GB/s
            return mem / ms * 1e-6

    try:
        bench_mha.run(print_data=True)
    except Exception as e:  # noqa: BLE001
        print(f"\n[WARN] benchmark failed: {e}", flush=True)
    finally:
        csv.summary()


# argparse lacks support for boolean argument type (sigh...)
def str2bool(v):
    if isinstance(v, bool) or v is None:
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


VALID_DTYPES = {"fp16", "bf16", "fp32", "fp8"}

arg_to_torch_dtype = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def parse_args(args: list[str] | None = None) -> BenchRun:
    parser = get_parser(kernel_name="FlashAttention")
    # Configs here range from tiny decode steps to multi-GB prefill shapes
    # (estimated_memory / _filter_by_memory exist for exactly this reason), and
    # the pool-size caps cannot push pool_len below min_pool_len, so the default
    # floor of 4 entries could quadruple an already multi-GB config and OOM
    # (backward retains even more per entry: out, d_out and the autograd graph).
    # Large tensors already exceed L2 on their own and gain little from more
    # rotation, so use a floor of 2.
    override_parser_action(parser, action="--rot-bufs-min-pool-len", default=2)
    # The shared default (1000 kernels per graph, 3 warmup replays and 10 timed
    # replays) makes a large shape take minutes, and a long replay picks up GPU
    # stalls that pull the reported mean up. 20 calls, 1 warmup replay and 3
    # timed replays match a 256 MB rotating pool from a 1.5 MB q/k/v set up
    # (measured on gfx950). A ~0.2 MB set stays a bit warm. Pass the flags to
    # override.
    override_parser_action(parser, action="--graph-kernels-per-graph", default=20)
    override_parser_action(parser, action="--graph-warmup-replays", default=1)
    override_parser_action(parser, action="--graph-num-replays", default=3)
    parser.add_argument(
        "-fn",
        type=str,
        default=None,
        help=f"Function to benchmark: {sorted(VALID_FUNCTIONS)}. Omit for all.",
    )
    parser.add_argument("-b", type=int, default=0)
    parser.add_argument("-hq", type=int, default=0)
    parser.add_argument("-hk", type=int, default=0)
    parser.add_argument("-sq", type=int, default=0)
    parser.add_argument("-sk", type=int, default=0)
    parser.add_argument(
        "-equal_seqlens",
        action="store_true",
        default=False,
        help="If specified, uses equal sequence lengths with varlen functions, i.e t = b * sq",
    )
    parser.add_argument(
        "-d",
        type=int,
        default=0,
        help="Q and K head size, if -dv is absent then -d specifies V head size too",
    )
    parser.add_argument("-dv", type=int, default=0, help="optional V head size")
    parser.add_argument("-causal", type=str2bool, default=None)
    parser.add_argument("-quantize_p", action="store_true", default=False)
    parser.add_argument(
        "--dtype",
        default="bf16",
        help="Comma-separated compute types to benchmark: bf16, fp16, fp32, fp8 (e.g. --dtype bf16,fp8)",
    )
    parser.add_argument("-bench_torch", action="store_true", default=False)
    parser.add_argument("-fused_bwd", action="store_true", default=False)
    parser.add_argument("-print_vgpr", action="store_true", default=False)

    parser.add_argument(
        "-persistent",
        nargs="?",
        const="fixed",
        choices=["fixed", "dynamic"],
        default=None,
        help="Enable persistent kernels. Use '-persistent dynamic' for dynamic scheduling of the tiles.",
    )
    parser.add_argument(
        "-o",
        type=str,
        default=None,
        metavar="DIR",
        help="Write performance results to CSV in DIR",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        metavar="DIR",
        help="Enable torch.profiler and write chrome traces to DIR.",
    )
    parser.add_argument(
        "-sink", action="store_true", default=False, help="use attention sink"
    )
    parser.add_argument(
        "-impl",
        type=str,
        default="default",
        choices=["default", "dao_ai"],
        help="MHA forward implementation: default (_attn_fwd) or dao_ai (Dao-AI FlashAttention)",
    )
    parser.add_argument(
        "--window-size-left",
        type=int,
        default=None,
        help=(
            "Left sliding window size. -1 means no left bound. "
            f"Omit both window options to run the default sweep {DEFAULT_WINDOWS}. "
            "Pass either flag to run one window. An omitted side is -1. "
            "Dense only bench when both window sizes are -1."
        ),
    )
    parser.add_argument(
        "--window-size-right",
        type=int,
        default=None,
        help=(
            "Right sliding window size. -1 means no right bound. "
            "Please also check related help of --window-size-left option."
        ),
    )
    parsed = parser.parse_args(args=args)

    # Validate dtypes
    dtypes = [d.strip() for d in parsed.dtype.split(",")]
    for d in dtypes:
        assert (
            d in VALID_DTYPES
        ), f"Unknown dtype '{d}'. Supported: {sorted(VALID_DTYPES)}"
    tensor_dtype_str = next((d for d in dtypes if d != "fp8"), "bf16")
    torch_dtype = arg_to_torch_dtype[tensor_dtype_str]

    # Validate function
    if parsed.fn:
        assert (
            parsed.fn in VALID_FUNCTIONS
        ), f"Unknown function '{parsed.fn}'. Supported: {sorted(VALID_FUNCTIONS)}"

    custom = bool(parsed.hq or parsed.hk or parsed.d or parsed.dv)
    if custom:
        if not parsed.dv:
            parsed.dv = parsed.d
        assert (
            parsed.b and parsed.hq and parsed.sq and parsed.d and parsed.dv
        ), "Custom config requires: -b, -hq, -sq, -d (and optionally -dv)."
    if parsed.model:
        assert (
            not custom
        ), "--model sets hq, hk, d from the config. Do not provide them."

    # Resolve metric/unit
    metric = parsed.metric or "throughput"
    unit_map = {"throughput": "TFLOPS", "time": "ms", "bandwidth": "GB/s"}
    unit = unit_map[metric]

    # Build configs
    impl = parsed.impl
    fused = parsed.fused_bwd
    functions = [parsed.fn] if parsed.fn else sorted(VALID_FUNCTIONS)
    windows = _resolve_windows(parsed.window_size_left, parsed.window_size_right)
    d_head = parsed.d if parsed.d else 128
    d_head_v = parsed.dv if parsed.dv else d_head

    if custom:
        hk = parsed.hk if parsed.hk else parsed.hq
        sk = parsed.sk if parsed.sk else parsed.sq
        causals = [parsed.causal] if parsed.causal is not None else [False, True]
        configs = [
            BenchConfig(
                model=f"custom_B{parsed.b}_HQ{parsed.hq}_HK{hk}",
                batch=parsed.b,
                hq=parsed.hq,
                hk=hk,
                sq=parsed.sq,
                sk=sk,
                d_head=d_head,
                d_head_v=d_head_v,
                causal=c,
                function=fn,
                dtype_str=d,
                impl=impl,
                fused=fused and d != "fp8",
                window_size_left=wl,
                window_size_right=wr,
            )
            for c, fn, d in itertools.product(causals, functions, dtypes)
            for wl, wr in windows
        ]
    elif parsed.model:
        configs = model_benchmark_configs(
            parsed,
            dtypes=dtypes,
            functions=functions,
            windows=windows,
            impl=impl,
            fused=fused,
            model=parsed.model,
        )
    else:
        configs = model_benchmark_configs(
            parsed,
            dtypes=dtypes,
            functions=functions,
            windows=windows,
            impl=impl,
            fused=fused,
        )

    return BenchRun(
        configs=configs,
        torch_dtype=torch_dtype,
        unit=unit,
        plot_name=get_caller_name_no_ext(),
        sink=parsed.sink,
        equal_seqlens=parsed.equal_seqlens,
        save_path=parsed.o,
        profile_dir=parsed.profile,
        print_vgpr=parsed.print_vgpr,
        bench_torch=parsed.bench_torch,
        bencher=RotatingBufferBench.from_dict(
            {**get_rot_bufs_kwargs(parsed), **get_do_bench_graph_kwargs(parsed)}
        ),
        backend=parsed.backend,
    )


def main(args: list[str] | None = None) -> None:
    run = parse_args(args=args)

    if run.print_vgpr:
        assert not run.bench_torch, "Do not use -bench_torch with -print_vgpr."
        print("Retrieving VGPR usage for Triton kernels...")

        def fun():
            return run_benchmark(run)

        print_vgpr(fun, get_caller_name_no_ext())
        return

    run_benchmark(run)


if __name__ == "__main__":
    main()
