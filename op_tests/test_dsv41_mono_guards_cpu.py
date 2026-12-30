# SPDX-License-Identifier: MIT
"""CPU-only ABI tests. Load the real launchers without importing AITER or HIP."""

import importlib.util
import math
import os
import sys
import unittest
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


@dataclass(frozen=True)
class Device:
    type: str
    index: int | None


GPU = Device("cuda", 0)
BF16, F32, I32, I64, FP8, U8 = "bf16", "f32", "i32", "i64", "fp8", "u8"


@dataclass(frozen=True)
class Tensor:
    shape: tuple
    dtype: str
    device: Device = GPU
    contiguous: bool = True
    ptr: int = 4096

    @property
    def is_cuda(self):
        return self.device.type == "cuda"

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return {BF16: 2, F32: 4, I32: 4, I64: 8}.get(self.dtype, 1)

    def is_contiguous(self):
        return self.contiguous

    def data_ptr(self):
        return self.ptr


class ReachedState(Exception):
    """The validator accepted the call; stop before any preparation or launch."""


class States:
    def get(self, index):
        if index != GPU.index:
            raise AssertionError(f"wrong device state: {index}")
        raise ReachedState


def load_launcher(name):
    path = Path(__file__).resolve().parents[1] / "aiter" / "ops" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_mono_cpu.ops.{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module._states = States()
    return module


def attention(kind, rows):
    args = {"leading_shape": (rows // 6, 6)}
    if kind != "wo":
        args.update(
            x_fp8=Tensor((rows, 5120), FP8),
            x_scale=Tensor((rows, 160), U8),
            wqkv_w=Tensor((1792, 5120), FP8),
            wqkv_ws=Tensor((56, 160), U8),
            q_norm_w=Tensor((1280,), BF16),
            k_norm_w=Tensor((512,), BF16),
            eps_q=1e-20,
            eps_k=1e-20,
            amax_floor=1e-10,
            wqb_w=Tensor((32768, 1280), FP8),
            wqb_ws=Tensor((1024, 40), U8),
            cos_cache=Tensor((4096, 32), BF16),
            sin_cache=Tensor((4096, 32), BF16),
            positions=Tensor((rows,), I64),
            ring_data=Tensor((12000, 512), U8),
            ring_scale=Tensor((12000, 16), U8),
            batch_ids=Tensor((rows,), I32),
            cu_seqlens_q=Tensor((rows // 6 + 1,), I32),
            slots=Tensor((rows // 6,), I32),
            ring_start=0,
            ring_slots=133,
            slot_rows=133,
            ring_stride=133,
            run_rows=133,
        )
    if kind != "qkv":
        args.update(
            woa_w=Tensor((8192, 4096), FP8),
            woa_ws=Tensor((8, 32, 128), U8),
            wob_w=Tensor((5120, 8192), FP8),
            wob_ws=Tensor((160, 256), U8),
        )
    if kind == "wo":
        args.update(
            x_fp8=Tensor((rows, 8, 4096), FP8), x_scale=Tensor((rows, 8, 128), U8)
        )
    if kind == "plain":
        args.update(
            csa_data=Tensor((4096, 256), U8),
            csa_scale=Tensor((4096, 32), FP8),
            kv_indptr_prefix=Tensor((rows + 1,), I32),
            kv_indices_prefix=Tensor((rows * 128,), I32),
            kv_indptr_extend=Tensor((rows + 1,), I32),
            kv_indices_extend=Tensor((rows * 64,), I32),
            attn_sink=Tensor((64,), F32),
            softmax_scale=512**-0.5,
        )
    return args


def moe(outer):
    args = {
        "gate_weight": Tensor((384, 5120), BF16),
        "correction_bias": Tensor((384,), F32),
        "routed_scaling_factor": 1.0,
        "num_valid_rows": Tensor((1,), I32),
    }
    if math.prod(outer) <= 96:
        return dict(args, x=Tensor((*outer, 5120), BF16))
    return dict(
        args,
        residual=Tensor((*outer, 4, 5120), BF16),
        pre_mix=Tensor((*outer, 4), F32),
        sublayer_output=Tensor((*outer, 5120), BF16),
        post_mix=Tensor((*outer, 4), F32),
        combination=Tensor((*outer, 4, 4), F32),
        hc_fn_packed=Tensor((160, 4, 3, 4, 16, 4), I32),
        hc_scale=Tensor((3,), F32),
        hc_base=Tensor((24,), F32),
        norm_weight=Tensor((5120,), BF16),
        rms_eps=1e-6,
        hc_eps=1e-6,
        sinkhorn_iters=20,
        post_mult=1.0,
        norm_eps=1e-6,
        topk=6,
        renormalize=True,
        scoring_func="sqrtsoftplus",
        num_fused_shared_experts=0,
    )


class _MonoTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # No cuda/empty attributes: even a stream query or an allocation fails the test.
        torch = SimpleNamespace(
            Tensor=Tensor,
            bfloat16=BF16,
            float32=F32,
            int32=I32,
            int64=I64,
            float8_e4m3fn=FP8,
            uint8=U8,
        )
        asm = SimpleNamespace(
            current_raw_stream=None,
            get_function=None,
            get_gfx_from_device=None,
            launch_co=None,
        )
        modules = {
            "torch": torch,
            "_mono_cpu.jit.utils.asm_guard": SimpleNamespace(
                is_gfx1250_asm_supported=None
            ),
            "_mono_cpu.ops.asm.asm_utils": asm,
            "_mono_cpu.ops.flydsl": SimpleNamespace(
                dep4=SimpleNamespace(active=lambda: True)
            ),
        }
        env = {"AITER_DSV41_ATTN_WO_AB_IOD": "1"}
        for stub in (patch.dict(sys.modules, modules), patch.dict(os.environ, env)):
            stub.start()
            cls.addClassCleanup(stub.stop)
        cls.m = load_launcher("dsv41_moe_pre_mono")
        cls.a = load_launcher("dsv41_attn_mono")


class TestMonoGuards(_MonoTestCase):
    def cases(self):
        yield self.a.try_attn_mono, attention("plain", 96)
        yield self.a.try_qkv_q_iod_mono, attention("qkv", 144)
        yield self.a.try_wo_ab_iod_mono, attention("wo", 144)
        yield self.m.try_rtk_mono, moe((6,))
        yield self.m.try_moe_pre_mono, moe((144,))

    def accept(self, fn, args):
        with self.assertRaises(ReachedState, msg=fn.__name__):
            fn(**args)

    def test_all_buckets(self):
        for kind, fn, buckets in (
            ("plain", self.a.try_attn_mono, self.a.PLAIN_BUCKETS),
            ("qkv", self.a.try_qkv_q_iod_mono, self.a.QKV_Q_BUCKETS),
            ("wo", self.a.try_wo_ab_iod_mono, self.a.WO_AB_BUCKETS),
        ):
            for rows in buckets:
                self.accept(fn, attention(kind, rows))
        for rows in self.m.RTK_BUCKETS:
            self.accept(self.m.try_rtk_mono, moe((rows,)))
        for rows in self.m.R2_BUCKETS:
            self.accept(self.m.try_moe_pre_mono, moe((rows,)))

    def test_every_operand_before_state_lookup(self):
        for fn, args in self.cases():
            for name, tensor in args.items():
                if not isinstance(tensor, Tensor):
                    continue
                for change in (
                    {"device": Device("cpu", None)},
                    {"device": Device("cuda", 1)},
                    {"contiguous": False},
                    {"dtype": I64 if tensor.dtype != I64 else I32},
                ):
                    with self.subTest(fn=fn.__name__, operand=name, change=change):
                        self.assertIsNone(
                            fn(**{**args, name: replace(tensor, **change)})
                        )
                if name not in ("kv_indices_prefix", "kv_indices_extend"):
                    with self.subTest(fn=fn.__name__, empty=name):
                        self.assertIsNone(
                            fn(**{**args, name: replace(tensor, shape=(0,))})
                        )

    def test_leading_shape(self):
        for fn, args in self.cases():
            if "leading_shape" not in args:
                continue
            rows = args["x_fp8"].shape[0]
            self.accept(fn, dict(args, leading_shape=(rows,)))
            for shape in (
                (1,),
                (),
                (rows + 1,),
                (0,),
                (-1, -rows),
                (True, rows),
                (float(rows),),
                (Tensor((), I32),),
                None,
            ):
                with self.subTest(fn=fn.__name__, shape=shape):
                    self.assertIsNone(fn(**dict(args, leading_shape=shape)))
        self.assertIsNone(
            self.a.try_attn_mono(**dict(attention("plain", 6), leading_shape=(1,)))
        )

    def test_ring_and_csr(self):
        for fn, args in self.cases():
            if "ring_start" not in args:
                continue
            rows = args["x_fp8"].shape[0]
            for changes in (
                {"ring_stride": 132},
                {"ring_stride": 133.5},
                {"ring_start": 2**31},
                {"slots": Tensor((rows // 6 - 1,), I32)},
                {"cu_seqlens_q": Tensor((rows // 6,), I32)},
                {"positions": Tensor((rows - 1,), I64)},
                {
                    "cos_cache": Tensor((0, 32), BF16),
                    "sin_cache": Tensor((0, 32), BF16),
                },
                {
                    "ring_data": Tensor((132, 512), U8),
                    "ring_scale": Tensor((132, 16), U8),
                },
                {"ring_scale": Tensor((12000, 15), U8)},
            ):
                with self.subTest(fn=fn.__name__, changes=changes):
                    self.assertIsNone(fn(**dict(args, **changes)))
        args = attention("plain", 6)
        for changes in (
            {"csa_data": Tensor((4096, 255), U8)},
            {"csa_scale": Tensor((4095, 32), U8)},
            {"kv_indptr_prefix": Tensor((6,), I32)},
            {"kv_indptr_extend": Tensor((6,), I32)},
            {"kv_indices_prefix": Tensor((2**31,), I32)},
            {"kv_indices_extend": Tensor((1, 2), I32)},
        ):
            self.assertIsNone(self.a.try_attn_mono(**dict(args, **changes)))
        args.update(
            kv_indices_prefix=Tensor((0,), I32), kv_indices_extend=Tensor((0,), I32)
        )
        self.accept(self.a.try_attn_mono, args)

    def test_r2_fixed_layouts(self):
        args = moe((144,))
        for name, shape in (
            ("residual", ()),
            ("residual", (144,)),
            ("residual", (144, 0, 5120)),
            ("residual", (144, 4, 0)),
            ("norm_weight", (1,)),
            ("norm_weight", (1, 5120)),
            ("pre_mix", (144, 3)),
            ("post_mix", (4, 144)),
            ("combination", (144, 16)),
            ("sublayer_output", (144, 5119)),
            ("hc_scale", (2,)),
            ("hc_base", (23,)),
            ("hc_fn_packed", (159, 4, 3, 4, 16, 4)),
            ("hc_fn_packed", (24, 20480)),
        ):
            with self.subTest(name=name, shape=shape):
                bad = replace(args[name], shape=shape)
                self.assertIsNone(self.m.try_moe_pre_mono(**{**args, name: bad}))
        multi = moe((24, 6))
        multi["post_mix"] = Tensor((24, 6, 4, 1), F32)
        self.accept(self.m.try_moe_pre_mono, multi)

    def test_count_and_alignment(self):
        for fn, args in self.cases():
            if "num_valid_rows" in args:
                for valid_rows in (None, Tensor((), I32), Tensor((2,), I32)):
                    self.accept(fn, dict(args, num_valid_rows=valid_rows))
                bias = replace(args["correction_bias"], ptr=4100)
                self.assertIsNone(fn(**dict(args, correction_bias=bias)))

    def test_placed_destination(self):
        source = Tensor((1, 32768, 1280), FP8)
        self.assertTrue(self.a._valid_placed_weight(source, source))
        for change in (
            {"device": Device("cuda", 1)},
            {"shape": (1,)},
            {"contiguous": False},
        ):
            self.assertFalse(
                self.a._valid_placed_weight(replace(source, **change), source)
            )


class TestMoeStreams(_MonoTestCase):
    """Execute the production host packers, stopping at the launch boundary."""

    def setUp(self):
        m = self.m
        m.reset_stats()
        self.stream = 0  # A null raw handle is a valid owner, not an unset one.
        self.capturing = False
        self.ptr = count(65536, 4096)
        self.launches = []
        self.allocations = 0

        def alloc(shape, dtype, device=GPU):
            self.allocations += 1
            return Tensor(shape, dtype, device, ptr=next(self.ptr))

        def record(fn, grid, block, buf, *, stream, shared_mem):
            self.launches.append((stream, bytes(buf)))

        cuda = SimpleNamespace(
            current_device=lambda: 0,
            device=lambda idx: nullcontext(),
            is_current_stream_capturing=lambda: self.capturing,
        )
        self.enterContext(patch.object(m.torch, "cuda", cuda, create=True))
        self.enterContext(patch.object(m.torch, "empty", alloc, create=True))
        self.enterContext(patch.object(m.torch, "zeros", alloc, create=True))
        self.enterContext(
            patch.object(
                m.torch, "empty_like", lambda t: alloc(t.shape, t.dtype), create=True
            )
        )
        self.enterContext(patch.object(m.torch, "float8_e8m0fnu", U8, create=True))
        self.enterContext(
            patch.object(
                Tensor,
                "new_empty",
                lambda t, shape, dtype=None: alloc(shape, dtype or t.dtype),
                create=True,
            )
        )
        self.enterContext(patch.object(Tensor, "view", lambda t, *args: t, create=True))
        self.enterContext(
            patch.object(m, "_alloc_aligned_bytes", lambda n, a, d: alloc((n,), U8))
        )
        self.enterContext(
            patch.object(m, "current_raw_stream", lambda idx: self.stream)
        )
        self.enterContext(patch.object(m, "launch_co", record))

        def bucket(rows, kind):
            return m._BucketEntry(
                rows=rows,
                kind=kind,
                threads=256,
                mhc_split_k=8,
                n_virtual=128,
                records_off=4096 if kind == "r2" else 0,
                func=kind,
                thunks=(),
                eager_sync_counters=Mock(),
                eager_sync_ptr=next(self.ptr),
                graph_sync_ptr=next(self.ptr),
            )

        self.state = m._DeviceState(
            GPU,
            {r: bucket(r, "rtk") for r in (6, 12)},
            {144: bucket(144, "r2")},
            None,
            None,
            Mock(),
            m._ScratchBank(GPU),
            m._ScratchBank(GPU),
        )
        self.enterContext(patch.object(m, "_states", {0: self.state}))

    def call(self, rows, *, decline=False):
        m = self.m
        args = moe((rows,))
        for key, value in args.items():
            if isinstance(value, Tensor):
                args[key] = replace(value, ptr=next(self.ptr))
        r2 = rows == 144
        fn = m.try_moe_pre_mono if r2 else m.try_rtk_mono
        before = len(self.launches)
        allocations = self.allocations
        output = fn(**args)
        if decline:
            self.assertIsNone(output)
            self.assertEqual(self.allocations, allocations)
            self.assertEqual(len(self.launches), before)
            return
        self.assertIsNotNone(output)
        self.assertEqual(len(self.launches), before + 1)
        stream, buf = self.launches[-1]
        self.assertEqual(stream, self.stream)
        self.assertEqual(len(buf), 688 if r2 else 416)
        bank = self.state.graph_scratch if self.capturing else self.state.eager_scratch
        router = m._ROUTER_PACK.unpack_from(buf, 256 if r2 else 0)
        topk = m._TOPK_EXP_PACK.unpack_from(buf, 320 if r2 else 64)
        self.assertEqual(router[0], bank.gating_ptr)
        self.assertEqual(router[4:6], (bank.router_ws_ptr, bank.router_sem_ptr))
        self.assertEqual(router[2], args["gate_weight"].ptr)
        self.assertEqual(
            topk[:4],
            (router[0], args["correction_bias"].ptr, output[-2].ptr, output[-1].ptr),
        )
        if r2:
            mhc = m._MHC_PACK.unpack_from(buf)
            self.assertEqual(mhc[0], args["residual"].ptr)
            self.assertEqual(mhc[16:18], (bank.mhc_partials_ptr, bank.mhc_counters_ptr))
            self.assertEqual(router[1], output[1].ptr)
            return m._JOIN2_PACK.unpack_from(buf, 656)
        self.assertEqual(router[1], args["x"].ptr)
        return m._JOIN1_PACK.unpack_from(buf, 400)

    def test_eager_two_streams(self):
        st = self.state
        sync = st.rtk_buckets[6].eager_sync_ptr
        self.assertEqual(self.call(6), (sync, 256, 0))
        self.stream = 7
        self.m.reset_moe_pre_mono_step(GPU)
        for rows in (6, 12, 144):
            self.call(rows, decline=True)
        self.assertEqual(st.eager_scratch.thunk_cursor, 1)
        self.assertEqual(st.rtk_buckets[12].eager_seq, 0)
        self.assertEqual(st.r2_buckets[144].eager_seq, 0)
        self.stream = 0
        self.assertEqual(self.call(6), (sync, 512, 0))
        r2 = st.r2_buckets[144].eager_sync_ptr
        self.assertEqual(self.call(144), (r2, 256, 0, r2, 1, 4096))

    def test_r2_first_and_rollover(self):
        self.stream = 7
        self.call(144)
        bucket = self.state.r2_buckets[144]
        bucket.eager_seq = 500_000
        self.stream = 8
        self.call(6, decline=True)
        self.call(144, decline=True)
        bucket.eager_sync_counters.zero_.assert_not_called()
        self.assertEqual(bucket.eager_seq, 500_000)
        self.stream = 7
        self.assertEqual(self.call(144)[1], 256)
        bucket.eager_sync_counters.zero_.assert_called_once_with()

    def test_graph_first_does_not_claim_eager(self):
        self.capturing = True
        self.stream = 8
        self.m.reset_moe_pre_mono_step(GPU)
        self.call(6)
        self.m.end_moe_pre_mono_step(GPU)
        self.capturing = False
        self.stream = 0
        self.call(144)
        self.stream = 8
        self.call(6, decline=True)

    def test_end_after_capture_closes_previous_stream(self):
        self.capturing = True
        self.stream = 8
        self.m.reset_moe_pre_mono_step(GPU)
        self.call(6)
        self.capturing = False
        self.stream = 0
        self.m.end_moe_pre_mono_step(GPU)
        self.capturing = True
        self.stream = 8
        self.call(6, decline=True)
        self.stream = 9
        self.m.reset_moe_pre_mono_step(GPU)
        self.assertEqual(self.call(6)[1], 256)
        self.m.end_moe_pre_mono_step(GPU)

    def test_capture_reset_is_stream_scoped(self):
        m, st = self.m, self.state
        self.call(6)
        self.call(144)
        self.stream = 8
        self.capturing = True
        self.call(6, decline=True)
        m.reset_moe_pre_mono_step(GPU)
        sync = st.rtk_buckets[6].graph_sync_ptr
        self.assertEqual(self.call(6), (sync, 256, 0))
        r2 = st.r2_buckets[144].graph_sync_ptr
        self.assertEqual(self.call(144), (r2, 256, 0, r2, 1, 4096))
        for name in (
            "gating_ptr",
            "router_ws_ptr",
            "router_sem_ptr",
            "mhc_partials_ptr",
            "mhc_counters_ptr",
        ):
            self.assertNotEqual(
                getattr(st.eager_scratch, name), getattr(st.graph_scratch, name)
            )
        self.stream = 9
        m.reset_moe_pre_mono_step(GPU)
        self.call(6, decline=True)
        self.call(144, decline=True)
        m.end_moe_pre_mono_step(GPU)
        st.graph_counter_slices.zero_.assert_called_once_with()
        self.stream = 8
        self.assertEqual(self.call(6), (sync, 512, 0))
        m.end_moe_pre_mono_step(GPU)
        self.call(144, decline=True)
        m.reset_moe_pre_mono_step(GPU)
        self.assertEqual(self.call(144)[1], 256)
        m.end_moe_pre_mono_step(GPU)
        self.capturing = False
        self.call(6, decline=True)
        self.stream = 0
        self.assertEqual(self.call(6)[1], 512)
        self.assertEqual(self.call(144)[1], 512)


if __name__ == "__main__":
    unittest.main()
