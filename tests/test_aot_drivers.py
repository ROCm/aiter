"""AOT driver coverage: MLA config wiring, PA-Gluon's GPU worker policy and
the MegaMoE deployment profiles."""

import inspect
import pathlib
import sys
import unittest
from unittest.mock import MagicMock, call, patch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from aiter.aot import asm_mla_decode_fwd as driver
from csrc.cpp_itfs import utils as cpp_itfs_utils
from csrc.cpp_itfs.mla import asm_mla_decode_fwd as compile_module
from csrc.cpp_itfs.pa_gluon_aot import pa_decode_gluon_aot_prebuild as pa_gluon


class AsmMlaDecodeAotTest(unittest.TestCase):
    def test_config_fields_match_compile_api(self):
        compile_parameters = tuple(
            inspect.signature(compile_module.compile).parameters
        )[:6]

        self.assertEqual(driver.MLAConfig._fields, compile_parameters)


class PaGluonProcessLimitTest(unittest.TestCase):
    def run_one_config(self):
        return pa_gluon.run_multi_pa_gluon_test(
            block_sizes=[16],
            head_configs=[(1, 1)],
            context_length=[1],
            batch_sizes=[1],
            query_lengths=[1],
            quant_mode=["per_tensor"],
            trans_v=[False],
            kv_varlen=[False],
            compute_types_quant_q_and_kv=[[torch.bfloat16, False, False]],
            use_torch_flash_ref_options=[True],
            use_aot_impl_options=[True],
            context_partition_size_options=[256],
            sinks_options=[False],
            sliding_window_options=[0],
        )

    @patch.object(pa_gluon.torch.cuda, "device_count", return_value=3)
    @patch.object(pa_gluon, "get_gpu_worker_count", return_value=1)
    def test_pool_uses_gpu_worker_policy(self, worker_count, device_count):
        executor = MagicMock()
        executor.__enter__.return_value = executor
        executor.__exit__.return_value = False
        executor.map.return_value = []

        with patch.object(
            pa_gluon.concurrent.futures,
            "ProcessPoolExecutor",
            return_value=executor,
        ) as pool:
            result = self.run_one_config()

        device_count.assert_called_once_with()
        worker_count.assert_called_once_with(1, 3)
        self.assertEqual(pool.call_args.kwargs["max_workers"], 1)
        self.assertIs(
            pool.call_args.kwargs["initializer"],
            pa_gluon._init_gpu_worker,
        )
        counter, devices = pool.call_args.kwargs["initargs"]
        self.assertEqual(counter.value, 0)
        self.assertEqual(devices, 3)
        self.assertEqual(len(result), 0)

    def test_prebuild_requires_a_visible_gpu_before_starting_workers(self):
        with (
            patch.object(pa_gluon.torch.cuda, "device_count", return_value=0),
            patch.object(pa_gluon.concurrent.futures, "ProcessPoolExecutor") as pool,
            self.assertRaisesRegex(RuntimeError, "requires at least one visible GPU"),
        ):
            self.run_one_config()
        pool.assert_not_called()

    def test_workers_are_bound_evenly_to_visible_devices(self):
        counter = pa_gluon.multiprocessing.get_context("spawn").Value("i", 0)
        with (
            patch.object(pa_gluon, "configure_worker_subprocesses") as configure,
            patch.object(pa_gluon.torch.cuda, "set_device") as set_device,
        ):
            for _ in range(7):
                pa_gluon._init_gpu_worker(counter, 3)

        self.assertEqual(configure.call_count, 7)
        self.assertEqual(
            set_device.call_args_list,
            [call(device) for device in [0, 1, 2, 0, 1, 2, 0]],
        )

    def test_kernel_allocations_use_the_workers_assigned_device(self):
        with (
            patch.object(pa_gluon.torch.cuda, "current_device", return_value=2),
            patch.object(pa_gluon.torch, "set_default_device") as default_device,
            patch.object(
                pa_gluon.torch, "tensor", side_effect=RuntimeError("allocation reached")
            ) as tensor,
            self.assertRaisesRegex(RuntimeError, "allocation reached"),
        ):
            pa_gluon.run_pa_gluon_test(
                context_length=1,
                batch_size=1,
                num_heads=(1, 1),
                head_size=128,
                block_size=16,
                compute_type=torch.bfloat16,
                query_length=1,
                quant_mode="per_tensor",
                context_partition_size=256,
                trans_v=False,
                kv_varlen=False,
                use_aot_impl=True,
                quant_q=False,
                quant_kv=False,
            )

        default_device.assert_called_once_with("cuda:2")
        self.assertEqual(tensor.call_args.kwargs["device"], "cuda:2")

    @patch.object(cpp_itfs_utils, "get_worker_count_for", return_value=1)
    def test_nested_build_uses_one_job_on_both_platforms(self, worker_count):
        for windows, command in ((False, ["make", "build"]), (True, ["ninja"])):
            with (
                self.subTest(windows=windows),
                patch.object(cpp_itfs_utils, "IS_WINDOWS", windows),
            ):
                self.assertEqual(cpp_itfs_utils._build_command(3), [*command, "-j1"])
        self.assertEqual(worker_count.call_args_list, [call(3), call(3)])


class MegaMoEProductionJobsTest(unittest.TestCase):
    def test_swigluoai_job_is_its_own_profile(self):
        from aiter.aot.flydsl import mega_moe

        (silu,) = mega_moe.default_jobs((512,), (32,), quants=("a8w4",))
        (oai,) = mega_moe.default_jobs(
            (512,), (32,), quants=("a8w4",), swiglu_limit=7.0, act="swigluoai"
        )
        self.assertEqual((oai["act"], oai["swiglu_limit"]), ("swigluoai", 7.0))
        self.assertTrue(oai["kernel_name"].endswith("_swigluoai"))
        self.assertNotEqual(oai["kernel_name"], silu["kernel_name"])

    def test_v41_flash_ep4_profile(self):
        from aiter.aot.flydsl import mega_moe

        jobs = mega_moe.production_jobs()
        ep4 = [
            job
            for job in jobs
            if job["world_size"] == 4
            and job["topk"] == 6
            and job["experts_per_rank"] == 96
        ]
        # V4-Pro (3 MTPRs x 3 EPLB profiles x 2 quants), Kimi-K3 (3 x 2),
        # V4.1-Flash EP4 / EP2 / EP8 (4 MTPRs x 2 quants each), their DSpark
        # draft layers (3 MTPRs x 2 quants each), Kimi-K2.6 (3 MTPRs, a8w4),
        # V4.1-Flash EP4 R=64 / EP2 R=32 (3 prefill MTPRs x 2 quants each),
        # M3.1 EP4 / EP8 (2 x 2 each), DeepSeek-R1 / V3 (3 MTPRs x 2 quants), Muse Spark
        # EP8 / EP4 (6 MTPRs each, a4w4) and D=4608 EP8 / EP4 (3 MTPRs x 2 quants each);
        # one job serves every rank.
        self.assertEqual(
            len(jobs),
            18 + 6 + 3 * 8 + 3 * 6 + 3 + 2 * 6 + 2 * 4 + 3 * 2 + 2 * 6 + 2 * 6,
        )
        self.assertEqual(
            sorted((job["quant"], job["mtpr"]) for job in ep4),
            sorted(
                (quant, mtpr)
                for quant in ("a8w4", "a4w4")
                for mtpr in (128, 8192, 16384, 32768)
            ),
        )
        for job in ep4:
            self.assertEqual(
                (
                    job["experts_per_rank"],
                    job["model_dim"],
                    job["inter_dim"],
                    job["topk"],
                ),
                (96, 5120, 2304, 6),
            )
        self.assertEqual(len({job["kernel_name"] for job in jobs}), len(jobs))
        # The prefill instances (8192, 16384, 32768) build the large-input kernel too, for both quants.
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import LARGE_M_MTPRS

        self.assertEqual(
            {job["mtpr"] for job in ep4 if job["mtpr"] in LARGE_M_MTPRS},
            {8192, 16384, 32768},
        )
        self.assertEqual(
            {
                job["mtpr"]
                for job in ep4
                if job["quant"] == "a4w4" and job["mtpr"] in LARGE_M_MTPRS
            },
            {8192, 16384, 32768},
        )
        # A4W4 ships the staged, small-input and large-input routes: one job an MTPR, as A8W4.
        self.assertEqual(
            len(
                [
                    job
                    for job in mega_moe.production_jobs(quants=("a4w4",))
                    if job["world_size"] == 4
                    and job["topk"] == 6
                    and job["experts_per_rank"] == 96
                ]
            ),
            4,
        )

    def test_v41_flash_redundant_profiles(self):
        from aiter.aot.flydsl import mega_moe

        def redundant_jobs(**kwargs):
            return sorted(
                (job["world_size"], job["experts_per_rank"], job["quant"], job["mtpr"])
                for job in mega_moe.production_jobs(**kwargs)
                if job["model_dim"] == 5120 and job["experts_per_rank"] in (112, 208)
            )

        # ATOM's prefill recipe: EP4 R=64 (epr112) and EP2 R=32 (epr208), prefill MTPRs only.
        self.assertEqual(
            redundant_jobs(),
            sorted(
                (world, epr, quant, mtpr)
                for world, epr in ((4, 112), (2, 208))
                for quant in ("a8w4", "a4w4")
                for mtpr in (8192, 16384, 32768)
            ),
        )
        self.assertEqual(
            {job[3] for job in redundant_jobs(v41_flash_redundant_mtprs=(16384,))},
            {16384},
        )

    def test_m31_profiles(self):
        from aiter.aot.flydsl import mega_moe
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            fused_layout_supported,
        )

        m31 = [job for job in mega_moe.production_jobs() if job["model_dim"] == 6144]
        # ATOM's M3.1 EP4 and EP8 capacities: max_num_batched_tokens a rank, 512 and 16384.
        self.assertEqual(
            sorted((job["world_size"], job["quant"], job["mtpr"]) for job in m31),
            sorted(
                (world, quant, mtpr)
                for world in (4, 8)
                for quant in ("a8w4", "a4w4")
                for mtpr in (512, 16384)
            ),
        )
        for job in m31:
            self.assertEqual(
                (
                    job["world_size"] * job["experts_per_rank"],
                    job["topk"],
                    job["inter_dim"],
                    job["act"],
                    job["swiglu_limit"],
                    job["combine_wire"],
                ),
                (128, 4, 3072, "swigluoai", 7.0, "bf16"),
            )
            # The replay builds the fused small-input route, so its kernels are preloaded.
            self.assertTrue(
                fused_layout_supported(
                    arch="gfx950",
                    world_size=job["world_size"],
                    model_dim=6144,
                    inter_dim=3072,
                    experts=128,
                    topk=4,
                    quant=job["quant"],
                    swiglu_limit=job["swiglu_limit"],
                    act=job["act"],
                )
            )

    def test_r1_v3_profile(self):
        from aiter.aot.flydsl import mega_moe
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            fused_layout_supported,
        )

        # EP8 DeepSeek-R1 (a4w4) / V3 (a8w4): 32 experts a rank, top-8, d7168 / i2048, SiLU without a clamp.
        r1 = [
            job
            for job in mega_moe.production_jobs()
            if job["model_dim"] == 7168 and job["experts_per_rank"] == 32
        ]
        self.assertEqual(
            sorted((job["quant"], job["mtpr"]) for job in r1),
            sorted((q, m) for q in ("a8w4", "a4w4") for m in (8192, 16384, 32768)),
        )
        for job in r1:
            self.assertEqual(
                (
                    job["world_size"],
                    job["topk"],
                    job["inter_dim"],
                    job["act"],
                    job["swiglu_limit"],
                    job["combine_wire"],
                ),
                (8, 8, 2048, "silu", 0.0, "auto"),
            )
            # The replay builds the fused small- and large-input routes, so their kernels are preloaded.
            self.assertTrue(
                fused_layout_supported(
                    arch="gfx950",
                    world_size=8,
                    model_dim=7168,
                    inter_dim=2048,
                    experts=256,
                    topk=8,
                    quant=job["quant"],
                    swiglu_limit=job["swiglu_limit"],
                    act=job["act"],
                )
            )

    def test_h4608_profiles(self):
        from aiter.aot.flydsl import mega_moe
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            fused_layout_supported,
        )

        jobs = [job for job in mega_moe.production_jobs() if job["model_dim"] == 4608]
        self.assertEqual(
            sorted((job["world_size"], job["quant"], job["mtpr"]) for job in jobs),
            sorted(
                (w, q, m)
                for w in (4, 8)
                for q in ("a8w4", "a4w4")
                for m in (8192, 16384, 32768)
            ),
        )
        for job in jobs:
            self.assertEqual(
                (
                    job["experts_per_rank"],
                    job["inter_dim"],
                    job["topk"],
                    job["act"],
                    job["swiglu_limit"],
                    job["combine_wire"],
                ),
                (384 // job["world_size"], 2304, 8, "situv2", 0.0, "auto"),
            )
            self.assertTrue(
                fused_layout_supported(
                    arch="gfx950",
                    world_size=job["world_size"],
                    model_dim=4608,
                    inter_dim=2304,
                    experts=384,
                    topk=8,
                    quant=job["quant"],
                    swiglu_limit=job["swiglu_limit"],
                    act=job["act"],
                )
            )

    def test_v41_flash_ep2_profile(self):
        from aiter.aot.flydsl import mega_moe
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import LARGE_M_MTPRS

        ep2 = [
            job
            for job in mega_moe.production_jobs()
            if job["world_size"] == 2
            and job["topk"] == 6
            and job["experts_per_rank"] == 192
        ]
        self.assertEqual(
            sorted((job["quant"], job["mtpr"]) for job in ep2),
            sorted(
                (quant, mtpr)
                for quant in ("a8w4", "a4w4")
                for mtpr in (128, 8192, 16384, 32768)
            ),
        )
        for job in ep2:
            self.assertEqual(
                (
                    job["experts_per_rank"],
                    job["model_dim"],
                    job["inter_dim"],
                    job["topk"],
                ),
                (192, 5120, 2304, 6),
            )
        self.assertEqual(
            {job["mtpr"] for job in ep2 if job["mtpr"] in LARGE_M_MTPRS},
            {8192, 16384, 32768},
        )
        self.assertEqual(
            {
                job["mtpr"]
                for job in ep2
                if job["quant"] == "a4w4" and job["mtpr"] in LARGE_M_MTPRS
            },
            {8192, 16384, 32768},
        )
        self.assertEqual(
            len(
                [
                    job
                    for job in mega_moe.production_jobs(quants=("a4w4",))
                    if job["world_size"] == 2
                    and job["topk"] == 6
                    and job["experts_per_rank"] == 192
                ]
            ),
            4,
        )

    def test_v41_flash_draft_profiles(self):
        """The DSpark draft MoE (128 experts, topk 3) on each V4.1-Flash EP width, at the prefill MTPRs; the EP8
        one has the small-input kernel (its replay, combine_wire "auto", builds no large-input kernel: that is
        opt-in, combine_wire="fp8"), the others take the staged route.
        """
        from aiter.aot.flydsl import mega_moe
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            SMALL_M_ONLY_LAYOUTS,
            V41_FLASH_DRAFT_LAYOUTS,
            large_m_layout_mtpr,
        )

        draft = [job for job in mega_moe.production_jobs() if job["topk"] == 3]
        self.assertEqual(
            sorted(
                (job["world_size"], job["experts_per_rank"], job["quant"], job["mtpr"])
                for job in draft
            ),
            sorted(
                (world, 128 // world, quant, mtpr)
                for world in (2, 4, 8)
                for quant in ("a8w4", "a4w4")
                for mtpr in (8192, 16384, 32768)
            ),
        )
        for job in draft:
            layout = (
                job["world_size"],
                job["experts_per_rank"],
                job["model_dim"],
                job["inter_dim"],
            )
            self.assertIn(layout, V41_FLASH_DRAFT_LAYOUTS)
            self.assertEqual(job["swiglu_limit"], mega_moe.SWIGLU_LIMIT)
        self.assertFalse(
            {(job["world_size"], job["experts_per_rank"], 5120, 2304) for job in draft}
            & SMALL_M_ONLY_LAYOUTS
        )
        # The EP8 jobs build no large-input kernel (main's routes, BF16 rows); only combine_wire="fp8" would,
        # with A4W4.
        for job in draft:
            if job["world_size"] == 8:
                self.assertEqual(job["combine_wire"], "auto")
                shape = {
                    "world_size": 8,
                    "experts_per_rank": job["experts_per_rank"],
                    "model_dim": job["model_dim"],
                    "inter_dim": job["inter_dim"],
                    "quant": job["quant"],
                }
                self.assertFalse(
                    large_m_layout_mtpr(
                        job["mtpr"], combine_wire=job["combine_wire"], **shape
                    )
                )
                self.assertEqual(
                    large_m_layout_mtpr(job["mtpr"], combine_wire="fp8", **shape),
                    job["quant"] == "a4w4",
                )

    def test_fp8_wire_jobs_build_the_draft_large_input_kernel(self):
        """The replay's --combine-wire fp8 jobs (MegaMoEV2(combine_wire="fp8"), the opt-in): the EP8 A4W4 draft
        builds its large-input kernel there, under kernel names of their own; A8W4 does not.
        """
        from aiter.aot.flydsl import mega_moe
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            large_m_layout_mtpr,
        )

        jobs = mega_moe.default_jobs(
            mega_moe.V41_FLASH_DRAFT_MTPRS,
            (16,),
            world_size=8,
            topk=mega_moe.V41_FLASH_DRAFT_TOPK,
            model_dim=5120,
            inter_dim=2304,
            combine_wire="fp8",
        )
        self.assertEqual({job["quant"] for job in jobs}, {"a8w4", "a4w4"})
        for job in jobs:
            self.assertEqual(job["combine_wire"], "fp8")
            self.assertTrue(job["kernel_name"].endswith("_fp8wire"), job["kernel_name"])
            self.assertEqual(
                large_m_layout_mtpr(
                    job["mtpr"],
                    world_size=8,
                    experts_per_rank=16,
                    model_dim=5120,
                    inter_dim=2304,
                    quant=job["quant"],
                    combine_wire=job["combine_wire"],
                ),
                job["quant"] == "a4w4",
            )

    def test_v41_flash_ep8_profile(self):
        from aiter.aot.flydsl import mega_moe

        jobs = mega_moe.production_jobs()
        ep8 = [
            job
            for job in jobs
            if job["model_dim"] == 5120
            and job["world_size"] == 8
            and job["topk"] == 6
            and job["experts_per_rank"] == 48
        ]
        self.assertEqual(
            sorted((job["quant"], job["mtpr"]) for job in ep8),
            sorted(
                (quant, mtpr)
                for quant in ("a8w4", "a4w4")
                for mtpr in (128, 8192, 16384, 32768)
            ),
        )
        for job in ep8:
            self.assertEqual(
                (job["experts_per_rank"], job["inter_dim"], job["topk"]),
                (48, 2304, 6),
            )
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import LARGE_M_MTPRS

        # Both quants build the large-input kernel at the prefill MTPRs.
        for quant in ("a8w4", "a4w4"):
            self.assertEqual(
                {
                    job["mtpr"]
                    for job in ep8
                    if job["quant"] == quant and job["mtpr"] in LARGE_M_MTPRS
                },
                {8192, 16384, 32768},
            )

    def test_muse_spark_profile(self):
        """Muse Spark as vLLM builds its MoE layers: A4W4 with the zero-centered post-GEMM2
        RMSNorm on the staged MoE's separated gate/up W1, at every large-input capacity of EP8
        and EP4, and MegaMoEV2 built with them. No other profile takes the norm or separated W1.
        """
        from aiter.aot.flydsl import mega_moe
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import (
            LARGE_M_MTPRS,
            MUSE_SPARK_EP4_LAYOUT,
            MUSE_SPARK_EP8_LAYOUT,
        )

        jobs = mega_moe.production_jobs()
        muse = [job for job in jobs if job["post_gemm2_rmsnorm"]]
        layouts = (MUSE_SPARK_EP8_LAYOUT, MUSE_SPARK_EP4_LAYOUT)
        self.assertEqual(
            sorted(
                (job["world_size"], job["experts_per_rank"], job["mtpr"])
                for job in muse
            ),
            sorted((*layout[:2], mtpr) for layout in layouts for mtpr in LARGE_M_MTPRS),
        )
        self.assertEqual(len({job["kernel_name"] for job in muse}), len(muse))
        for job in muse:
            self.assertIn(
                (
                    job["world_size"],
                    job["experts_per_rank"],
                    job["model_dim"],
                    job["inter_dim"],
                ),
                layouts,
            )
            self.assertEqual(
                (job["topk"], job["quant"], job["swiglu_limit"], job["act"]),
                (8, "a4w4", 0.0, "silu"),
            )
            kwargs = mega_moe._moe_kwargs(job)
            self.assertEqual(
                (
                    kwargs["post_gemm2_rmsnorm"],
                    kwargs["post_gemm2_rms_zero_centered"],
                    kwargs["w1_gate_up"],
                    kwargs["experts"],
                    kwargs["max_tok_per_rank"],
                ),
                (True, True, "separated", 256, job["mtpr"]),
            )
        self.assertTrue(
            all(
                job["w1_gate_up"] == "interleaved"
                for job in jobs
                if not job["post_gemm2_rmsnorm"]
            )
        )
        self.assertFalse(
            any(
                job["post_gemm2_rmsnorm"]
                for job in mega_moe.production_jobs(quants=("a8w4",))
            )
        )
