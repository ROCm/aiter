# SPDX-License-Identifier: MIT
"""bench_mega_moe.py with the naive expert compute (naive_mega_moe.NaiveMegaMoE).

Everything but the expert compute is bench_mega_moe's own: weights, tokens,
per-layer routing, the fp32 reference (MEGA-CHECK), the N-layer CUDA graph and
its timing, and the summary table, so per_layer_us lines up with its runs.
Only the separated recipe exists here (mori dispatch + mori combine):

    AITER_MEGA_PLAN_PREFETCH=0 HIP_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone \
      --nproc_per_node=4 cguo/bench_naive_mega_moe.py -q a4w4_mxfp4 -e 384 -k 6 \
      -hd 5120 -id 2304 --fused_shared_experts 1 --layers 8 --stage1_fused false \
      --stage2_fused false --dispatch_wire fp4 --profile_table 0 --acc_verify 0 \
      --warmup 3 --iters 20 -tpr 256

Run it from a directory without an ``aiter/`` subdirectory (not the repo's parent
or /tmp), which would shadow the package.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "op_tests", "multigpu_tests"))
sys.path.insert(0, _HERE)

import bench_mega_moe as bmm
from naive_mega_moe import NaiveMegaMoE, naive_expert_weights, naive_tiles


class NaiveDeviceMoEPipeline(bmm.DeviceMoEPipeline):
    """bench_mega_moe's pipeline, built with NaiveMegaMoE and the naive weight
    layouts instead of MegaMoEGfx1250 and production's."""

    def setup(self, x0):
        if self.stage1_fused or self.stage2_fused:
            raise ValueError(
                "the naive MegaMoE runs mori dispatch + mori combine only: "
                "pass --stage1_fused false --stage2_fused false"
            )
        import aiter.ops.flydsl.kernels.mega_moe_gfx1250 as mega

        # setup() imports MegaMoEGfx1250 from the package and calls shuffle_group
        # from bench_mega_moe, both at call time.
        saved = mega.MegaMoEGfx1250, bmm.shuffle_group
        mega.MegaMoEGfx1250 = NaiveMegaMoE
        bmm.shuffle_group = lambda q1, s1, q2, s2, spec, n: naive_expert_weights(
            q1, s1, q2, s2
        )
        try:
            super().setup(x0)
        finally:
            mega.MegaMoEGfx1250, bmm.shuffle_group = saved
        if self.dist_ctx.rank == 0:
            geo = self.mega.geometry
            recv = self.mega._config.max_recv
            t1, t2 = naive_tiles(
                recv, geo.experts_per_rank, geo.model_dim, geo.inter_dim
            )
            print(
                f"# naive experts: recv rows {recv}, gemm1 {t1}, gemm2 {t2}",
                flush=True,
            )


if __name__ == "__main__":
    bmm.DeviceMoEPipeline = NaiveDeviceMoEPipeline
    bmm.main()
