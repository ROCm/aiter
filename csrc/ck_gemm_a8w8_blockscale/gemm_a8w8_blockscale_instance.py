# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices,Inc. All rights reserved.
import os
import sys
from dataclasses import dataclass

this_dir = os.path.dirname(os.path.abspath(__file__))
AITER_CORE_DIR = os.path.abspath(f"{this_dir}/../../../")
if os.path.exists(os.path.join(AITER_CORE_DIR, "aiter_meta")):
    AITER_CORE_DIR = os.path.join(AITER_CORE_DIR, "aiter/jit/utils")  # pip install mode
else:
    AITER_CORE_DIR = os.path.abspath(
        f"{this_dir}/../../aiter/jit/utils"
    )  # develop mode
sys.path.insert(0, AITER_CORE_DIR)

from chip_info import get_gfx


@dataclass
class KernelInstance:
    BLOCK_SIZE: int
    ScaleBlockM: int
    ScaleBlockN: int
    ScaleBlockK: int
    MPerBLOCK: int
    NPerBLOCK: int
    KPerBLOCK: int
    AK1: int
    BK1: int
    MPerXDL: int
    NPerXDL: int
    WAVE_MAP_M: int
    WAVE_MAP_N: int
    ABLOCK_TRANSFER: list[int]
    BBLOCK_TRANSFER: list[int]
    CSHUFFLE_MX_PER_WAVE_PERSHUFFLE: int
    CSHUFFLE_NX_PER_WAVE_PERSHUFFLE: int
    CBLOCK_TRANSFER: list[int]
    CBLOCK_SPV: list[int]
    PIPELINE_Sched: str
    PIPELINE_VERSION: int

    @property
    def name(self) -> str:
        """
        Generate a unique name for the kernel instance based on its parameters.
        """

        return ("_").join(
            [
                "a8w8_blockscale",
                ("x").join(
                    str(x)
                    for x in [self.ScaleBlockM, self.ScaleBlockN, self.ScaleBlockK]
                ),
                ("x").join(
                    str(x)
                    for x in [
                        self.BLOCK_SIZE,
                        self.MPerBLOCK,
                        self.NPerBLOCK,
                        self.KPerBLOCK,
                    ]
                ),
                ("x").join(str(x) for x in [self.AK1, self.BK1]),
                ("x").join(str(x) for x in [self.MPerXDL, self.NPerXDL]),
                ("x").join(str(x) for x in [self.WAVE_MAP_M, self.WAVE_MAP_N]),
                ("x").join(str(x) for x in self.ABLOCK_TRANSFER),
                ("x").join(str(x) for x in self.BBLOCK_TRANSFER),
                ("x").join(str(x) for x in self.CBLOCK_TRANSFER),
                ("x").join(str(x) for x in self.CBLOCK_SPV),
                ("x").join(
                    str(x)
                    for x in [
                        self.CSHUFFLE_MX_PER_WAVE_PERSHUFFLE,
                        self.CSHUFFLE_NX_PER_WAVE_PERSHUFFLE,
                    ]
                ),
                self.PIPELINE_Sched.lower(),
                f"v{self.PIPELINE_VERSION}",
            ]
        )


@dataclass
class SliceKInstance:
    """gfx950 small-M kernel (gemm_a8w8_blockscale_slicek.cuh): one
    (16 * MRep) x (16 * NRep) output tile per workgroup, K split over its
    NWaves waves and reduced in LDS in wave order. KSplit = 2 adds a second
    workgroup per tile; each rounds its half to BF16 and adds it atomically into
    a zeroed output, which is order-independent (FP16 output runs KSplit = 1).
    Both are deterministic, so these kernels take no splitK."""

    MRep: int
    NRep: int
    NWaves: int
    Unroll: int
    KSplit: int

    supports_splitk = False

    @property
    def BLOCK_SIZE(self) -> int:
        return 64 * self.NWaves

    @property
    def MPerBLOCK(self) -> int:
        return 16 * self.MRep

    @property
    def NPerBLOCK(self) -> int:
        return 16 * self.NRep

    @property
    def KPerBLOCK(self) -> int:
        return 128

    @property
    def name(self) -> str:
        return "_".join(
            [
                "a8w8_blockscale_slicek",
                f"{self.MPerBLOCK}x{self.NPerBLOCK}x128",
                f"{self.NWaves}w",
                f"u{self.Unroll}",
                f"ks{self.KSplit}",
            ]
        )


# fmt: off
# Candidate and default kernel instances for tile gemm a8w8 blockscale
# These instances are used for generating the kernel code and tuning.
candidate_kernels_dict = {
    ################| Block| Scale| Scale| Scale|  MPer|  NPer|  KPer| AK1| BK1|MPer| NPer| MXdl| NXdl|  ABlockTransfer|  BBlockTransfer|    CShuffle|    CShuffle|     CBlockTransferClusterLengths|  CBlockTransfer|  Block-wiseGemm|     Block-wiseGemm|
    ################|  Size| Block| Block| Block| Block| Block| Block|    |    | XDL|  XDL|  Per|  Per|   ThreadCluster|   ThreadCluster| MXdlPerWave| NXdlPerWave| _MBlock_MXdlPerWave_MWaveMPerXdl| ScalarPerVector|    Pipeline    |           Pipeline|
    ################|      |     M|     N|     K|      |      |      |    |    |    |     | Wave| Wave| Lengths_K0_M_K1| Lengths_K0_N_K1|  PerShuffle|  PerShuffle| _NBlock_NXdlPerWave_NWaveNPerXdl|   _NWaveNPerXdl|    Scheduler   |           Verision|
    ################|      |      |      |      |      |      |      |    |    |    |     |     |     |                |                |            |            |                                 |                |                |                   |
    # Compute friendly
    0:   KernelInstance(256,     1,   128,   128,   128,   128,   128,  16,  16,  32,   32,    2,    2,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  3,),
    1:   KernelInstance(256,     1,   128,   128,   128,    64,   128,  16,  16,  32,   32,    2,    1,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  3,),
    2:   KernelInstance(256,     1,   128,   128,    64,   128,   128,  16,  16,  32,   32,    1,    2,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  3,),
    3:   KernelInstance(256,     1,   128,   128,    64,    64,   128,  16,  16,  32,   32,    1,    1,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  3,),
    # Memory friendly
    4:   KernelInstance(256,     1,   128,   128,    16,   256,   128,   8,  16,  16,   16,    1,    4,     [16, 16, 1],     [ 8, 32, 1],           1,           2,                   [1, 16, 1, 16],             [8],     "Intrawave",                  1,),
    5:   KernelInstance(256,     1,   128,   128,    16,   128,   128,   8,  16,  16,   16,    1,    2,     [16, 16, 1],     [ 8, 32, 1],           1,           2,                   [1, 16, 1, 16],             [8],     "Intrawave",                  1,),
    6:   KernelInstance(256,     1,   128,   128,    16,    64,   128,   8,  16,  16,   16,    1,    1,     [16, 16, 1],     [ 8, 32, 1],           1,           1,                   [1, 16, 1, 16],             [4],     "Intrawave",                  1,),
    7:   KernelInstance(256,     1,   128,   128,    16,   128,   256,  16,  16,  16,   16,    1,    2,     [16, 16, 1],     [16, 16, 1],           1,           2,                   [1, 16, 1, 16],             [8],     "Intrawave",                  1,),
    8:   KernelInstance(256,     1,   128,   128,    16,    64,   256,  16,  16,  16,   16,    1,    1,     [16, 16, 1],     [16, 16, 1],           1,           1,                   [1, 16, 1, 16],             [4],     "Intrawave",                  1,),
    9:   KernelInstance(256,     1,   128,   128,    32,   256,   128,  16,  16,  32,   32,    1,    2,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    10:  KernelInstance(256,     1,   128,   128,    32,   128,   128,  16,  16,  32,   32,    1,    1,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    11:  KernelInstance(256,     1,   128,   128,    32,    64,   128,  16,  16,  16,   16,    2,    1,     [ 8, 32, 1],     [ 8, 32, 1],           2,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    12:  KernelInstance(256,     1,   128,   128,    32,   128,   256,  16,  16,  32,   32,    1,    1,     [16, 16, 1],     [16, 16, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    13:  KernelInstance(256,     1,   128,   128,    32,    64,   256,  16,  16,  16,   16,    2,    1,     [16, 16, 1],     [16, 16, 1],           2,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    14:  KernelInstance(256,     1,   128,   128,    64,   256,   128,  16,  16,  32,   32,    2,    2,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    15:  KernelInstance(256,     1,   128,   128,    64,   128,   128,  16,  16,  32,   32,    2,    1,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    16:  KernelInstance(256,     1,   128,   128,    64,    64,   128,  16,  16,  32,   32,    1,    1,     [ 8, 32, 1],     [ 8, 32, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    17:  KernelInstance(256,     1,   128,   128,    64,   128,   256,  16,  16,  32,   32,    2,    1,     [16, 16, 1],     [16, 16, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
    18:  KernelInstance(256,     1,   128,   128,    64,    64,   256,  16,  16,  32,   32,    1,    1,     [16, 16, 1],     [16, 16, 1],           1,           1,                   [1, 32, 1,  8],             [8],     "Intrawave",                  1,),
}


default_kernels_dict = {
    ################| Block| Scale| Scale| Scale|  MPer|  NPer|  KPer| AK1| BK1|MPer| NPer| MXdl| NXdl|  ABlockTransfer|  BBlockTransfer|    CShuffle|    CShuffle|     CBlockTransferClusterLengths|  CBlockTransfer|  Block-wiseGemm|     Block-wiseGemm|
    ################|  Size| Block| Block| Block| Block| Block| Block|    |    | XDL|  XDL|  Per|  Per|   ThreadCluster|   ThreadCluster| MXdlPerWave| NXdlPerWave| _MBlock_MXdlPerWave_MWaveMPerXdl| ScalarPerVector|    Pipeline    |           Pipeline|
    ################|      |     M|     N|     K|      |      |      |    |    |    |     | Wave| Wave| Lengths_K0_M_K1| Lengths_K0_N_K1|  PerShuffle|  PerShuffle| _NBlock_NXdlPerWave_NWaveNPerXdl|   _NWaveNPerXdl|    Scheduler   |           Verision|
    ################|      |      |      |      |      |      |      |    |    |    |     |     |     |                |                |            |            |                                 |                |                |                   |
    # Compute friendly
    (-1):KernelInstance(256,     1,   128,   128,    16,   128,   256,  16,  16,  16,   16,    1,    2,     [16, 16, 1],     [16, 16, 1],           1,           2,                   [1, 16, 1, 16],             [8],     "Intrawave",                  1,),
}
# fmt: on


# fmt: off
# gfx950-only slice-K kernels. The tuned CSVs store these kernel IDs, so they
# are fixed. Only the variants the tuned CSVs use are listed, to keep the tune
# build small.
slicek_kernels_dict = {
    #                  | MRep | NRep | NWaves | Unroll | KSplit |
    19: SliceKInstance(    1,     1,      8,       2,       1  ),
    20: SliceKInstance(    1,     1,     16,       2,       1  ),
    21: SliceKInstance(    1,     1,     16,       4,       1  ),
    22: SliceKInstance(    1,     1,     16,       4,       2  ),
    23: SliceKInstance(    1,     2,      8,       2,       1  ),
    24: SliceKInstance(    1,     2,     16,       2,       1  ),
    25: SliceKInstance(    1,     4,     16,       2,       1  ),
    26: SliceKInstance(    2,     2,     16,       2,       1  ),
}
# fmt: on
assert not candidate_kernels_dict.keys() & slicek_kernels_dict.keys()

if get_gfx() == "gfx950":
    candidate_kernels_dict.update(slicek_kernels_dict)

# Name-keyed reverse lookup so codegen can filter the tuned CSV by kernelName,
# matching what the C++ runtime dispatcher uses.  This guards against a
# (kernelId, kernelName) desync in the CSV silently producing a .so that
# TORCH_CHECK(false, ...) at runtime for the offending shape.
candidate_kernels_by_name = {
    v.name: v
    for v in list(candidate_kernels_dict.values()) + list(slicek_kernels_dict.values())
}
