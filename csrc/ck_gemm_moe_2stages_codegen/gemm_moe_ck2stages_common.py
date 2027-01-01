# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import copy
import os
import sys
from dataclasses import dataclass, replace

this_dir = os.path.dirname(os.path.abspath(__file__))
AITER_CORE_DIR = os.path.abspath(f"{this_dir}/../../../")
if os.path.exists(os.path.join(AITER_CORE_DIR, "aiter_meta")):
    AITER_CORE_DIR = os.path.join(AITER_CORE_DIR, "aiter/jit/utils")  # pip install mode
else:
    AITER_CORE_DIR = os.path.abspath(
        f"{this_dir}/../../aiter/jit/utils"
    )  # develop mode
sys.path.insert(0, AITER_CORE_DIR)

from chip_info import add_runtime_arch_variant, get_gfx, get_gfx_list, get_gfx_runtime

# CK stage1 activation op values. swiglu (OAI swiglu_oai) maps to CK act value 3;
# gelutanh (gelu_tanh_and_mul) maps to CK act value 4; value 2 is intentionally
# skipped (reserved for a future activation variant).
ACT_OP_MAP = {"gelu": 0, "silu": 1, "swiglu": 3, "gelutanh": 4, "relu2": 5}
ACT_OP_NAME = {v: k for k, v in ACT_OP_MAP.items()}


@dataclass
class kernelInstanceGEMM1:
    BLOCK_SIZE: int
    MPerBlock: int
    NPerBlock: int
    KPerBlock: int
    MWaves: int
    NWaves: int
    GemmPipelineVersion: int
    Nswizzle: bool = False
    MulRoutedWeight: bool = False
    ActOP: int = 0
    CDEElementOp: str = "TypeCast"
    QuantType: int = 1
    # Pad N and K in CK, so the instance is defined for shapes that no tile divides.
    PadK: bool = False
    # Read FP8 weights preshuffled in 8-element K vectors. This needs PadK.
    KVec8: bool = False
    stage: int = 1
    Adtype: str = ""
    Bdtype: str = ""
    Cdtype: str = ""

    @property
    def name(self) -> str:
        return ("_").join(
            [
                f"moe_ck2stages_gemm{self.stage}",
                ("x").join(
                    str(x)
                    for x in [
                        self.BLOCK_SIZE,
                        self.MPerBlock,
                        self.NPerBlock,
                        self.KPerBlock,
                    ]
                ),
                ("x").join(str(x) for x in [self.MWaves, self.NWaves]),
                self.CDEElementOp,
                f"v{self.GemmPipelineVersion}",
                "Nswizzle" + str(int(self.Nswizzle)),
                "Quant" + str(self.QuantType),
                "MulRoutedWeight" + str(int(self.MulRoutedWeight)),
                ACT_OP_NAME[self.ActOP],
                self.Adtype.upper(),
                self.Bdtype.upper(),
                self.Cdtype.upper(),
            ]
            # Only padded instances get a suffix, so existing kernel names and the
            # tuned CSV rows that use them stay the same.
            + (["PadK"] if self.PadK else [])
            + (["KVec8"] if self.KVec8 else [])
        )


@dataclass
class kernelInstanceGEMM2:
    BLOCK_SIZE: int
    MPerBlock: int
    NPerBlock: int
    KPerBlock: int
    MWaves: int
    NWaves: int
    GemmPipelineVersion: int
    Nswizzle: bool = False
    MulRoutedWeight: bool = True
    CDEElementOp: str = "TypeCast"
    QuantType: int = 1
    # Pad N and K in CK, so the instance is defined for shapes that no tile divides.
    PadK: bool = False
    # Read FP8 weights preshuffled in 8-element K vectors. This needs PadK.
    KVec8: bool = False
    stage: int = 2

    @property
    def name(self) -> str:
        return ("_").join(
            [
                f"moe_ck2stages_gemm{self.stage}",
                ("x").join(
                    str(x)
                    for x in [
                        self.BLOCK_SIZE,
                        self.MPerBlock,
                        self.NPerBlock,
                        self.KPerBlock,
                    ]
                ),
                ("x").join(str(x) for x in [self.MWaves, self.NWaves]),
                self.CDEElementOp,
                f"v{self.GemmPipelineVersion}",
                "Nswizzle" + str(int(self.Nswizzle)),
                "Quant" + str(self.QuantType),
                "MulRoutedWeight" + str(int(self.MulRoutedWeight)),
                self.Adtype.upper(),
                self.Bdtype.upper(),
                self.Cdtype.upper(),
            ]
            # Only padded instances get a suffix, so existing kernel names and the
            # tuned CSV rows that use them stay the same.
            + (["PadK"] if self.PadK else [])
            + (["KVec8"] if self.KVec8 else [])
        )


# fmt: off
# gemm1 out&AB:bf16/fp16
a16w16_gemm1_kernels_list_gfx950= {
#   id: kernel:             BLOCK_SIZE| MPerBLOCK| NPerBLOCK| KPerBLOCK| MWaves| NWaves|GemmPipelineVersion
     0: kernelInstanceGEMM1(       256,        32,        64,       128,     1,       4,        1,),
     1: kernelInstanceGEMM1(       256,        32,        64,        64,     1,       4,        1,),
     2: kernelInstanceGEMM1(       256,        64,        64,       128,     1,       4,        1,),
     3: kernelInstanceGEMM1(       256,        64,        64,        64,     1,       4,        1,),
     4: kernelInstanceGEMM1(       256,       128,        64,        64,     1,       4,        1,),

    #  5: kernelInstanceGEMM1(       256,        64,        64,       128,     1,       4,        3,),
    #  6: kernelInstanceGEMM1(       256,        64,        64,        64,     1,       4,        3,),
#      7: kernelInstanceGEMM1(       256,       128,        64,       128,     1,       4,        3,),
#      8: kernelInstanceGEMM1(       256,       128,        64,        64,     1,       4,        3,),
     9: kernelInstanceGEMM1(       256,       128,       128,        64,     1,       4,        3,),
    10: kernelInstanceGEMM1(       256,       256,       128,        64,     1,       4,        3,),
    11: kernelInstanceGEMM1(       256,       256,        64,        64,     1,       4,        1,),
}

# Padded copies of these instances define the shapes that no tile divides.
# The heuristic dispatch picks them only for those shapes, because padding adds bounds checks.
a16w16_gemm1_kernels_list_gfx950.update(
    {
        key + 100: replace(kernel, PadK=True)
        for key, kernel in a16w16_gemm1_kernels_list_gfx950.items()
        if key in (1, 3, 4, 9, 10, 11)
    }
)


a16w16_gemm1_kernels_list= {
#   id: kernel:             BLOCK_SIZE| MPerBLOCK| NPerBLOCK| KPerBLOCK| MWaves| NWaves|GemmPipelineVersion
     0: kernelInstanceGEMM1(       256,        32,        64,       128,     1,       4,        1,),
     1: kernelInstanceGEMM1(       256,        32,        64,        64,     1,       4,        1,),
     2: kernelInstanceGEMM1(       256,        64,        64,       128,     1,       4,        1,),
     3: kernelInstanceGEMM1(       256,        64,        64,        64,     1,       4,        1,),
     4: kernelInstanceGEMM1(       256,       128,        64,        64,     1,       4,        1,),

     5: kernelInstanceGEMM1(       256,        64,       128,       128,     1,       4,        3,),
     6: kernelInstanceGEMM1(       256,        64,       128,        64,     1,       4,        3,),
     7: kernelInstanceGEMM1(       256,       128,       128,       128,     1,       4,        3,),
     8: kernelInstanceGEMM1(       256,       128,       128,        64,     1,       4,        3,),
     9: kernelInstanceGEMM1(       256,       256,       128,        64,     1,       4,        3,),
    10: kernelInstanceGEMM1(       256,       256,        64,        64,     1,       4,        1,),
}
# gemm1 out:bf16/fp16 AB:fp8/i8
a8w8_gemm1_kernels_list_gfx950= {
     0: kernelInstanceGEMM1(       256,       32,         64,       256,     1,       4,        1,),
     1: kernelInstanceGEMM1(       256,       32,         64,       128,     1,       4,        1,),
     2: kernelInstanceGEMM1(       256,       64,         64,       256,     1,       4,        1,),
     3: kernelInstanceGEMM1(       256,       64,         64,       128,     1,       4,        1,),
     4: kernelInstanceGEMM1(       256,      128,         64,       128,     1,       4,        1,),

    #  5: kernelInstanceGEMM1(       256,        64,        64,       256,     1,       4,        3,),
    #  6: kernelInstanceGEMM1(       256,        64,        64,       128,     1,       4,        3,),
    #  7: kernelInstanceGEMM1(       256,       128,        64,       256,     1,       4,        3,),
    #  8: kernelInstanceGEMM1(       256,       128,        64,       128,     1,       4,        3,),
     9: kernelInstanceGEMM1(       256,       128,       128,       128,     1,       4,        3,),
    10: kernelInstanceGEMM1(       256,       256,       128,       128,     1,       4,        3,),
    11: kernelInstanceGEMM1(       256,       256,        64,       128,     1,       4,        1,),
    # NPerBlock 32 is for an inter_dim that is not a multiple of 64.
    21: kernelInstanceGEMM1(       128,        32,        32,       128,     2,       1,        1,),
    22: kernelInstanceGEMM1(       128,        64,        32,       128,     2,       1,        1,),
    23: kernelInstanceGEMM1(       128,       128,        32,       128,     2,       1,        1,),
    24: kernelInstanceGEMM1(       128,       256,        32,       128,     2,       1,        1,),
    # NPerBlock 16 is for an inter_dim that is not a multiple of 32.
    31: kernelInstanceGEMM1(        64,        32,        16,       128,     1,       1,        1,),
    32: kernelInstanceGEMM1(        64,        64,        16,       128,     1,       1,        1,),
    33: kernelInstanceGEMM1(        64,       128,        16,       128,     1,       1,        1,),
    34: kernelInstanceGEMM1(        64,       256,        16,       128,     1,       1,        1,),
}

# Padded copies of these instances define the shapes that no tile divides.
# The heuristic dispatch picks them only for those shapes, because padding adds bounds checks.
a8w8_gemm1_kernels_list_gfx950.update(
    {
        key + 100: replace(kernel, PadK=True)
        for key, kernel in a8w8_gemm1_kernels_list_gfx950.items()
        if key in (1, 3, 4, 9, 10, 11, 21, 22, 23, 24, 31, 32, 33, 34)
    }
)


a8w8_gemm1_kernels_list= {
    12: kernelInstanceGEMM1(       128,       16,         64,       128,     1,       2,        1,),
    11: kernelInstanceGEMM1(       256,       16,        128,       256,     1,       4,        1,),
     0: kernelInstanceGEMM1(       256,       32,         64,       256,     1,       4,        1,),
     1: kernelInstanceGEMM1(       256,       32,         64,       128,     1,       4,        1,),
     2: kernelInstanceGEMM1(       256,       64,         64,       256,     1,       4,        1,),
     3: kernelInstanceGEMM1(       256,       64,         64,       128,     1,       4,        1,),
     4: kernelInstanceGEMM1(       256,      128,         64,       128,     1,       4,        1,),
    10: kernelInstanceGEMM1(       256,      256,         64,       128,     1,       4,        1,),

     5: kernelInstanceGEMM1(       256,        64,       128,       256,     1,       4,        3,),
     6: kernelInstanceGEMM1(       256,        64,       128,       128,     1,       4,        3,),
     7: kernelInstanceGEMM1(       256,       128,       128,       256,     1,       4,        3,),
     8: kernelInstanceGEMM1(       256,       128,       128,       128,     1,       4,        3,),
     9: kernelInstanceGEMM1(       256,       256,       128,       128,     1,       4,        3,),
    13: kernelInstanceGEMM1(       256,        16,        64,       256,     1,       4,        1,),
    # KPerBlock 64 is for a model_dim that is not a multiple of 128.
    14: kernelInstanceGEMM1(        64,        16,        64,        64,     1,       1,        1,),
    15: kernelInstanceGEMM1(       128,        32,        64,        64,     1,       2,        1,),
    16: kernelInstanceGEMM1(       256,        64,        64,        64,     1,       4,        1,),
    17: kernelInstanceGEMM1(       256,       128,        64,        64,     1,       4,        1,),
    18: kernelInstanceGEMM1(       256,       256,        64,        64,     1,       4,        1,),
    # NPerBlock 32 is for an inter_dim that is not a multiple of 64.
    20: kernelInstanceGEMM1(        64,        16,        32,        64,     1,       1,        1,),
    21: kernelInstanceGEMM1(       128,        32,        32,        64,     2,       1,        1,),
    22: kernelInstanceGEMM1(       128,        64,        32,        64,     2,       1,        1,),
    # NPerBlock 16 is for an inter_dim that is not a multiple of 32.
    25: kernelInstanceGEMM1(        64,        16,        16,        64,     1,       1,        1,),
    26: kernelInstanceGEMM1(        64,        32,        16,        64,     1,       1,        1,),
    27: kernelInstanceGEMM1(        64,        64,        16,        64,     1,       1,        1,),
}

# Padded copies define an inter_dim that is not a multiple of 16, or that the 64-wide
# tiles of block_m 128 and 256 do not divide.
a8w8_gemm1_kernels_list.update(
    {
        key + 100: replace(kernel, PadK=True)
        for key, kernel in a8w8_gemm1_kernels_list.items()
        if key in (4, 10, 17, 18, 25, 26, 27)
    }
)
# gemm1 blockscale out:bf16/fp16 AB:fp8/i8
a8w8_gemm1_blockscale_kernels_list= {
     0: kernelInstanceGEMM1(       256,       16,        128,       256,     1,       4,        1,),
     1: kernelInstanceGEMM1(       128,       16,        128,       128,     1,       2,        1,),
     2: kernelInstanceGEMM1(       256,       32,        128,       128,     1,       4,        1,),
     3: kernelInstanceGEMM1(       256,       64,        128,       128,     1,       4,        3,),
    # 4: kernelInstanceGEMM1(       256,      128,        128,       128,     1,       4,        3,),
     5: kernelInstanceGEMM1(       256,       64,        128,       128,     1,       4,        1,),
    # 6: kernelInstanceGEMM1(       256,      128,        128,       128,     1,       4,        1,),
}

# gemm1 out:bf16/fp16 A:fp8 B:win4
a8w4_gemm1_kernels_list= {
     0: kernelInstanceGEMM1(       256,       32,         64,       128,     1,       4,        1,),
     1: kernelInstanceGEMM1(       256,       64,         64,       128,     1,       4,        1,),
     2: kernelInstanceGEMM1(       256,      128,         64,       128,     1,       4,        1,),
     3: kernelInstanceGEMM1(       256,      256,         64,       128,     1,       4,        1,),
    #  3: kernelInstanceGEMM1(       256,       64,        128,       128,     1,       4,        3,),
    #  4: kernelInstanceGEMM1(       256,      128,        128,       128,     1,       4,        3,),
    #  5: kernelInstanceGEMM1(       256,      256,        128,       128,     1,       4,        3,),
}

# gemm1 out:bf16/fp16 A:mxfp4 B:mxfp4
a4w4_gemm1_kernels_list= {
     0: kernelInstanceGEMM1(       256,       32,          128,       128,     1,       4,        3,),
     1: kernelInstanceGEMM1(       256,       64,          128,       128,     1,       4,        3,),
     2: kernelInstanceGEMM1(       256,      128,          128,       128,     1,       4,        3,),
     4: kernelInstanceGEMM1(        64,       32,           32,       128,     1,       1,        3,),
    #  3: kernelInstanceGEMM1(       256,      256,         128,       128,     2,       2,        3,),
}

# bns gemm1 out:bf16/fp16 A:mxfp4 B:mxfp4
a4w4_bns_gemm1_kernels_list= {
     0: kernelInstanceGEMM1(       256,       32,         128,       128,     1,       4,        3,),
     1: kernelInstanceGEMM1(       256,       64,          64,       128,     2,       2,        3,),
     2: kernelInstanceGEMM1(       256,      128,          64,       128,     2,       2,        3,),
}

gemm1_kernels_dict = {
    "a16w16_gfx950": a16w16_gemm1_kernels_list_gfx950,
    "a16w16": a16w16_gemm1_kernels_list,
    "a8w8_gfx950": a8w8_gemm1_kernels_list_gfx950,
    "a8w8": a8w8_gemm1_kernels_list,
    "a8w8blkscale": a8w8_gemm1_blockscale_kernels_list,
    "a8w4": a8w4_gemm1_kernels_list,
    "a4w4": a4w4_gemm1_kernels_list,
    "a4w4_bns": a4w4_bns_gemm1_kernels_list,
}


a16w16_gemm2_kernels_list_gfx950= {
#   id: kernel:             BLOCK_SIZE| MPerBLOCK| NPerBLOCK| KPerBLOCK| MWaves| NWaves|GemmPipelineVersion
# gemm2 out&AB:bf16/fp16
     0: kernelInstanceGEMM2(       256,        32,       128,       128,     1,       4,         1,),
     1: kernelInstanceGEMM2(       256,        64,       128,       128,     1,       4,         1,),
     2: kernelInstanceGEMM2(       256,       128,       128,        64,     1,       4,         1,),
     3: kernelInstanceGEMM2(       256,       256,       128,        64,     1,       4,         1,),
    #  4: kernelInstanceGEMM2(       256,        64,       128,       128,     1,       4,         3,),
     5: kernelInstanceGEMM2(       256,       128,       128,        64,     1,       4,         3,),
     6: kernelInstanceGEMM2(       256,       256,       128,        64,     1,       4,         3,),
     7: kernelInstanceGEMM2(       256,       128,        64,        64,     1,       4,         3,),
     8: kernelInstanceGEMM2(       256,       256,        64,        64,     1,       4,         3,),
     9: kernelInstanceGEMM2(       256,        32,        64,        64,     1,       4,         1,),
    10: kernelInstanceGEMM2(       256,        64,        64,        64,     1,       4,         1,),
    11: kernelInstanceGEMM2(       256,       128,        64,        64,     1,       4,         1,),
    12: kernelInstanceGEMM2(       256,        64,       128,        64,     1,       4,         1,),
}

a16w16_gemm2_kernels_list= {
#   id: kernel:             BLOCK_SIZE| MPerBLOCK| NPerBLOCK| KPerBLOCK| MWaves| NWaves|GemmPipelineVersion
# gemm2 out&AB:bf16/fp16
     0: kernelInstanceGEMM2(       256,        32,        64,       128,     1,       4,         1,),
     1: kernelInstanceGEMM2(       256,        64,        64,       128,     1,       4,         1,),
     2: kernelInstanceGEMM2(       256,       128,        64,        64,     1,       4,         1,),
     3: kernelInstanceGEMM2(       256,       256,        64,        64,     1,       4,         1,),
     4: kernelInstanceGEMM2(       256,        64,       128,       128,     1,       4,         3,),
     5: kernelInstanceGEMM2(       256,       128,       128,        64,     1,       4,         3,),
     6: kernelInstanceGEMM2(       256,       256,       128,        64,     1,       4,         3,),
     7: kernelInstanceGEMM2(       256,        32,        64,        64,     1,       4,         1,),
     8: kernelInstanceGEMM2(       256,        64,       128,        64,     1,       4,         3,),
     9: kernelInstanceGEMM2(       256,        64,        64,        64,     1,       4,         1,),
    10: kernelInstanceGEMM2(       256,       128,        64,        64,     1,       4,         3,),
    11: kernelInstanceGEMM2(       256,       256,        64,        64,     1,       4,         3,),
}

# gemm2 out:bf16/fp16 AB:fp8/i8
a8w8_gemm2_kernels_list_gfx950= {
     0: kernelInstanceGEMM2(       256,        32,       128,       256,     1,       4,         1,),
     1: kernelInstanceGEMM2(       256,        64,       128,       256,     1,       4,         1,),
     2: kernelInstanceGEMM2(       256,       128,       128,       128,     1,       4,         1,),
     3: kernelInstanceGEMM2(       256,       256,       128,       128,     1,       4,         1,),
    #  4: kernelInstanceGEMM2(       256,        64,       128,       256,     1,       4,         3,),
     5: kernelInstanceGEMM2(       256,       128,       128,       128,     1,       4,         3,),
     6: kernelInstanceGEMM2(       256,       256,       128,       128,     1,       4,         3,),
    # K=128 for the small row tiles. The gfx950 fp8 16x16 MFMA consumes 128
    # K elements, so inter_dim such as 384 cannot use the K=256 tiles above.
     7: kernelInstanceGEMM2(       256,        32,       128,       128,     1,       4,         1,),
     8: kernelInstanceGEMM2(       256,        64,       128,       128,     1,       4,         1,),
    # NPerBlock 64 is for a model_dim that is not a multiple of 128.
    20: kernelInstanceGEMM2(       256,        32,        64,       128,     1,       4,         1,),
    21: kernelInstanceGEMM2(       256,        64,        64,       128,     1,       4,         1,),
    22: kernelInstanceGEMM2(       256,       128,        64,       128,     1,       4,         3,),
    23: kernelInstanceGEMM2(       256,       256,        64,       128,     1,       4,         3,),
    # inter_dim=192 default instances with KPerBlock=64
    # disabled currently due to gfx950 fp8 mfma instruction used in CK not supporting these cases
    #  10: kernelInstanceGEMM2(       256,        32,        64,       64,     1,       4,         1,),
    #  11: kernelInstanceGEMM2(       256,        64,       128,       64,     1,       4,         3,),
    #  12: kernelInstanceGEMM2(       256,       128,       128,       64,     1,       4,         3,),
    #  13: kernelInstanceGEMM2(       256,       256,       128,       64,     1,       4,         3,),
}

# Padded copies of these instances define the shapes that no tile divides.
# The heuristic dispatch picks them only for those shapes, because padding adds bounds checks.
a8w8_gemm2_kernels_list_gfx950.update(
    {
        key + 100: replace(kernel, PadK=True)
        for key, kernel in a8w8_gemm2_kernels_list_gfx950.items()
        if key in (5, 6, 7, 8, 20, 21, 22, 23)
    }
)

# These instances are for an inter_dim that is a multiple of 8 but not of 16.
# They read weights preshuffled in 8-element K vectors.
a8w8_gemm2_kernels_list_gfx950.update(
    {
        141: kernelInstanceGEMM2(64, 32, 64, 32, 1, 1, 1, PadK=True, KVec8=True),
        142: kernelInstanceGEMM2(64, 64, 64, 32, 1, 1, 1, PadK=True, KVec8=True),
        143: kernelInstanceGEMM2(256, 128, 64, 32, 4, 1, 1, PadK=True, KVec8=True),
        144: kernelInstanceGEMM2(256, 256, 64, 32, 4, 1, 1, PadK=True, KVec8=True),
    }
)


a8w8_gemm2_kernels_list= {
    17: kernelInstanceGEMM2(       256,        16,       128,       256,     1,       4,         1,),
    18: kernelInstanceGEMM2(       128,        16,       128,       128,     1,       2,         1,),
     0: kernelInstanceGEMM2(       256,        32,        64,       256,     1,       4,         1,),
     1: kernelInstanceGEMM2(       256,        64,        64,       256,     1,       4,         1,),
     2: kernelInstanceGEMM2(       256,       128,        64,       128,     1,       4,         1,),
     3: kernelInstanceGEMM2(       256,       256,        64,       128,     1,       4,         1,),
     4: kernelInstanceGEMM2(       256,        64,       128,       256,     1,       4,         3,),
     5: kernelInstanceGEMM2(       256,       128,       128,       128,     1,       4,         3,),
     6: kernelInstanceGEMM2(       256,       256,       128,       128,     1,       4,         3,),
     7: kernelInstanceGEMM2(       256,        32,        64,       128,     1,       4,         1,),
     8: kernelInstanceGEMM2(       256,        64,       128,       128,     1,       4,         3,),
     # inter_dim=192 default instances with KPerBlock=64
     10: kernelInstanceGEMM2(       256,        32,        64,       64,     1,       4,         1,),
     11: kernelInstanceGEMM2(       256,        64,       128,       64,     1,       4,         3,),
     12: kernelInstanceGEMM2(       256,        64,        64,       64,     1,       4,         1,),
     13: kernelInstanceGEMM2(       256,       128,       128,       64,     1,       4,         3,),
     14: kernelInstanceGEMM2(       256,       128,        64,       64,     1,       4,         3,),
     15: kernelInstanceGEMM2(       256,       256,       128,       64,     1,       4,         3,),
     16: kernelInstanceGEMM2(       256,       256,        64,       64,     1,       4,         3,),
     19: kernelInstanceGEMM2(        64,        16,        64,       64,     1,       1,         1,),
}

# These instances are for an inter_dim that is a multiple of 8 but not of 16.
# They read weights preshuffled in 8-element K vectors.
a8w8_gemm2_kernels_list.update(
    {
        140: kernelInstanceGEMM2(64, 16, 64, 32, 1, 1, 1, PadK=True, KVec8=True),
        141: kernelInstanceGEMM2(64, 32, 64, 32, 1, 1, 1, PadK=True, KVec8=True),
        142: kernelInstanceGEMM2(64, 64, 64, 32, 1, 1, 1, PadK=True, KVec8=True),
        # KPerBlock 64 is faster for block_m 128 and 256.
        145: kernelInstanceGEMM2(256, 128, 64, 64, 1, 4, 3, PadK=True, KVec8=True),
        146: kernelInstanceGEMM2(256, 256, 64, 64, 1, 4, 3, PadK=True, KVec8=True),
    }
)

# Padded copies of the KPerBlock 64 instances define an inter_dim that is not a multiple of 64.
a8w8_gemm2_kernels_list.update(
    {
        key + 100: replace(kernel, PadK=True)
        for key, kernel in a8w8_gemm2_kernels_list.items()
        if key in (10, 12, 14, 16, 19)
    }
)

# gemm2 MXDLPerWave out:bf16/fp16 AB:fp8/i8
a8w8_gemm2_blockscale_kernels_list= {
     0: kernelInstanceGEMM2(       256,       16,        128,       256,     1,       4,        1,),
     1: kernelInstanceGEMM2(       128,       16,        128,       128,     1,       2,        1,),
     2: kernelInstanceGEMM2(       256,       32,        128,       128,     1,       4,        1,),
     3: kernelInstanceGEMM2(       256,       64,        128,       128,     1,       4,        3,),
    # 4: kernelInstanceGEMM2(       256,      128,        128,       128,     2,       2,        3,),
     5: kernelInstanceGEMM2(       256,       64,        128,       128,     1,       4,        1,),
    # 6: kernelInstanceGEMM2(       256,      128,        128,       128,     1,       4,        1,),
}

# gemm2 out:bf16/fp16 A:fp8 B:in4
a8w4_gemm2_kernels_list= {
     0: kernelInstanceGEMM2(       256,       32,        128,       128,     1,       4,         1,),
     1: kernelInstanceGEMM2(       256,       64,        128,       128,     1,       4,         1,),
     2: kernelInstanceGEMM2(       256,      128,        128,       128,     1,       4,         1,),
     3: kernelInstanceGEMM2(       256,      256,        128,       128,     1,       4,         1,),
    #  3: kernelInstanceGEMM2(       256,       64,        128,       128,     1,       4,         3,),
    #  4: kernelInstanceGEMM2(       256,      128,        128,       128,     1,       4,         3,),
    #  5: kernelInstanceGEMM2(       256,      256,        128,       128,     1,       4,         3,),
}
# gemm2 out:bf16/fp16 A:fp8 B:in4
a4w4_gemm2_kernels_list= {
     0: kernelInstanceGEMM2(       256,        32,        128,       128,     1,       4,         3,),
     1: kernelInstanceGEMM2(       256,        64,        128,       128,     1,       4,         3,),
     2: kernelInstanceGEMM2(       256,       128,        128,       128,     1,       4,         3,),
     4: kernelInstanceGEMM2(        64,        32,         32,       128,     1,       1,         1,),
     5: kernelInstanceGEMM2(        64,        64,         128,       128,     1,       1,         3,),
     6: kernelInstanceGEMM2(        64,       128,        128,       128,     1,       1,         3,),
    #  7: kernelInstanceGEMM2(      256,       256,         64,       128,     2,       2,         3,),
}
# gemm2 out:bf16/fp16 A:fp8 B:in4
a4w4_bns_gemm2_kernels_list= {
     0: kernelInstanceGEMM2(       64,        32,         32,       128,     1,       1,         1,),
     1: kernelInstanceGEMM2(       64,        64,         64,       128,     1,       1,         1,),
     2: kernelInstanceGEMM2(       64,       128,        128,       128,     1,       1,         1,),
     4: kernelInstanceGEMM2(      256,        32,        128,       128,     1,       4,         3,),
     5: kernelInstanceGEMM2(      256,        64,         64,       128,     2,       2,         3,),
     6: kernelInstanceGEMM2(      256,       128,         64,       128,     2,       2,         3,),
}

# fmt: on
gemm2_kernels_dict = {
    "a16w16_gfx950": a16w16_gemm2_kernels_list_gfx950,
    "a16w16": a16w16_gemm2_kernels_list,
    "a8w8_gfx950": a8w8_gemm2_kernels_list_gfx950,
    "a8w8": a8w8_gemm2_kernels_list,
    "a8w8blkscale": a8w8_gemm2_blockscale_kernels_list,
    "a8w4": a8w4_gemm2_kernels_list,
    "a4w4": a4w4_gemm2_kernels_list,
    "a4w4_bns": a4w4_bns_gemm2_kernels_list,
}


bit8_list = ["F8", "I8", "f8", "i8"]
bit16_list = ["B16", "F16", "b16", "f16"]
bit4_list = ["I4", "i4", "FP4X2", "fp4x2"]
QuantType_list = [3, 4]


def get_kernels_tag(
    Adtype: str,
    Bdtype: str,
    QuantType: str,
    preshuffle: bool = False,
    arch: str | None = None,
) -> str | None:
    """The instance table for a data type combination, or None if CK has none."""
    # arch overrides get_gfx(), which is only the last GPU_ARCHS entry.
    if arch is None:
        arch = get_gfx()
    if (
        Adtype in bit16_list
        and Bdtype in bit16_list
        and Adtype == Adtype  # noqa: PLR0124
    ):
        if arch == "gfx950":
            tag = "a16w16_gfx950"
        else:
            tag = "a16w16"
    elif (
        Adtype in bit8_list
        and Bdtype in bit8_list
        and Adtype == Adtype  # noqa: PLR0124
        and QuantType in QuantType_list
    ):
        tag = "a8w8blkscale"
    elif (
        Adtype in bit8_list
        and Bdtype in bit8_list
        and Adtype == Adtype  # noqa: PLR0124
    ):
        if arch == "gfx950":
            tag = "a8w8_gfx950"
        else:
            tag = "a8w8"
    elif (
        Adtype in bit8_list
        and Bdtype in bit4_list
        and (Adtype == "F8" or Adtype == "f8")
    ):
        tag = "a8w4"
    elif Adtype in bit4_list and Bdtype in bit4_list:
        if preshuffle:
            tag = "a4w4"
        else:
            tag = "a4w4_bns"
    else:
        tag = None
    return tag


def get_gemm1_kernels_list(
    Adtype: str,
    Bdtype: str,
    Cdtype: str,
    Nswizzle: bool,
    QuantType: str,
    ActOP: str,
    MulRoutedWeight: bool,
    preshuffle: bool = False,
    splitk: bool = False,
    arch: str | None = None,
) -> list:
    tag = get_kernels_tag(Adtype, Bdtype, QuantType, preshuffle, arch)
    if tag is None:
        raise ValueError(f"Unsupported data type combination: {Adtype}, {Bdtype}")
    kernels_list = {k: copy.deepcopy(v) for k, v in gemm1_kernels_dict[tag].items()}
    for kernel in kernels_list.values():
        kernel.MulRoutedWeight = MulRoutedWeight
        kernel.ActOP = ACT_OP_MAP[ActOP]
        kernel.Nswizzle = Nswizzle
        kernel.QuantType = QuantType
        kernel.Adtype = Adtype
        kernel.Bdtype = Bdtype
        kernel.Cdtype = Cdtype

        if tag == "a8w4":
            kernel.CDEElementOp = "MulABScaleWint4"
        elif tag == "a8w8blkscale":
            if splitk:
                kernel.CDEElementOp = "MulABScaleExpertWeightA8W8blkscaleSplitk"
            else:
                kernel.CDEElementOp = "MulABScaleExpertWeightA8W8blkscale"
        elif tag == "a8w8" or tag == "a4w4_bns":
            kernel.CDEElementOp = "MulABScale"
        elif tag == "a4w4":
            kernel.CDEElementOp = "MulABScaleShuffled"
        elif tag == "a16w16":
            if MulRoutedWeight:
                kernel.CDEElementOp = "TypeCastExpertWeight"
            else:
                kernel.CDEElementOp = "TypeCast"
    return tag, kernels_list


def get_gemm2_kernels_list(
    Adtype: str,
    Bdtype: str,
    Cdtype: str,
    Nswizzle: bool,
    QuantType: str,
    MulRoutedWeight: bool,
    preshuffle: bool = False,
    arch: str | None = None,
) -> list:
    tag = get_kernels_tag(Adtype, Bdtype, QuantType, preshuffle, arch)
    if tag is None:
        raise ValueError(f"Unsupported data type combination: {Adtype}, {Bdtype}")
    kernels_list = {k: copy.deepcopy(v) for k, v in gemm2_kernels_dict[tag].items()}
    if tag == "a8w8_gfx950" and Adtype in ("I8", "i8"):
        # The KVec8 instances need the single-rate FP8 MFMA, which int8 does not have on gfx950.
        kernels_list = {k: v for k, v in kernels_list.items() if not v.KVec8}
    for kernel in kernels_list.values():
        kernel.MulRoutedWeight = MulRoutedWeight
        kernel.Nswizzle = Nswizzle
        kernel.QuantType = QuantType
        kernel.Adtype = Adtype
        kernel.Bdtype = Bdtype
        kernel.Cdtype = Cdtype

        if tag == "a8w4":
            kernel.CDEElementOp = "MulABScaleExpertWeightWin4"
        elif tag == "a8w8blkscale":
            kernel.CDEElementOp = "MulABScaleExpertWeightA8W8blkscale"
        elif tag == "a8w8" or tag == "a4w4_bns":
            kernel.CDEElementOp = "MulABScaleExpertWeight"
        elif tag == "a4w4":
            kernel.CDEElementOp = "MulABScaleExpertWeightShuffled"
        elif tag == "a16w16":
            if MulRoutedWeight:
                kernel.CDEElementOp = "TypeCastExpertWeight"
            else:
                kernel.CDEElementOp = "TypeCast"
    return tag, kernels_list


def get_gemm_kernel_tables(
    Adtype: str,
    Bdtype: str,
    Cdtype: str,
    Nswizzle: bool,
    QuantType: str,
    ActOP: str,
    mul_routed_weight_stage: int,
    preshuffle: bool = False,
    splitk: bool = False,
) -> dict:
    """The kernel tables of every arch the module is compiled for (GPU_ARCHS).

    Returns {tag: (archs, gemm1 kernels, gemm2 kernels)}; archs whose kernel
    lists have the same tag share one table.
    """
    # The archs build_module() passes to hipcc. hipcc builds a "native" entry
    # for this machine's GPU, but get_gfx_list() keeps it as is when GPU_ARCHS
    # lists other archs too ("native;gfx950").
    archs = [
        get_gfx_runtime() if arch == "native" else arch
        for arch in add_runtime_arch_variant(get_gfx_list())
    ]
    tables = {}
    # Sorted, so the order of GPU_ARCHS does not change the generated code.
    for arch in sorted(set(archs)):
        _, gemm1_kernels = get_gemm1_kernels_list(
            Adtype,
            Bdtype,
            Cdtype,
            Nswizzle,
            QuantType,
            ActOP,
            mul_routed_weight_stage == 1,
            preshuffle,
            splitk,
            arch=arch,
        )
        tag, gemm2_kernels = get_gemm2_kernels_list(
            Adtype,
            Bdtype,
            Cdtype,
            Nswizzle,
            QuantType,
            mul_routed_weight_stage == 2,
            preshuffle,
            arch=arch,
        )
        tables.setdefault(tag, ([], gemm1_kernels, gemm2_kernels))[0].append(arch)
    return tables
