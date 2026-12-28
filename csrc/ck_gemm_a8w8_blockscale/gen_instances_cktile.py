# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import argparse
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

this_dir = os.path.dirname(os.path.abspath(__file__))
AITER_CORE_DIR = (
    os.path.join(os.path.abspath(f"{this_dir}/../../../"), "aiter/jit/utils")
    if os.path.exists(
        os.path.join(os.path.abspath(f"{this_dir}/../../../"), "aiter_meta")
    )
    else os.path.abspath(f"{this_dir}/../../aiter/jit/utils")
)
sys.path.insert(0, AITER_CORE_DIR)
from chip_info import (
    build_tune_dict,
    write_lookup_header,
    write_name_keyed_lookup_header,
)
from gemm_a8w8_blockscale_cktile_instance import (
    TileKernelInstance,
    candidate_kernels_by_name,
    candidate_kernels_cktile_dict,
    default_kernels_cktile_dict,
)

"""
a8w8_blockscale_gemm instance gen for cktile
"""


class gemm_a8w8_blockscale_codegen:
    def __init__(
        self, working_path: str, istune=False, tune_file=None, *, output_dtype=None
    ):
        self.working_path = working_path
        if not os.path.exists(working_path):
            os.makedirs(working_path)

        self.impl_path = os.path.join(working_path, "impl")
        self.instances_path = os.path.join(working_path, "instances")
        self.istune = istune
        self.output_dtype = None if istune else output_dtype
        self.tune_file = tune_file

    def get_tune_dict(self, tune_dict_csv: str):
        """
        Get tune dict from csv file
        """
        if os.path.exists(tune_dict_csv):
            return build_tune_dict(
                pd.read_csv(tune_dict_csv),
                default_kernels_cktile_dict,
                candidate_kernels_cktile_dict,
                libtype="cktile",
                kernels_by_name=candidate_kernels_by_name,
            )
        return dict(default_kernels_cktile_dict)

    def gen_cktile_instance(self, k: TileKernelInstance):
        """
        Generate kernel instance code for tile gemm a8w8 blockscale
        """

        TILE_INSTANCE_IMPL = f"""// SPDX-License-Identifier: MIT
// Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.

#include "gemm_a8w8_blockscale_cktile_common.cuh"

template <typename DDataType, typename EDataType>
torch::Tensor
{k.name}(
    torch::Tensor &XQ,
    torch::Tensor &WQ,
    torch::Tensor &x_scale,
    torch::Tensor &w_scale,
    torch::Tensor &Y,
    bool preshuffleB,
    int k_batch
    )
{{
    // Get M, N, K from input tensors.
    int M = XQ.numel() / XQ.size(-1);
    int N = WQ.size(0);
    int K = WQ.size(1);

    // Instantiate tile gemm instance.
    __TILE_INSTANCE_PLACEHOLDER__

}}

"""
        TILE_INSTANCE = f"""using TileGemmInstance = TileGemmConfig<
            {k.M_Tile}, {k.N_Tile}, {k.K_Tile},
            {k.M_Warp}, {k.N_Warp}, {k.K_Warp},
            {k.M_Warp_Tile}, {k.N_Warp_Tile}, {k.K_Warp_Tile},
            {str(k.TiledMMAPermuteN).lower()},
            {str(k.TransposeC).lower()},
            {str(k.UsePersistentKernel).lower()},
            ck_tile::GemmPipelineScheduler::{k.Scheduler},
            {k.BlockPerCu},
            {str(k.AQRowMajor).lower()}>;

        // Run kernel instance.
        return gemm_a8w8_blockscale_cktile_impl<DDataType, EDataType, TileGemmInstance>(XQ, WQ, x_scale, w_scale, Y, preshuffleB, k_batch);
"""

        TILE_INSTANCE_IMPL_str = TILE_INSTANCE_IMPL.replace(
            "__TILE_INSTANCE_PLACEHOLDER__", TILE_INSTANCE
        )

        Path(os.path.join(self.impl_path, f"{k.name}.cuh")).write_text(
            TILE_INSTANCE_IMPL_str
        )

        INSTANCE_template = """// SPDX-License-Identifier: MIT
// Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.

#include "impl/{name}.cuh"

template torch::Tensor
{name}<{dtypes}>(
    torch::Tensor &XQ,
    torch::Tensor &WQ,
    torch::Tensor &x_scale,
    torch::Tensor &w_scale,
    torch::Tensor &Y,
    bool preshuffleB,
    int k_batch
    );

"""
        INSTANCE_dFP32_eBF16 = INSTANCE_template.format(
            name=k.name, dtypes="TILE_FP32, TILE_BF16"
        )
        INSTANCE_dFP32_eFP16 = INSTANCE_template.format(
            name=k.name, dtypes="TILE_FP32, TILE_FP16"
        )
        # TODO: dFP8_eFP8

        if self.output_dtype != "fp16":
            Path(
                os.path.join(self.instances_path, f"{k.name}_dFP32_eBF16.cpp")
            ).write_text(INSTANCE_dFP32_eBF16)
        if self.output_dtype != "bf16":
            Path(
                os.path.join(self.instances_path, f"{k.name}_dFP32_eFP16.cpp")
            ).write_text(INSTANCE_dFP32_eFP16)

    def gen_lookup_dict(self, kernels_dict: dict):
        """
        Generate lookup dictionary for kernel instances.

        - Tune mode (istune=True): emits a kernelId-keyed table for *_tune.cu.
        - Non-tune mode (istune=False): emits a name-keyed registry consumed
          by gemm_a8w8_blockscale_cktile.cu's Python-driven dispatch.
        """

        output_path = os.path.join(
            self.working_path, "gemm_a8w8_blockscale_cktile_lookup.h"
        )

        if self.istune:
            LOOKUP_head = """#pragma once
// SPDX-License-Identifier: MIT
// Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.

#ifdef USE_ROCM

#define GENERATE_LOOKUP_TABLE(DTYPE, ETYPE)                                                                                      \\
   {                                                                                                                             \\"""

            LOOKUP_template = """
       {{{MNK},                                                                                                       \\
        {kernel_name}<DTYPE, ETYPE>}},                       \\"""

            LOOKUP_end = """
   }

#endif // USE_ROCM
"""
            write_lookup_header(
                output_path,
                kernels_dict,
                LOOKUP_head,
                LOOKUP_template,
                LOOKUP_end,
                self.istune,
            )
        else:
            LOOKUP_head = """#pragma once
// SPDX-License-Identifier: MIT
// Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.

#ifdef USE_ROCM

#define GENERATE_LOOKUP_TABLE(DTYPE, ETYPE)                                                                                      \\
   {                                                                                                                             \\"""

            LOOKUP_template = """
       {{"{kernel_name}",                                                                                                       \\
        {kernel_name}<DTYPE, ETYPE>}},                       \\"""

            LOOKUP_end = """
   }

#endif // USE_ROCM
"""
            write_name_keyed_lookup_header(
                output_path,
                kernels_dict,
                LOOKUP_head,
                LOOKUP_template,
                LOOKUP_end,
            )

    def gen_manifest_head(self, kernels_dict):
        """
        Generate manifest header for kernel instances, declaring all the kernel APIs
        """

        MAINFEST_head = """#pragma once
// SPDX-License-Identifier: MIT
// Copyright (c) 2024, Advanced Micro Devices, Inc. All rights reserved.

#ifdef USE_ROCM

#include <cstdlib>

#include <torch/extension.h>
"""
        MAINFEST_template = """
template <typename DDataType, typename EDataType>
torch::Tensor
{kernel_name}(
    torch::Tensor &XQ,
    torch::Tensor &WQ,
    torch::Tensor &x_scale,
    torch::Tensor &w_scale,
    torch::Tensor &Y,
    bool preshuffleB,
    int k_batch);
"""
        MAINFEST_end = """

#endif // USE_ROCM
"""

        with open(
            os.path.join(self.working_path, "gemm_a8w8_blockscale_cktile_manifest.h"),
            "w",
        ) as f:
            f.write(MAINFEST_head)
            f.writelines(
                MAINFEST_template.format(kernel_name=k.name)
                for _, k in kernels_dict.items()
            )
            f.write(MAINFEST_end)

    def gen_code(self, kernels_dict: dict):
        """
        Codegen for cktile gemm a8w8 blockscale
        """

        # generate instances code
        for k in kernels_dict.values():
            self.gen_cktile_instance(k)

        # generate lookup dict for kernel instances
        self.gen_lookup_dict(kernels_dict)

        # generate manifest header for kernel instances
        self.gen_manifest_head(kernels_dict)

    def run(self, bpreshuffle_tune_file=None):
        """
        Run codegen and generate all the files together
        """

        # clean impl and instances path
        if os.path.exists(self.impl_path):
            shutil.rmtree(self.impl_path)
        os.mkdir(self.impl_path)
        if os.path.exists(self.instances_path):
            shutil.rmtree(self.instances_path)
        os.mkdir(self.instances_path)

        # generate code for cktile
        if self.istune:
            # generate code for default kernels
            self.gen_code(candidate_kernels_cktile_dict)
        else:
            # Runtime dispatch is keyed by kernelName from Python-selected tuned
            # rows. Build the full CKTile candidate registry so a newly tuned CSV
            # cannot reference a valid candidate that is absent from the .so.
            runtime_kernels = self.get_tune_dict(self.tune_file)
            runtime_kernels.update(candidate_kernels_cktile_dict)
            if bpreshuffle_tune_file:
                # Layouts can have different kernels for the same shape.
                # Preserve both by name, including any cross-arch candidates.
                extra = self.get_tune_dict(bpreshuffle_tune_file)
                runtime_kernels.update(
                    {k.name: k for key, k in extra.items() if isinstance(key, tuple)}
                )
            self.gen_code(runtime_kernels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="generate",
        description="gen API for CK gemm a8w8 kernel",
    )

    # the directory for list_blobs/gen_blobs to write files into
    parser.add_argument(
        "-w",
        "--working_path",
        default="./",
        required=False,
        help="the path where all the blobs are going to be generated",
    )

    # the tune file including the best kernel instance
    parser.add_argument(
        "-f",
        "--tune_file",
        default="aiter/configs/a8w8_blockscale_tuned_gemm.csv",
        required=False,
        help="tune_file include the result after run gemm_a8w8_tune.py",
    )

    # whether to generate tune instances
    parser.add_argument(
        "--tune", action="store_true", required=False, help="generated tune instances"
    )

    parser.add_argument("--output-dtype", choices=("bf16", "fp16"))
    parser.add_argument("--bpreshuffle-tune-file")
    args = parser.parse_args()
    codegen = gemm_a8w8_blockscale_codegen(
        args.working_path, args.tune, args.tune_file, output_dtype=args.output_dtype
    )
    codegen.run(args.bpreshuffle_tune_file)
