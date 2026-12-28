# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Build overrides shared by CK GEMM wheel prebuilds and first-use JIT."""


def ck_gemm_variant(module, recipe, output_dtype, configs):
    """Keep single-output registries separate from the full module."""
    other = {"bf16": "fp16", "fp16": "bf16"}[output_dtype]
    command = recipe["blob_gen_cmd"] + f" --output-dtype {output_dtype}"
    if module == "module_gemm_a8w8_blockscale_cktile":
        # The same kernel takes preshuffleB at runtime. Include both tables.
        table = configs.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE
        command += f' --bpreshuffle-tune-file "{table}"'
    return {
        "md_name": f"{module}_{output_dtype}",
        "blob_gen_cmd": command,
        "flags_extra_cc": [
            *recipe["flags_extra_cc"],
            f"-DAITER_CK_GEMM_{output_dtype.upper()}_ONLY",
        ],
        "srcs": [
            src
            for src in recipe["srcs"]
            if not src.endswith(f"gemm_a8w8_blockscale_lookup_{other}.cu")
        ],
    }
