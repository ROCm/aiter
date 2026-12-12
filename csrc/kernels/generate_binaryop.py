# SPDX-License-Identifier: MIT
# Copyright (C) 2023-2025, Advanced Micro Devices, Inc. All rights reserved.
# generate kernel instances to speed up compilation

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def get_if_str(idx, total, last_else=True):
    if idx == 0:
        return "if"
    else:
        return "else if"


DATA_TYPE_MAP = {
    "float32": "float",
    "float64": "double",
    "int32": "int",
    "int64": "long long",
    "bool": "bool",
    "float16": "_Float16",
    "bfloat16": "hip_bfloat16",
}

AITER_DTYPE_MAP = {
    "float32": "AITER_DTYPE_fp32",
    "int32": "AITER_DTYPE_i32",
    "int64": "AITER_DTYPE_i64",
    "float16": "AITER_DTYPE_fp16",
    "bfloat16": "AITER_DTYPE_bf16",
}

OPERATOR_MAP = {
    "add": "aiter::AddOp",
    "sub": "aiter::SubOp",
    "mul": "aiter::MulOp",
    "div": "aiter::DivOp",
}

# binary_host_scalar's op values (aiter_operator.h); div has none, it runs as mul by the reciprocal
SCALAR_OP_MAP = {
    "add": "BINARY_SCALAR_ADD",
    "sub": "BINARY_SCALAR_SUB",
    "mul": "BINARY_SCALAR_MUL",
}


class BinaryOpCodegen:
    API_COMMON_HEADER = """
// SPDX-License-Identifier: MIT
// Copyright (c) 2023, Advanced Micro Devices, Inc. All rights reserved.
#pragma once
#include "aiter_tensor.h"
#include "aiter_stream.h"
#include "aiter_dispatch.h"
#include "aiter_operator.h"
#include "binary_operator.cuh"

// A same-shape contiguous pair runs the flat kernel when it applies, including 1-D operands that aren't whole
// 128-element rows, which no pattern takes. binary_op_impl tries it before it chooses a pattern, and no pattern
// launches it: a kernel instantiated between pattern 3's kernels and pattern 4's, where a launch from
// BinaryOperationPattern<4> puts the flat kernels, changes the code generated for some broadcast kernels of
// patterns 5 to 7 (84 instances on gfx90a, 156 on gfx942 and 156 on gfx950). They recompute the reciprocal setup
// of their index divisions in each branch; no data arithmetic, memory access or branch differs. Why isn't
// established.
// A build that flushes fp32 denormals (AITER_BINARY_KEEP_DENORMALS unset; aiter/jit/optCompilerConfig.json
// sets it with -fno-gpu-flush-denormals-to-zero) has no flat kernel: it would flush the subnormal inputs and
// results of pairs that main runs in torch, which keeps them, so every pair runs as on main.
template <typename Op, typename T0, typename T1>
bool binary_flat_try(aiter_tensor_t &input, aiter_tensor_t &other, aiter_tensor_t &output)
{
#if defined(AITER_BINARY_KEEP_DENORMALS)
  bool same_shape = input.dim() == other.dim() && input.is_contiguous() && other.is_contiguous() &&
                    output.is_contiguous() && output.dtype() == input.dtype() &&
                    output.numel() == input.numel();
  for (int i = 0; i < input.dim() && same_shape; ++i)
  {
    same_shape &= input.size(i) == other.size(i);
  }
  return same_shape &&
         aiter::binary_flat_launch<Op, T0, T1>(input.data_ptr(), other.data_ptr(), output.data_ptr(),
                                               output.numel(), input.device_id, aiter::getCurrentHIPStream());
#else
  return false;
#endif
}

template <typename Op, typename T0, typename T1>
bool binary_op_impl(aiter_tensor_t &input, aiter_tensor_t &other, aiter_tensor_t &output)
{
  // ahead of the device guard: the flat kernels run only on the current device (binary_flat_arch)
  if (binary_flat_try<Op, T0, T1>(input, other, output))
    return true;
  HipDeviceGuard device_guard(input.device_id);
  int dim = input.dim();

  bool is_support = false;
  bool order_flag = true;
  int pattern = 0;
  constexpr uint32_t PATTERN_TRANSPOSE = 1;
  constexpr uint32_t PATTERN_BROADCAST_0 = 2;   // (m, n, k), (1, n, k)
  constexpr uint32_t PATTERN_BROADCAST_1 = 3;   // (m, n, k), (m, 1, k)
  constexpr uint32_t PATTERN_CONTIGUOUS = 4;
  constexpr uint32_t PATTERN_BROADCAST_2 = 5;   // (m, n, k), (m, n, 1)
  constexpr uint32_t PATTERN_BROADCAST_3 = 6;   // (m, n, k), (   n, 1)
  constexpr uint32_t PATTERN_BROADCAST_4 = 7;   // (m, n, k), (m, 1, 1)

  // contiguous case
  if (!is_support)
  {
    is_support = true;
    is_support &= (input.dim() == other.dim());
    is_support &= input.is_contiguous() == other.is_contiguous();
    is_support &= input.is_contiguous() == true;
    if (input.dim() == 1)
    {
      is_support &= input.numel() % 128 == 0;
    }
    for (int i = 0; i < input.dim() && is_support; ++i)
    {
      is_support &= (input.size(i) == other.size(i));
    }
    pattern = is_support ? PATTERN_CONTIGUOUS : 0;
  }

  if (!is_support && (dim == 3 || other.dim() == 3))
  {
    // transpose case
    if (input.is_contiguous() != other.is_contiguous())
    {
      const aiter_tensor_t& tensor_not_conti = input.is_contiguous() ? other : input;
      order_flag = !input.is_contiguous() ? true : false;
      is_support = true;
      // avoid broadcast
      is_support &= input.dim() == other.dim();
      is_support &= input.size(0) == other.size(0);
      is_support &= input.size(1) == other.size(1);
      is_support &= input.size(2) == other.size(2);
      is_support &= tensor_not_conti.stride(1) == 1;
      pattern = is_support ? PATTERN_TRANSPOSE : 0;
    }
    // broadcast case
    else if (input.is_contiguous() && other.is_contiguous())
    {
      is_support = false;
      // input tensor dim and other tensor dim both equal to 3
      if (input.dim() == other.dim())
      {
        // broadcast at dim0 or dim1 or dim2
        auto broadcast_3d_case = [&] (int bcast_dim)
        {
          constexpr int bcast_pattern[3] = {PATTERN_BROADCAST_0, PATTERN_BROADCAST_1, PATTERN_BROADCAST_2};
          if (!is_support && (input.size(bcast_dim) == 1 || other.size(bcast_dim) == 1) && input.size(bcast_dim) != other.size(bcast_dim))
          {
            is_support = true;
            for (int i = 0; i < 3; ++i)
            {
              if (bcast_dim != i) is_support &= input.size(i) == other.size(i);
            }
            is_support &= input.size(bcast_dim) == 1 ? other.size(bcast_dim) != 1 : true;
            pattern = is_support ? bcast_pattern[bcast_dim] : 0;
            order_flag = input.size(bcast_dim) != 1 ? true : false;
            // if (bcast_dim == 1) order_flag = !order_flag;
          }
        };
        // (m, n, k), (1, n, k) or (1, n, k), (m, n, k)
        broadcast_3d_case(0);
        // (m, n, k), (m, 1, k) or (m, 1, k), (m, n, k)
        broadcast_3d_case(1);
        // (m, n, k), (m, n, 1) or (m, n, 1), (m, n, k)
        broadcast_3d_case(2);


        bool first_dim_eq = input.size(0) == other.size(0);
        bool input_bcast_last2dim = input.size(1) == 1 && input.size(2) == 1;
        bool other_bcast_last2dim = other.size(1) == 1 && other.size(2) == 1;
        if (first_dim_eq && (input_bcast_last2dim || other_bcast_last2dim)) // broadcast in last 2 dim
        {
          is_support = true;
          order_flag = other_bcast_last2dim ? true : false;
          pattern = PATTERN_BROADCAST_4;
        }
      }
      // (m, n, k), (n, 1) or (n, 1), (m, n, k)
      else if (input.dim() == 2 || other.dim() == 2)
      {
        is_support = true;
        if (input.dim() == 2)
        {
          is_support &= input.size(0) == other.size(1);
          is_support &= input.size(1) == 1;
          pattern = is_support ? PATTERN_BROADCAST_3 : 0;
          order_flag = false;
        }
        else
        {
          is_support &= other.size(0) == input.size(1);
          is_support &= other.size(1) == 1;
          pattern = is_support ? PATTERN_BROADCAST_3 : 0;
          order_flag = true;
        }
      }
      // (m, n, k), (k) or (k), (m, n, k)
      // (m, n, k), (1) or (1), (m, n, k)
      else if (input.dim() == 1 || other.dim() == 1)
      {
        if (other.dim() == 1)
        {
          if (other.size(0) == 1 || (other.size(0) == input.size(2) && input.size(2) % (128 / input.element_size()) == 0))
          {
            if (input.numel() % (256 * 8 * 16 / input.element_size()) == 0)
            {
              is_support = true;
              pattern = PATTERN_BROADCAST_0;
              order_flag = true;
            }
          }
        }
        else
        {
          if (input.size(0) == 1 || (input.size(0) == other.size(2) && other.size(2) % (128 / other.element_size()) == 0))
          {
            if (other.numel() % (256 * 8 * 16 / other.element_size()) == 0)
            {
              is_support = true;
              pattern = PATTERN_BROADCAST_0;
              order_flag = false;
            }
          }
        }
      }
    }
  }

  if (!is_support && input.dim() != 3 && other.dim() != 3)
  {
    if (input.dim() == other.dim())
    {
      std::vector<int> bcast_dim_index = {};
      for (int i = 0; i < input.dim(); ++i)
      {
        // broadcast condition
        if (input.size(i) != other.size(i) && (input.size(i) == 1 || other.size(i) == 1))
        {
          bcast_dim_index.push_back(i);
        }
      }
      if (bcast_dim_index.size() == 1 && bcast_dim_index[0] != 0 && bcast_dim_index[0] != input.dim() - 1)
      {
        is_support = true;
        pattern = PATTERN_BROADCAST_1;
        order_flag = other.size(bcast_dim_index[0]) == 1 ? true : false;
      }
    }
  }

  if (is_support)
  {
    switch (pattern)
    {
      case PATTERN_TRANSPOSE:
        binary_operation_process<1, Op, T0, T1>(input, other, output, order_flag);
        break;
      case PATTERN_BROADCAST_0:
        binary_operation_process<2, Op, T0, T1>(input, other, output, order_flag);
        break;
      case PATTERN_BROADCAST_1:
        binary_operation_process<3, Op, T0, T1>(input, other, output, order_flag);
        break;
      case PATTERN_CONTIGUOUS:
        binary_operation_process<4, Op, T0, T1>(input, other, output, order_flag);
        break;
      case PATTERN_BROADCAST_2:
        binary_operation_process<5, Op, T0, T1>(input, other, output, order_flag);
        break;
      case PATTERN_BROADCAST_3:
        binary_operation_process<6, Op, T0, T1>(input, other, output, order_flag);
        break;
      case PATTERN_BROADCAST_4:
        binary_operation_process<7, Op, T0, T1>(input, other, output, order_flag);
        break;
      default:
        return false;
    }
    return true;
  }
  else
  {
    return false;
  }
}
"""

    API_BASE = """
// SPDX-License-Identifier: MIT
// Copyright (c) 2023, Advanced Micro Devices, Inc. All rights reserved.

#include "aiter_tensor.h"
#include <hip/hip_bfloat16.h>
#include <string>

namespace aiter {{
struct AddOp;
struct SubOp;
struct MulOp;
struct DivOp;
}}

template <typename Op, typename T0, typename T1>
bool binary_op_impl(aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&);

bool binary_op_dispatch(const std::string& op_type,
                       aiter_tensor_t &input,
                       aiter_tensor_t &other,
                       aiter_tensor_t &output) {{
    // the operands and the output must be on one GPU: a tensor on the CPU or on another GPU never reaches a GPU
    // kernel, and the caller falls back to torch
    if (!input.is_gpu() || other.device_id != input.device_id || output.device_id != input.device_id)
        return false;
    // Dispatch based on operator and input types
{F_dispatch}
    return false;
}}

// output = input (op) a host scalar for this module's add / sub / mul: BINARY_SCALAR_DONE, or
// BINARY_SCALAR_DECLINED when this call doesn't apply. A build that flushes fp32 denormals answers
// BINARY_SCALAR_BUILD_FLUSHES to every call, so that the caller stops asking: its kernel would read
// subnormal inputs and results as zero, where torch keeps them.
int binary_host_scalar(aiter_tensor_t &input,
                       int op,
                       double other,
                       aiter_tensor_t &output) {{
#if defined(AITER_BINARY_KEEP_DENORMALS)
    // the output must be on the input's GPU; a CPU output has device_id -1. No device guard: the
    // kernel runs only on the current device (binary_flat_arch)
    if (!input.is_gpu() || output.device_id != input.device_id)
        return BINARY_SCALAR_DECLINED;
{F_scalar_dispatch}
    return BINARY_SCALAR_DECLINED;
#else
    return BINARY_SCALAR_BUILD_FLUSHES;
#endif
}}
"""

    API_PER_OPERATOR = """    {F_if}(op_type == "{F_op_type}") {{
{F_per_dtype}
    }}
"""

    API_PER_DTYPE = """        {F_if}(input.dtype() == {F_in0_type} && other.dtype() == {F_in1_type}) {{
            return binary_op_impl<{F_op_cpp}, {F_in0_cpp}, {F_in1_cpp}>(input, other, output);
        }}
"""

    API_PER_SCALAR_OPERATOR = """    {F_if}(op == {F_op_const}) {{
{F_per_dtype}
    }}
"""

    API_PER_SCALAR_DTYPE = """        {F_if}(input.dtype() == {F_in0_type}) {{
            return binary_scalar_process<{F_op_cpp}, {F_in0_cpp}>(input, static_cast<float>(other), output)
                       ? BINARY_SCALAR_DONE
                       : BINARY_SCALAR_DECLINED;
        }}
"""

    INSTANCE_BASE = """
// SPDX-License-Identifier: MIT
// Copyright (c) 2023, Advanced Micro Devices, Inc. All rights reserved.

#include "binary_op_api_common.hpp"

// Explicit instantiation
{F_instance_def}
"""

    def __init__(self, working_path, dtypes, optype):
        self.working_path = working_path
        self.dtype_cmb = []
        for i in dtypes:
            input_dtype = i.split("_")[0]
            other_dtype = i.split("_")[1]
            self.dtype_cmb.append((str(input_dtype), str(other_dtype)))
        self.op_type = optype

    @dataclass
    class h_traits:
        F_op_type: str
        F_in0_type: str
        F_in1_type: str

        @property
        def trait_name(self) -> str:
            return f"{OPERATOR_MAP[self.F_op_type]}, {DATA_TYPE_MAP[self.F_in0_type]}, {DATA_TYPE_MAP[self.F_in1_type]}"

        @property
        def call_name(self) -> str:
            return f"binary_op_impl<{self.trait_name}>"

        @property
        def def_name(self) -> str:
            return f"template bool binary_op_impl<{self.trait_name}>(aiter_tensor_t&, aiter_tensor_t&, aiter_tensor_t&);"

    @dataclass
    class h_instance:
        F_op_type: str
        F_dtype_pair: str  # "in0_type,in1_type"
        instance_list: list[Any]

        @property
        def name(self) -> str:
            in0, in1 = self.F_dtype_pair.split(",")
            return f"binary_op_{self.F_op_type}_{in0}_{in1}"

        @property
        def content(self) -> str:
            instance_defs = "\n".join(ins.def_name for ins in self.instance_list)
            return BinaryOpCodegen.INSTANCE_BASE.format(F_instance_def=instance_defs)

    def content_api(self) -> str:
        op_dict = {}
        blobs = self.get_blobs()

        for blob in blobs:
            if blob.F_op_type not in op_dict:
                op_dict[blob.F_op_type] = {}
            if blob.F_dtype_pair not in op_dict[blob.F_op_type]:
                op_dict[blob.F_op_type][blob.F_dtype_pair] = blob

        dispatch_str = ""
        scalar_dispatch_str = ""
        # div by a host scalar runs as a multiply by its reciprocal, through the mul module
        scalar_ops = [op for op in op_dict if op != "div"]
        for i_op, (op_type, dtype_blobs) in enumerate(op_dict.items()):
            dtype_str = ""
            for i_dtype, (dtype_key, blob) in enumerate(dtype_blobs.items()):
                in0, in1 = dtype_key.split(",")
                dtype_str += self.API_PER_DTYPE.format(
                    F_if=get_if_str(i_dtype, len(dtype_blobs)),
                    F_in0_type=AITER_DTYPE_MAP[in0],
                    F_in1_type=AITER_DTYPE_MAP[in1],
                    F_op_cpp=OPERATOR_MAP[op_type],
                    F_in0_cpp=DATA_TYPE_MAP[in0],
                    F_in1_cpp=DATA_TYPE_MAP[in1],
                )

            dispatch_str += self.API_PER_OPERATOR.format(
                F_if=get_if_str(i_op, len(op_dict)),
                F_op_type=op_type,
                F_per_dtype=dtype_str,
            )

            if op_type not in scalar_ops:
                continue
            in0_types = list(dict.fromkeys(k.split(",")[0] for k in dtype_blobs))
            scalar_dtype_str = ""
            for i_dtype, in0 in enumerate(in0_types):
                scalar_dtype_str += self.API_PER_SCALAR_DTYPE.format(
                    F_if=get_if_str(i_dtype, len(in0_types)),
                    F_in0_type=AITER_DTYPE_MAP[in0],
                    F_op_cpp=OPERATOR_MAP[op_type],
                    F_in0_cpp=DATA_TYPE_MAP[in0],
                )
            scalar_dispatch_str += self.API_PER_SCALAR_OPERATOR.format(
                F_if=get_if_str(scalar_ops.index(op_type), len(scalar_ops)),
                F_op_const=SCALAR_OP_MAP[op_type],
                F_per_dtype=scalar_dtype_str,
            )

        return self.API_BASE.format(
            F_traits_define="",
            F_dispatch=dispatch_str,
            F_scalar_dispatch=scalar_dispatch_str,
        )

    def get_blobs(self):
        operators = self.op_type
        dtype_combinations = self.dtype_cmb

        blobs = []
        for op in operators:
            for in0, in1 in dtype_combinations:
                traits = self.h_traits(op, in0, in1)
                dtype_key = f"{in0},{in1}"
                blobs.append(self.h_instance(op, dtype_key, [traits]))

        return blobs

    def gen_blobs(self):
        w_p = Path(self.working_path)

        # Generate API files
        (w_p / "binary_op_api.cpp").write_text(self.content_api())
        (w_p / "binary_op_api_common.hpp").write_text(self.API_COMMON_HEADER)

        # Generate kernel instance files
        blobs = self.get_blobs()
        for b in blobs:
            (w_p / f"{b.name}.cpp").write_text(b.content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog="generate", description="Generate binary operation kernels"
    )
    parser.add_argument(
        "-w",
        "--working_path",
        default="./generated",
        help="Output directory for generated files",
    )

    parser.add_argument("-o", "--optype", default="add", help="binary operator optype")

    parser.add_argument(
        "-t",
        "--dtypes",
        default="float32_float32",
        help="input tensor, other tensor dtype",
    )

    args = parser.parse_args()

    p = Path(args.working_path)
    if not p.exists():
        p.mkdir()
    optype_str = args.optype
    dtype_str = args.dtypes
    if args.optype == "all":
        optype_str = "add, sub, mul, div"
    if dtype_str == "all":
        all_type = [
            "float32",
            "bfloat16",
            "float16",
            "int32",
        ]
        tmp_str = ""
        for input_dtype in all_type:
            for other_dtype in all_type:
                tmp_str += input_dtype + "_" + other_dtype + ","
        dtype_str = tmp_str
    op_list = optype_str.split(",")
    op_list = [x.strip() for x in op_list if x.strip()]
    dtype_list = dtype_str.split(",")
    dtype_list = [x.strip() for x in dtype_list if x.strip()]
    BinaryOpCodegen(args.working_path, dtype_list, op_list).gen_blobs()
