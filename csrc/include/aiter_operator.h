#pragma once
// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
#include "aiter_tensor.h"

bool aiter_add(aiter_tensor_t &input, aiter_tensor_t &other, aiter_tensor_t &output);
bool aiter_mul(aiter_tensor_t &input, aiter_tensor_t &other, aiter_tensor_t &output);
bool aiter_sub(aiter_tensor_t &input, aiter_tensor_t &other, aiter_tensor_t &output);
bool aiter_div(aiter_tensor_t &input, aiter_tensor_t &other, aiter_tensor_t &output);

bool aiter_add_(aiter_tensor_t &input, aiter_tensor_t &other);
bool aiter_mul_(aiter_tensor_t &input, aiter_tensor_t &other);
bool aiter_sub_(aiter_tensor_t &input, aiter_tensor_t &other);
bool aiter_div_(aiter_tensor_t &input, aiter_tensor_t &other);

// values of binary_host_scalar's op; _BINARY_SCALAR_ADD / _SUB / _MUL in
// aiter/ops/aiter_operator.py must match
constexpr int BINARY_SCALAR_ADD = 0;
constexpr int BINARY_SCALAR_SUB = 1;
constexpr int BINARY_SCALAR_MUL = 2;

// binary_host_scalar's results; _BINARY_SCALAR_DECLINED / _DONE / _BUILD_FLUSHES in
// aiter/ops/aiter_operator.py must match
constexpr int BINARY_SCALAR_DECLINED      = 0; // this call doesn't apply: the caller uses torch
constexpr int BINARY_SCALAR_DONE          = 1;
constexpr int BINARY_SCALAR_BUILD_FLUSHES = 2; // no call applies: the module flushes fp32 denormals

int binary_host_scalar(aiter_tensor_t &input, int op, double other, aiter_tensor_t &output);
