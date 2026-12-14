/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <nlohmann/json.hpp>
#include <vector>
#include <sstream>

#include "register/op_impl_registry.h"

namespace OpCheckHelper {

static const size_t X1 = 0;
static const size_t X2 = 1;
static const size_t BIAS = 2;
static const size_t X1_SCALE = 3;
static const size_t X2_SCALE = 4;
static const size_t Y_SCALE = 5;
static const size_t X1_OFFSET = 6;
static const size_t X2_OFFSET = 7;
static const size_t Y_OFFSET = 8;
static const size_t X2_TABLE = 9;
static const size_t X3 = 10;
static const size_t Y = 11;
static const size_t END = 12;

const std::string INT4 = "int4";
const std::string INT8 = "int8";
const std::string INT32 = "int32";
const std::string INT64 = "int64";
const std::string UINT64 = "uint64";
const std::string FP16 = "float16";
const std::string FP32 = "float32";
const std::string ND = "ND";
const std::string NZ = "FRACTAL_NZ";

struct TensorSpec {
    std::string classify;
    struct {
        std::string name;
        std::vector<std::string> dtypes;
        std::vector<std::string> formats;
        std::vector<std::string> dynFormats;
    } desc;
};

struct DtFmtSpec {
    std::string dtype;
    std::string format;
    std::string unknownshapeFormat;
};

template <typename T>
std::string Join(const std::vector<T>& sequence, std::string const& separator)
{
    std::ostringstream result;
    typename std::vector<T>::const_iterator iter = sequence.begin();
    if (iter != sequence.end()) {
        result << *iter++;
    }
    while (iter != sequence.end()) {
        result << separator << *iter++;
    }
    return result.str();
}

static void ToJson(nlohmann::json& j, const std::vector<TensorSpec>& result)
{
    for (auto& op : result) {
        j[op.classify] = {
            {"name", op.desc.name},
            {"dtype", Join(op.desc.dtypes, ",")},
            {"format", Join(op.desc.formats, ",")},
            {"unknownshape_format", Join(op.desc.dynFormats, ",")},
        };
    }
}

// Dual info-lib pattern borrowed from qbmmv3 (issue 3518): when x2 is a Const weight the
// list only offers FRACTAL_NZ so GE folds the ND weight to NZ at graph-compile time (the
// fusion stage converts const weights to NZ); a non-const x2 keeps the ND option.
//
// FusedQuantMatMul column order (proto): x1, x2, bias, x1_scale, x2_scale, y_scale,
// x1_offset, x2_offset, y_offset, x2_table, x3 -> y.
//
// listFqmmWeightNZ (const x2): 20 combinations -
//   perchannel relu  (8): x1 int8, x2 {int8,int4} NZ, bias int32, x1_scale fp32,
//       x2_scale {uint64,int64}, y_scale uint64, offsets fp32 x3, x2_table int8,
//       x3 fp16, y {fp16,int8}
//   perchannel swiglu (4): x2 int4 NZ, otherwise the perchannel relu fields
//   pergroup relu     (8): x2 {int8,int4} NZ, bias {fp32,fp16}, x2_scale fp32,
//       y_scale fp32, y {fp16,int8}
// {{[X1],  [X2], [BIAS], [X1_SCALE], [X2_SCALE], [Y_SCALE], [X1_OFFSET], [X2_OFFSET],
//   [Y_OFFSET], [X2_TABLE], [X3],   [Y]}}
const std::vector<std::array<DtFmtSpec, END>> listFqmmWeightNZ = {
    // ---- perchannel relu: a8w8 ----
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    // ---- perchannel relu: a8w4 ----
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    // ---- perchannel swiglu: a8w4 (x3 must be FP32 per FusedQuantMatMulSwigluTiling:
    // "X3 dtype should be FLOAT"; review C3) ----
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    // ---- pergroup relu: a8w8 ----
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    // ---- pergroup relu: a8w4 ----
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}}};

// ---- non-const x2: 28 combinations ----
//   perchannel relu  (16): x2 {int8,int4} x {ND,NZ} x x2_scale {uint64,int64} x y {fp16,int8}
//   perchannel swiglu  (4): x2 int4 NZ
//   pergroup relu     (8): x2 {int8,int4} NZ, bias {fp32,fp16}
// {{[X1],  [X2], [BIAS], [X1_SCALE], [X2_SCALE], [Y_SCALE], [X1_OFFSET], [X2_OFFSET],
//   [Y_OFFSET], [X2_TABLE], [X3],   [Y]}}
const std::vector<std::array<DtFmtSpec, END>> listFqmm = {
    // ---- perchannel relu: a8w8 ND ----
    {{{INT8, ND, ND},
      {INT8, ND, ND},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, ND, ND},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, ND, ND},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, ND, ND},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    // ---- perchannel relu: a8w8 NZ ----
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    // ---- perchannel relu: a8w4 ND ----
    {{{INT8, ND, ND},
      {INT4, ND, ND},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, ND, ND},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, ND, ND},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, ND, ND},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    // ---- perchannel relu: a8w4 NZ ----
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    // ---- perchannel swiglu: a8w4 NZ (x3 FP32 per the swiglu tiling contract; review C3) ----
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {UINT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {INT32, ND, ND},
      {FP32, ND, ND},
      {INT64, ND, ND},
      {UINT64, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND}}},
    // ---- pergroup relu: a8w8 NZ ----
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT8, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    // ---- pergroup relu: a8w4 NZ ----
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {FP16, ND, ND}}},
    {{{INT8, ND, ND},
      {INT4, NZ, NZ},
      {FP16, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {FP32, ND, ND},
      {INT8, ND, ND},
      {FP16, ND, ND},
      {INT8, ND, ND}}}};

class FqmmOpCheckHelper {
public:
    explicit FqmmOpCheckHelper(const gert::OpCheckContext* context)
    {
        const ge::AscendString weight = "x2";
        if (context != nullptr && context->IsConstInput(weight)) {
            dtFmtSpecList_ = listFqmmWeightNZ;
        } else {
            dtFmtSpecList_ = listFqmm;
        }
    }
    ~FqmmOpCheckHelper() = default;
    ge::graphStatus OpSelectFormat(ge::AscendString& result) const;
    using DtFmtSpecList = std::vector<std::array<DtFmtSpec, END>>;
    DtFmtSpecList GetDtFmtSpecList() const;

private:
    DtFmtSpecList dtFmtSpecList_;
};

FqmmOpCheckHelper::DtFmtSpecList FqmmOpCheckHelper::GetDtFmtSpecList() const { return dtFmtSpecList_; }

ge::graphStatus FqmmOpCheckHelper::OpSelectFormat(ge::AscendString& result) const
{
    DtFmtSpecList dtfmtSpecList = GetDtFmtSpecList();
    auto getDtypeList = [&dtfmtSpecList](size_t idx) -> std::vector<std::string> {
        std::vector<std::string> output;
        for (auto& spec : dtfmtSpecList) {
            output.push_back(spec[idx].dtype);
        }
        return output;
    };
    auto getFormatList = [&dtfmtSpecList](size_t idx) -> std::vector<std::string> {
        std::vector<std::string> output;
        for (auto& spec : dtfmtSpecList) {
            output.push_back(spec[idx].format);
        }
        return output;
    };
    auto getUnknownShapeFormatList = [&dtfmtSpecList](size_t idx) -> std::vector<std::string> {
        std::vector<std::string> output;
        for (auto& spec : dtfmtSpecList) {
            output.push_back(spec[idx].unknownshapeFormat);
        }
        return output;
    };

    auto genTensorSpec = [getDtypeList, getFormatList, getUnknownShapeFormatList](
                             std::string classify, std::string name, size_t idx) -> TensorSpec {
        TensorSpec spec = {.classify = classify,
                           .desc = {.name = name,
                                    .dtypes = getDtypeList(idx),
                                    .formats = getFormatList(idx),
                                    .dynFormats = getUnknownShapeFormatList(idx)}};
        return spec;
    };
    std::vector<TensorSpec> opInfo;
    opInfo.push_back(genTensorSpec("input0", "x1", X1));
    opInfo.push_back(genTensorSpec("input1", "x2", X2));
    opInfo.push_back(genTensorSpec("input2", "bias", BIAS));
    opInfo.push_back(genTensorSpec("input3", "x1_scale", X1_SCALE));
    opInfo.push_back(genTensorSpec("input4", "x2_scale", X2_SCALE));
    opInfo.push_back(genTensorSpec("input5", "y_scale", Y_SCALE));
    opInfo.push_back(genTensorSpec("input6", "x1_offset", X1_OFFSET));
    opInfo.push_back(genTensorSpec("input7", "x2_offset", X2_OFFSET));
    opInfo.push_back(genTensorSpec("input8", "y_offset", Y_OFFSET));
    opInfo.push_back(genTensorSpec("input9", "x2_table", X2_TABLE));
    opInfo.push_back(genTensorSpec("input10", "x3", X3));
    opInfo.push_back(genTensorSpec("output0", "y", Y));

    nlohmann::json jsonResult;
    OpCheckHelper::ToJson(jsonResult, opInfo);
    result = ge::AscendString(jsonResult.dump().c_str());
    return ge::GRAPH_SUCCESS;
}
} // namespace OpCheckHelper

namespace optiling {
ge::graphStatus FqmmOpSelectFormat(const gert::OpCheckContext* context, ge::AscendString& result)
{
    OpCheckHelper::FqmmOpCheckHelper fqmmOpCheckHelper(context);
    fqmmOpCheckHelper.OpSelectFormat(result);
    return ge::GRAPH_SUCCESS;
}

// OpSelectFormat only takes effect when the operator info library's format/unknownShapeFormat
// are empty, so no extra platform gate is needed; the table serves the DAV_RESV
// (supportMmadS8S4) pergroup/perchannel relu scenarios.
IMPL_OP(FusedQuantMatMul).OpSelectFormat(FqmmOpSelectFormat);
} // namespace optiling
