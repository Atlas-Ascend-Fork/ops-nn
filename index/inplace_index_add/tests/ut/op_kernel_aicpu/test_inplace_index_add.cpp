/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "Eigen/Core"
#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "cpu_kernel_register.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "utils/aicpu_test_utils.h"
#undef private
#undef protected

namespace {
using aicpu::CpuKernelContext;
using aicpu::CpuKernelRegister;
using aicpu::CpuKernelUtils;
using aicpu::DataType;
using aicpu::DT_BOOL;
using aicpu::DT_COMPLEX64;
using aicpu::DT_DOUBLE;
using aicpu::DT_FLOAT;
using aicpu::DT_FLOAT16;
using aicpu::DT_INT16;
using aicpu::DT_INT32;
using aicpu::DT_INT64;
using aicpu::DT_INT8;
using aicpu::DT_UINT16;
using aicpu::DT_UINT8;
using aicpu::HOST;
using aicpu::KERNEL_STATUS_OK;
using aicpu::KERNEL_STATUS_PARAM_INVALID;
using aicpu::NodeDef;
using aicpu::NodeDefBuilder;
using std::string;

std::shared_ptr<NodeDef> BuildInplaceIndexAddNodeDef(const std::vector<std::vector<int64_t>>& shapes,
                                                     const std::vector<DataType>& dataTypes,
                                                     const std::vector<void*>& datas, int64_t axis,
                                                     bool withAlpha = false)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "InplaceIndexAdd", "InplaceIndexAdd");
    builder.Input({"var", dataTypes[0], shapes[0], datas[0]})
        .Input({"indices", dataTypes[1], shapes[1], datas[1]})
        .Input({"updates", dataTypes[2], shapes[2], datas[2]});
    if (withAlpha) {
        builder.Input({"alpha", dataTypes[3], shapes[3], datas[3]}).Output({"var", dataTypes[4], shapes[4], datas[4]});
    } else {
        builder.Output({"var", dataTypes[3], shapes[3], datas[3]});
    }
    builder.Attr("axis", axis);
    return nodeDef;
}

template <typename T, typename U>
void RunBasicNumericCase(DataType dataDtype, DataType indexDtype)
{
    T var[6] = {T(1), T(2), T(3), T(4), T(5), T(6)};
    U indices[2] = {U(0), U(2)};
    T updates[4] = {T(10), T(20), T(30), T(40)};
    T output[6] = {T(0), T(0), T(0), T(0), T(0), T(0)};

    std::vector<std::vector<int64_t>> shapes = {{3, 2}, {2}, {2, 2}, {3, 2}};
    std::vector<DataType> dtypes = {dataDtype, indexDtype, dataDtype, dataDtype};
    std::vector<void*> datas = {var, indices, updates, output};
    auto nodeDef = BuildInplaceIndexAddNodeDef(shapes, dtypes, datas, 0, false);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    T expectOut[6] = {T(11), T(22), T(3), T(4), T(35), T(46)};
    EXPECT_TRUE(CompareResult<T>(output, expectOut, 6));
}
} // namespace

class TEST_INPLACE_INDEX_ADD_AICPU_UT : public testing::Test {};

TEST_F(TEST_INPLACE_INDEX_ADD_AICPU_UT, ALL_NUMERIC_DTYPES_INT32_AND_INT64_INDICES)
{
    RunBasicNumericCase<int8_t, int32_t>(DT_INT8, DT_INT32);
    RunBasicNumericCase<int16_t, int32_t>(DT_INT16, DT_INT32);
    RunBasicNumericCase<int32_t, int32_t>(DT_INT32, DT_INT32);
    RunBasicNumericCase<int64_t, int32_t>(DT_INT64, DT_INT32);
    RunBasicNumericCase<uint8_t, int32_t>(DT_UINT8, DT_INT32);
    RunBasicNumericCase<Eigen::half, int32_t>(DT_FLOAT16, DT_INT32);
    RunBasicNumericCase<float, int32_t>(DT_FLOAT, DT_INT32);
    RunBasicNumericCase<double, int32_t>(DT_DOUBLE, DT_INT32);

    RunBasicNumericCase<int8_t, int64_t>(DT_INT8, DT_INT64);
    RunBasicNumericCase<int16_t, int64_t>(DT_INT16, DT_INT64);
    RunBasicNumericCase<int32_t, int64_t>(DT_INT32, DT_INT64);
    RunBasicNumericCase<int64_t, int64_t>(DT_INT64, DT_INT64);
    RunBasicNumericCase<uint8_t, int64_t>(DT_UINT8, DT_INT64);
    RunBasicNumericCase<Eigen::half, int64_t>(DT_FLOAT16, DT_INT64);
    RunBasicNumericCase<float, int64_t>(DT_FLOAT, DT_INT64);
    RunBasicNumericCase<double, int64_t>(DT_DOUBLE, DT_INT64);
}

TEST_F(TEST_INPLACE_INDEX_ADD_AICPU_UT, DIM_0D_SCALAR_AND_1D_WITH_ALPHA_CASE)
{
    // 0-D scalar var with repeated index 0 and axis = 0 / -1: self=1, indices=[0,0], updates=[2,3], alpha=1 => 6
    for (int64_t axis : {int64_t{0}, int64_t{-1}}) {
        float var0d[1] = {1.0F};
        int32_t idx0d[2] = {0, 0};
        float upd0d[2] = {2.0F, 3.0F};
        float alpha0d[1] = {1.0F};
        float out0d[1] = {0.0F};
        auto nodeDef = BuildInplaceIndexAddNodeDef({{}, {2}, {2}, {1}, {}},
                                                   {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT, DT_FLOAT},
                                                   {var0d, idx0d, upd0d, alpha0d, out0d}, axis, true);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        EXPECT_FLOAT_EQ(out0d[0], 6.0F);
    }

    // 1-D var with alpha
    float var1d[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    int32_t idx1d[3] = {1, 3, 1};
    float upd1d[3] = {10.0F, 20.0F, 30.0F};
    float alpha1d[1] = {2.0F};
    float out1d[4] = {0.0F};
    {
        auto nodeDef = BuildInplaceIndexAddNodeDef({{4}, {3}, {3}, {1}, {4}},
                                                   {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT, DT_FLOAT},
                                                   {var1d, idx1d, upd1d, alpha1d, out1d}, 0, true);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        float expect[4] = {1.0F, 82.0F, 3.0F, 44.0F};
        EXPECT_TRUE(CompareResult<float>(out1d, expect, 4));
    }
}

TEST_F(TEST_INPLACE_INDEX_ADD_AICPU_UT, DOUBLE_WITH_ALPHA_NEGATIVE_AXIS_AND_DUPLICATES)
{
    double var[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    int32_t indices[3] = {1, 0, 1};
    double updates[6] = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
    double alpha[1] = {2.0};
    double output[6] = {0.0};

    // var shape [2, 3], axis = -1 (=> axis 1), updates shape [2, 3], indices = {1, 0, 1}, alpha = 2.0
    std::vector<std::vector<int64_t>> shapes = {{2, 3}, {3}, {2, 3}, {1}, {2, 3}};
    std::vector<DataType> dtypes = {DT_DOUBLE, DT_INT32, DT_DOUBLE, DT_DOUBLE, DT_DOUBLE};
    std::vector<void*> datas = {var, indices, updates, alpha, output};
    auto nodeDef = BuildInplaceIndexAddNodeDef(shapes, dtypes, datas, -1, true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    // row 0: col0 += 20*2 = 41, col1 += (10+30)*2 = 82, col2 = 3
    // row 1: col0 += 50*2 = 104, col1 += (40+60)*2 = 205, col2 = 6
    double expectOut[6] = {41.0, 82.0, 3.0, 104.0, 205.0, 6.0};
    EXPECT_TRUE(CompareResult<double>(output, expectOut, 6));
}

TEST_F(TEST_INPLACE_INDEX_ADD_AICPU_UT, BOOL_1D_AND_2D_WITH_AND_WITHOUT_ALPHA)
{
    // 1D bool with alpha=false (must not mutate updates)
    bool var[4] = {false, false, true, false};
    int64_t indices[2] = {0, 3};
    bool updates[2] = {true, true};
    bool alpha[1] = {false};
    bool output[4] = {false, false, false, false};
    {
        auto nodeDef = BuildInplaceIndexAddNodeDef({{4}, {2}, {2}, {1}, {4}},
                                                   {DT_BOOL, DT_INT64, DT_BOOL, DT_BOOL, DT_BOOL},
                                                   {var, indices, updates, alpha, output}, 0, true);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        bool expectOut[4] = {false, false, true, false};
        bool expectUpd[2] = {true, true};
        EXPECT_TRUE(CompareResult<bool>(output, expectOut, 4));
        EXPECT_TRUE(CompareResult<bool>(updates, expectUpd, 2));
    }

    // 2D bool with alpha=false (multi-D branch must not mutate updates)
    bool var2dAlpha[4] = {false, true, false, false};
    int32_t idx2dAlpha[1] = {0};
    bool upd2dAlpha[2] = {true, true};
    bool alpha2d[1] = {false};
    bool out2dAlpha[4] = {false, false, false, false};
    {
        auto nodeDef = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 2}, {1}, {2, 2}},
                                                   {DT_BOOL, DT_INT32, DT_BOOL, DT_BOOL, DT_BOOL},
                                                   {var2dAlpha, idx2dAlpha, upd2dAlpha, alpha2d, out2dAlpha}, 0, true);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        bool expect2dAlpha[4] = {false, true, false, false};
        bool expectUpd2d[2] = {true, true};
        EXPECT_TRUE(CompareResult<bool>(out2dAlpha, expect2dAlpha, 4));
        EXPECT_TRUE(CompareResult<bool>(upd2dAlpha, expectUpd2d, 2));
    }

    // 2D bool without alpha
    bool var2d[4] = {false, false, false, true};
    int32_t idx2d[1] = {0};
    bool upd2d[2] = {true, false};
    bool out2d[4] = {false, false, false, false};
    {
        auto nodeDef = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 2}, {2, 2}}, {DT_BOOL, DT_INT32, DT_BOOL, DT_BOOL},
                                                   {var2d, idx2d, upd2d, out2d}, 0, false);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        bool expect2d[4] = {true, false, false, true};
        EXPECT_TRUE(CompareResult<bool>(out2d, expect2d, 4));
    }
}

TEST_F(TEST_INPLACE_INDEX_ADD_AICPU_UT, EMPTY_UPDATES_PRESERVES_VAR)
{
    // Numeric multi-D empty updates: var=[2,3], indices=[0], updates=[0,3], axis=0
    {
        float var[6] = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
        float output[6] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
        auto nodeDef = BuildInplaceIndexAddNodeDef({{2, 3}, {0}, {0, 3}, {2, 3}},
                                                   {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT},
                                                   {var, nullptr, nullptr, output}, 0, false);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        EXPECT_TRUE(CompareResult<float>(output, var, 6));
    }
    // Bool multi-D empty updates: var=[2,3], indices=[0], updates=[0,3], axis=0
    {
        bool var[6] = {true, false, true, false, true, false};
        bool output[6] = {false, false, false, false, false, false};
        auto nodeDef = BuildInplaceIndexAddNodeDef({{2, 3}, {0}, {0, 3}, {2, 3}}, {DT_BOOL, DT_INT32, DT_BOOL, DT_BOOL},
                                                   {var, nullptr, nullptr, output}, 0, false);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        EXPECT_TRUE(CompareResult<bool>(output, var, 6));
    }
}

TEST_F(TEST_INPLACE_INDEX_ADD_AICPU_UT, LARGE_PARALLEL_AND_DUPLICATES)
{
    constexpr int64_t rows = 256;
    constexpr int64_t cols = 64;
    std::vector<float> var(rows * cols, 1.0F);
    std::vector<int32_t> indices(rows + 4);
    for (int64_t i = 0; i < rows; ++i) {
        indices[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    indices[rows] = 0;
    indices[rows + 1] = 1;
    indices[rows + 2] = 0;
    indices[rows + 3] = rows - 1;

    std::vector<float> updates((rows + 4) * cols, 2.0F);
    std::vector<float> output(rows * cols, 0.0F);

    std::vector<std::vector<int64_t>> shapes = {{rows, cols}, {rows + 4}, {rows + 4, cols}, {rows, cols}};
    std::vector<DataType> dtypes = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    std::vector<void*> datas = {var.data(), indices.data(), updates.data(), output.data()};
    auto nodeDef = BuildInplaceIndexAddNodeDef(shapes, dtypes, datas, 0, false);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);

    for (int64_t c = 0; c < cols; ++c) {
        EXPECT_FLOAT_EQ(output[static_cast<size_t>(c)], 7.0F);                     // row 0: 1 + 2 + 2 + 2
        EXPECT_FLOAT_EQ(output[static_cast<size_t>(cols + c)], 5.0F);              // row 1: 1 + 2 + 2
        EXPECT_FLOAT_EQ(output[static_cast<size_t>(2 * cols + c)], 3.0F);          // row 2: 1 + 2
        EXPECT_FLOAT_EQ(output[static_cast<size_t>((rows - 1) * cols + c)], 5.0F); // last row: 1 + 2 + 2
    }
}

TEST_F(TEST_INPLACE_INDEX_ADD_AICPU_UT, INVALID_PARAMS_REJECTED)
{
    float var[4] = {1.0F, 2.0F, 3.0F, 4.0F};
    int32_t okIndices[1] = {0};
    float updates[2] = {1.0F, 1.0F};
    float output[4] = {0.0F};

    // Unsupported dtype
    {
        auto nodeDtype = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 2}, {2, 2}},
                                                     {DT_UINT16, DT_INT32, DT_UINT16, DT_UINT16},
                                                     {var, okIndices, updates, output}, 0, false);
        RUN_KERNEL(nodeDtype, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    // Unsupported indices dtype
    {
        auto nodeIdxDtype = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 2}, {2, 2}},
                                                        {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT},
                                                        {var, okIndices, updates, output}, 0, false);
        RUN_KERNEL(nodeIdxDtype, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    // Var/updates dtype mismatch
    {
        auto nodeMismatch = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 2}, {2, 2}},
                                                        {DT_FLOAT, DT_INT32, DT_INT32, DT_FLOAT},
                                                        {var, okIndices, updates, output}, 0, false);
        RUN_KERNEL(nodeMismatch, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    // Shape mismatch along non-axis dim
    {
        float badUpd[3] = {1.0F, 1.0F, 1.0F};
        auto nodeShape = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 3}, {2, 2}},
                                                     {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT},
                                                     {var, okIndices, badUpd, output}, 0, false);
        RUN_KERNEL(nodeShape, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    // Axis out of range
    {
        auto nodeAxis = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 2}, {2, 2}},
                                                    {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT},
                                                    {var, okIndices, updates, output}, 3, false);
        RUN_KERNEL(nodeAxis, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    // Indices count != updates dim size along axis
    {
        int32_t twoIdx[2] = {0, 1};
        auto nodeCount = BuildInplaceIndexAddNodeDef({{2, 2}, {2}, {1, 2}, {2, 2}},
                                                     {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT},
                                                     {var, twoIdx, updates, output}, 0, false);
        RUN_KERNEL(nodeCount, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    // Index out of bounds (upper bound)
    {
        int32_t oobIdx[1] = {2};
        auto nodeOob = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 2}, {2, 2}},
                                                   {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT},
                                                   {var, oobIdx, updates, output}, 0, false);
        RUN_KERNEL(nodeOob, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    // Index out of bounds (negative) in bool branch
    {
        bool varB[4] = {false, false, false, false};
        int32_t negIdx[1] = {-1};
        bool updB[2] = {true, true};
        bool outB[4] = {false, false, false, false};
        auto nodeNeg = BuildInplaceIndexAddNodeDef({{2, 2}, {1}, {1, 2}, {2, 2}}, {DT_BOOL, DT_INT32, DT_BOOL, DT_BOOL},
                                                   {varB, negIdx, updB, outB}, 0, false);
        RUN_KERNEL(nodeNeg, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    // 0-D scalar index out of bounds (only index 0 is valid)
    {
        float var0d[1] = {1.0F};
        int32_t oob0d[1] = {1};
        float upd0d[1] = {2.0F};
        float out0d[1] = {0.0F};
        auto nodeOob0d = BuildInplaceIndexAddNodeDef({{}, {1}, {1}, {}}, {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT},
                                                     {var0d, oob0d, upd0d, out0d}, 0, false);
        RUN_KERNEL(nodeOob0d, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
}
