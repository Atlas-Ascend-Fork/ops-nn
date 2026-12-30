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
using aicpu::DT_UINT32;
using aicpu::DT_UINT64;
using aicpu::DT_UINT8;
using aicpu::HOST;
using aicpu::KERNEL_STATUS_INNER_ERROR;
using aicpu::KERNEL_STATUS_OK;
using aicpu::KERNEL_STATUS_PARAM_INVALID;
using aicpu::NodeDef;
using aicpu::NodeDefBuilder;
using std::string;

std::shared_ptr<NodeDef> BuildNonZeroNodeDef(const std::vector<std::vector<int64_t>>& shapes,
                                             const std::vector<DataType>& dataTypes, const std::vector<void*>& datas,
                                             bool transpose, DataType attrDtype, bool withDtypeAttr = true)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "NonZero", "NonZero");
    builder.Input({"x", dataTypes[0], shapes[0], datas[0]})
        .Output({"y", dataTypes[1], shapes[1], datas[1]})
        .Attr("transpose", transpose);
    if (withDtypeAttr) {
        builder.Attr("dtype", attrDtype);
    }
    return nodeDef;
}

template <typename T>
void RunBasicNonZeroCase(DataType aicpuType)
{
    std::vector<DataType> dataTypes = {aicpuType, DT_INT64};
    T input[4] = {T(1), T(1), T(1), T(0)};
    int64_t output[6] = {0};
    std::vector<std::vector<int64_t>> shapes = {{2, 2}, {3, 2}};
    std::vector<void*> datas = {static_cast<void*>(input), static_cast<void*>(output)};
    auto nodeDef = BuildNonZeroNodeDef(shapes, dataTypes, datas, false, DT_INT64, false);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    int64_t expectOut[6] = {0, 0, 0, 1, 1, 0};
    EXPECT_TRUE(CompareResult<int64_t>(output, expectOut, 6));
}
} // namespace

class TEST_NONZERO_AICPU_UT : public testing::Test {};

TEST_F(TEST_NONZERO_AICPU_UT, ALL_SUPPORTED_INPUT_DTYPES)
{
    RunBasicNonZeroCase<bool>(DT_BOOL);
    RunBasicNonZeroCase<int8_t>(DT_INT8);
    RunBasicNonZeroCase<int16_t>(DT_INT16);
    RunBasicNonZeroCase<int32_t>(DT_INT32);
    RunBasicNonZeroCase<int64_t>(DT_INT64);
    RunBasicNonZeroCase<uint8_t>(DT_UINT8);
    RunBasicNonZeroCase<uint16_t>(DT_UINT16);
    RunBasicNonZeroCase<uint32_t>(DT_UINT32);
    RunBasicNonZeroCase<uint64_t>(DT_UINT64);
    RunBasicNonZeroCase<Eigen::half>(DT_FLOAT16);
    RunBasicNonZeroCase<float>(DT_FLOAT);
    RunBasicNonZeroCase<double>(DT_DOUBLE);
}

TEST_F(TEST_NONZERO_AICPU_UT, OUTPUT_INT32_AND_TRANSPOSE)
{
    int32_t input[6] = {0, 1, 2, 0, 3, 0};
    int32_t output[6] = {0};
    std::vector<DataType> dataTypes = {DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{2, 3}, {2, 3}};
    std::vector<void*> datas = {static_cast<void*>(input), static_cast<void*>(output)};
    auto nodeDef = BuildNonZeroNodeDef(shapes, dataTypes, datas, true, DT_INT32, true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    int32_t expectOut[6] = {0, 0, 1, 1, 2, 1};
    EXPECT_TRUE(CompareResult<int32_t>(output, expectOut, 6));
}

TEST_F(TEST_NONZERO_AICPU_UT, OUTPUT_INT32_NO_TRANSPOSE)
{
    int32_t input[4] = {1, 1, 1, 0};
    int32_t output[6] = {0};
    std::vector<DataType> dataTypes = {DT_INT32, DT_INT32};
    std::vector<std::vector<int64_t>> shapes = {{2, 2}, {3, 2}};
    std::vector<void*> datas = {static_cast<void*>(input), static_cast<void*>(output)};
    auto nodeDef = BuildNonZeroNodeDef(shapes, dataTypes, datas, false, DT_INT32, true);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    int32_t expectOut[6] = {0, 0, 0, 1, 1, 0};
    EXPECT_TRUE(CompareResult<int32_t>(output, expectOut, 6));
}

TEST_F(TEST_NONZERO_AICPU_UT, MULTIDIM_1D_TO_8D)
{
    std::vector<int32_t> input = {0, 1, 2, 0, 3, 0, 6, 7};
    {
        int64_t output[5] = {0};
        auto nodeDef = BuildNonZeroNodeDef({{8}, {5, 1}}, {DT_INT32, DT_INT64}, {input.data(), output}, false,
                                           DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        int64_t expect[5] = {1, 2, 4, 6, 7};
        EXPECT_TRUE(CompareResult<int64_t>(output, expect, 5));
    }
    {
        int64_t output[15] = {0};
        auto nodeDef = BuildNonZeroNodeDef({{2, 2, 2}, {5, 3}}, {DT_INT32, DT_INT64}, {input.data(), output}, false,
                                           DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        int64_t expect[15] = {0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1};
        EXPECT_TRUE(CompareResult<int64_t>(output, expect, 15));
    }
    {
        int64_t output[20] = {0};
        auto nodeDef = BuildNonZeroNodeDef({{2, 1, 2, 2}, {5, 4}}, {DT_INT32, DT_INT64}, {input.data(), output}, false,
                                           DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        int64_t expect[20] = {0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1};
        EXPECT_TRUE(CompareResult<int64_t>(output, expect, 20));
    }
    {
        int64_t output[40] = {0};
        auto nodeDef = BuildNonZeroNodeDef({{2, 1, 1, 2, 1, 1, 2, 1}, {5, 8}}, {DT_INT32, DT_INT64},
                                           {input.data(), output}, false, DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
        int64_t expect[40] = {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0,
                              0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0};
        EXPECT_TRUE(CompareResult<int64_t>(output, expect, 40));
    }
}

TEST_F(TEST_NONZERO_AICPU_UT, PARALLEL_LARGE_TENSOR)
{
    constexpr int64_t rows = 64;
    constexpr int64_t cols = 32;
    constexpr int64_t total = rows * cols;
    std::vector<double> input(static_cast<size_t>(total), 1.5);
    std::vector<int64_t> output(static_cast<size_t>(total * 2), 0);
    auto nodeDef = BuildNonZeroNodeDef({{rows, cols}, {total, 2}}, {DT_DOUBLE, DT_INT64}, {input.data(), output.data()},
                                       false, DT_INT64);
    RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            size_t idx = static_cast<size_t>((r * cols + c) * 2);
            EXPECT_EQ(output[idx], r);
            EXPECT_EQ(output[idx + 1], c);
        }
    }
}

TEST_F(TEST_NONZERO_AICPU_UT, EMPTY_AND_ALL_ZERO_TENSOR)
{
    int64_t output[4] = {0};
    {
        auto nodeDef = BuildNonZeroNodeDef({{0}, {0, 1}}, {DT_INT8, DT_INT64}, {nullptr, output}, false, DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    }
    {
        auto nodeDef = BuildNonZeroNodeDef({{2, 0, 3}, {0, 3}}, {DT_INT32, DT_INT64}, {nullptr, output}, false,
                                           DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    }
    {
        float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        auto nodeDef = BuildNonZeroNodeDef({{2, 2}, {0, 2}}, {DT_FLOAT, DT_INT64}, {zeros, output}, false, DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_OK);
    }
}

TEST_F(TEST_NONZERO_AICPU_UT, INVALID_DTYPE_AND_RANK)
{
    int32_t input[2] = {1, 2};
    int64_t output[4] = {0};
    {
        auto nodeDef = BuildNonZeroNodeDef({{2}, {2, 1}}, {DT_COMPLEX64, DT_INT64}, {input, output}, false, DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_INNER_ERROR);
    }
    {
        auto nodeDef = BuildNonZeroNodeDef({{2}, {2, 1}}, {DT_INT32, DT_INT64}, {input, output}, false, DT_FLOAT);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_PARAM_INVALID);
    }
    {
        std::vector<int64_t> rank9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
        auto nodeDef = BuildNonZeroNodeDef({rank9, {2, 9}}, {DT_INT32, DT_INT64}, {input, output}, false, DT_INT64);
        RUN_KERNEL(nodeDef, HOST, KERNEL_STATUS_INNER_ERROR);
    }
}
