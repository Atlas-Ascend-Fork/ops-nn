/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <complex>
#include <cstdint>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "utils/aicpu_test_utils.h"
#undef private
#undef protected
#include "Eigen/Core"

using namespace aicpu;
using std::string;

namespace {
class TEST_GATHER_ELEMENTS_UT : public testing::Test {};

template <typename T, typename IndexT>
void RunGatherElementsCase(const std::vector<std::vector<int64_t>>& shapes, const std::vector<DataType>& data_types,
                           std::vector<T>& x_data, std::vector<IndexT>& index_data, std::vector<T>& y_data, int64_t dim,
                           uint32_t expect_status, const std::vector<T>& expect_out = {})
{
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "GatherElements", "GatherElements")
        .Input({"x", data_types[0], shapes[0], x_data.data()})
        .Input({"index", data_types[1], shapes[1], index_data.data()})
        .Attr("dim", dim)
        .Output({"y", data_types[2], shapes[2], y_data.data()});
    RUN_KERNEL(node_def, HOST, expect_status);
    if (expect_status == KERNEL_STATUS_OK && !expect_out.empty()) {
        EXPECT_TRUE(CompareResult(y_data.data(), const_cast<T*>(expect_out.data()), expect_out.size()));
    }
}

template <typename T>
void RunBasicInnerAxisInt32Case(DataType dtype)
{
    std::vector<DataType> data_types = {dtype, DT_INT32, dtype};
    std::vector<std::vector<int64_t>> shapes = {{2, 2}, {2, 2}, {2, 2}};
    std::vector<T> x = {static_cast<T>(1), static_cast<T>(2), static_cast<T>(3), static_cast<T>(4)};
    std::vector<int32_t> index = {0, 0, 1, 0};
    std::vector<T> y(4);
    std::vector<T> expect_out = {static_cast<T>(1), static_cast<T>(1), static_cast<T>(4), static_cast<T>(3)};
    RunGatherElementsCase(shapes, data_types, x, index, y, 1, KERNEL_STATUS_OK, expect_out);
}

template <typename T>
void RunBasicNonInnerAxisInt64Case(DataType dtype)
{
    std::vector<DataType> data_types = {dtype, DT_INT64, dtype};
    std::vector<std::vector<int64_t>> shapes = {{1, 2, 2}, {1, 2, 2}, {1, 2, 2}};
    std::vector<T> x = {static_cast<T>(1), static_cast<T>(2), static_cast<T>(3), static_cast<T>(4)};
    std::vector<int64_t> index = {0, 0, 1, 0};
    std::vector<T> y(4);
    std::vector<T> expect_out = {static_cast<T>(1), static_cast<T>(2), static_cast<T>(3), static_cast<T>(2)};
    RunGatherElementsCase(shapes, data_types, x, index, y, 1, KERNEL_STATUS_OK, expect_out);
}

TEST_F(TEST_GATHER_ELEMENTS_UT, InnerAxisInt32AllNumericTypes)
{
    RunBasicInnerAxisInt32Case<int8_t>(DT_INT8);
    RunBasicInnerAxisInt32Case<int16_t>(DT_INT16);
    RunBasicInnerAxisInt32Case<int32_t>(DT_INT32);
    RunBasicInnerAxisInt32Case<int64_t>(DT_INT64);
    RunBasicInnerAxisInt32Case<uint8_t>(DT_UINT8);
    RunBasicInnerAxisInt32Case<uint16_t>(DT_UINT16);
    RunBasicInnerAxisInt32Case<uint32_t>(DT_UINT32);
    RunBasicInnerAxisInt32Case<uint64_t>(DT_UINT64);
    RunBasicInnerAxisInt32Case<Eigen::half>(DT_FLOAT16);
    RunBasicInnerAxisInt32Case<Eigen::bfloat16>(DT_BFLOAT16);
    RunBasicInnerAxisInt32Case<float>(DT_FLOAT);
    RunBasicInnerAxisInt32Case<double>(DT_DOUBLE);
}

TEST_F(TEST_GATHER_ELEMENTS_UT, NonInnerAxisInt64AllNumericTypes)
{
    RunBasicNonInnerAxisInt64Case<int8_t>(DT_INT8);
    RunBasicNonInnerAxisInt64Case<int16_t>(DT_INT16);
    RunBasicNonInnerAxisInt64Case<int32_t>(DT_INT32);
    RunBasicNonInnerAxisInt64Case<int64_t>(DT_INT64);
    RunBasicNonInnerAxisInt64Case<uint8_t>(DT_UINT8);
    RunBasicNonInnerAxisInt64Case<uint16_t>(DT_UINT16);
    RunBasicNonInnerAxisInt64Case<uint32_t>(DT_UINT32);
    RunBasicNonInnerAxisInt64Case<uint64_t>(DT_UINT64);
    RunBasicNonInnerAxisInt64Case<Eigen::half>(DT_FLOAT16);
    RunBasicNonInnerAxisInt64Case<Eigen::bfloat16>(DT_BFLOAT16);
    RunBasicNonInnerAxisInt64Case<float>(DT_FLOAT);
    RunBasicNonInnerAxisInt64Case<double>(DT_DOUBLE);
}

TEST_F(TEST_GATHER_ELEMENTS_UT, BoolInt64Succ)
{
    bool x[4] = {true, false, false, true};
    int64_t index64[4] = {0, 0, 1, 0};
    bool y64[4] = {false, false, false, false};
    bool expect_out[4] = {true, false, false, false};

    auto node64 = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node64.get(), "GatherElements", "GatherElements")
        .Input({"x", DT_BOOL, {1, 2, 2}, x})
        .Input({"index", DT_INT64, {1, 2, 2}, index64})
        .Attr("dim", static_cast<int64_t>(1))
        .Output({"y", DT_BOOL, {1, 2, 2}, y64});
    RUN_KERNEL(node64, HOST, KERNEL_STATUS_OK);
    EXPECT_TRUE(CompareResult(y64, expect_out, 4));
}

TEST_F(TEST_GATHER_ELEMENTS_UT, BoolInt32Succ)
{
    bool x[4] = {true, false, false, true};
    int32_t index32[4] = {0, 0, 1, 0};
    bool y32[4] = {false, false, false, false};
    bool expect_out[4] = {true, false, false, false};

    auto node32 = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node32.get(), "GatherElements", "GatherElements")
        .Input({"x", DT_BOOL, {1, 2, 2}, x})
        .Input({"index", DT_INT32, {1, 2, 2}, index32})
        .Attr("dim", static_cast<int64_t>(1))
        .Output({"y", DT_BOOL, {1, 2, 2}, y32});
    RUN_KERNEL(node32, HOST, KERNEL_STATUS_OK);
    EXPECT_TRUE(CompareResult(y32, expect_out, 4));
}

TEST_F(TEST_GATHER_ELEMENTS_UT, Dim0AndNegativeIndicesSucc)
{
    std::vector<DataType> data_types = {DT_INT64, DT_INT64, DT_INT64};
    std::vector<std::vector<int64_t>> shapes = {{3, 3}, {2, 3}, {2, 3}};
    std::vector<int64_t> x = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<int64_t> index = {-1, -2, 0, -2, 0, 0};
    std::vector<int64_t> y(6);
    std::vector<int64_t> expect_out = {7, 5, 3, 4, 2, 3};
    RunGatherElementsCase(shapes, data_types, x, index, y, 0, KERNEL_STATUS_OK, expect_out);
}

TEST_F(TEST_GATHER_ELEMENTS_UT, NegativeDim3DDoubleSucc)
{
    std::vector<DataType> data_types = {DT_DOUBLE, DT_INT64, DT_DOUBLE};
    std::vector<std::vector<int64_t>> shapes = {{3, 3, 5}, {2, 3, 5}, {2, 3, 5}};
    std::vector<double> x = {44.6226,  -31.5037, 5.0222,  -18.8347, -10.0209, 16.2538,  50.3657,  -39.9804, -88.3112,
                             63.0142,  50.9259,  88.7176, -35.9420, -16.3278, -2.7910,  93.3724,  -67.4437, 32.7028,
                             -60.2097, -57.6040, -7.6197, -15.1743, -43.7598, -14.7956, -80.9400, 22.5548,  27.7860,
                             10.5630,  -20.9826, 8.7588,  3.4904,   35.4808,  -18.5359, -76.3189, -44.4393, -55.0718,
                             -58.1832, 49.2176,  4.8863,  -52.6029, 18.6812,  1.0399,   -9.6017,  -78.3783, 20.9400};
    std::vector<int64_t> index = {0, 1, 2, 0, 2, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1,
                                  1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2};
    std::vector<double> y(30);
    std::vector<double> expect_out = {44.6226,  -67.4437, -18.5359, -18.8347, -44.4393, 16.2538,  50.3657,  -39.9804,
                                      -88.3112, 63.0142,  22.5548,  27.7860,  10.5630,  -20.9826, 8.7588,   93.3724,
                                      35.4808,  -18.5359, -76.3189, -44.4393, 16.2538,  50.3657,  -39.9804, -88.3112,
                                      63.0142,  18.6812,  1.0399,   -9.6017,  -78.3783, 20.9400};
    RunGatherElementsCase(shapes, data_types, x, index, y, -3, KERNEL_STATUS_OK, expect_out);
}

TEST_F(TEST_GATHER_ELEMENTS_UT, DefaultDimAndScalarPromotionSucc)
{
    float x[1] = {42.0f};
    int32_t index[1] = {0};
    float y[1] = {0.0f};
    float expect_out[1] = {42.0f};
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "GatherElements", "GatherElements")
        .Input({"x", DT_FLOAT, {}, x})
        .Input({"index", DT_INT32, {}, index})
        .Output({"y", DT_FLOAT, {}, y});
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_TRUE(CompareResult(y, expect_out, 1));
}

TEST_F(TEST_GATHER_ELEMENTS_UT, EmptyOuterDimSucc)
{
    float x[6] = {1, 2, 3, 4, 5, 6};
    int32_t index[1] = {0};
    float y[1] = {0};
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "GatherElements", "GatherElements")
        .Input({"x", DT_FLOAT, {2, 3}, x})
        .Input({"index", DT_INT32, {0, 3}, index})
        .Attr("dim", static_cast<int64_t>(0))
        .Output({"y", DT_FLOAT, {0, 3}, y});
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(TEST_GATHER_ELEMENTS_UT, EmptyInnerDimSucc)
{
    float x[6] = {1, 2, 3, 4, 5, 6};
    int32_t index[1] = {0};
    float y[1] = {0};
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "GatherElements", "GatherElements")
        .Input({"x", DT_FLOAT, {2, 3}, x})
        .Input({"index", DT_INT32, {2, 0}, index})
        .Attr("dim", static_cast<int64_t>(1))
        .Output({"y", DT_FLOAT, {2, 0}, y});
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
}

TEST_F(TEST_GATHER_ELEMENTS_UT, UnsupportedDtypeFail)
{
    std::vector<std::complex<float>> x = {{1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}, {4.0f, 0.0f}};
    std::vector<int32_t> index32 = {0, 0, 1, 0};
    std::vector<int64_t> index64 = {0, 0, 1, 0};
    std::vector<std::complex<float>> y(4);
    RunGatherElementsCase({{2, 2}, {2, 2}, {2, 2}}, {DT_COMPLEX64, DT_INT32, DT_COMPLEX64}, x, index32, y, 1,
                          KERNEL_STATUS_PARAM_INVALID);
    RunGatherElementsCase({{1, 2, 2}, {1, 2, 2}, {1, 2, 2}}, {DT_COMPLEX64, DT_INT64, DT_COMPLEX64}, x, index64, y, 1,
                          KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_GATHER_ELEMENTS_UT, InvalidParamsFail)
{
    std::vector<int64_t> x32 = {1, 2, 4, 5, 7, 8};
    std::vector<int64_t> idx = {-1, -2, 0, -2, 0, 0};
    std::vector<int64_t> y(6);
    // Non-axis dim out of bounds
    RunGatherElementsCase({{3, 2}, {2, 3}, {2, 3}}, {DT_INT64, DT_INT64, DT_INT64}, x32, idx, y, 0,
                          KERNEL_STATUS_PARAM_INVALID);

    std::vector<int64_t> x33 = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    // Invalid index dtype
    std::vector<float> idx_float = {-1.0f, -2.0f, 0.0f, -2.0f, 0.0f, 0.0f};
    RunGatherElementsCase({{3, 3}, {2, 3}, {2, 3}}, {DT_INT64, DT_FLOAT, DT_INT64}, x33, idx_float, y, 0,
                          KERNEL_STATUS_PARAM_INVALID);

    // Axis out of range
    RunGatherElementsCase({{3, 3}, {2, 3}, {2, 3}}, {DT_INT64, DT_INT64, DT_INT64}, x33, idx, y, 10,
                          KERNEL_STATUS_PARAM_INVALID);

    // Input/output dtype mismatch
    std::vector<int32_t> x_int32 = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    auto mismatch_node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(mismatch_node.get(), "GatherElements", "GatherElements")
        .Input({"x", DT_INT32, {3, 3}, x_int32.data()})
        .Input({"index", DT_INT64, {2, 3}, idx.data()})
        .Attr("dim", static_cast<int64_t>(0))
        .Output({"y", DT_INT64, {2, 3}, y.data()});
    RUN_KERNEL(mismatch_node, HOST, KERNEL_STATUS_PARAM_INVALID);

    // Rank mismatch
    std::vector<int32_t> x1d = {1, 2, 3};
    std::vector<int32_t> y_int32(6);
    RunGatherElementsCase({{3}, {2, 3}, {2, 3}}, {DT_INT32, DT_INT64, DT_INT32}, x1d, idx, y_int32, 0,
                          KERNEL_STATUS_PARAM_INVALID);

    // Index value out of bounds
    std::vector<int64_t> idx_oob = {-30, -2, 0, -2, 20, 0};
    RunGatherElementsCase({{3, 3}, {2, 3}, {2, 3}}, {DT_INT64, DT_INT64, DT_INT64}, x33, idx_oob, y, 0,
                          KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
