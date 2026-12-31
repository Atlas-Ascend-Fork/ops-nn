/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <complex>
#include <limits>
#include <string>
#include <vector>
#include "gtest/gtest.h"
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

namespace {
using namespace aicpu;
using std::string;
using Shape = std::vector<int64_t>;

struct ScatterInputs {
    Shape varShape = {3};
    Shape indexShape = {2};
    Shape updateShape = {2};
    DataType varType = DT_FLOAT;
    DataType indexType = DT_INT64;
    DataType updateType = DT_FLOAT;
    int64_t axis = 0;
};

void RunScatter(const ScatterInputs& inputs, void* var, void* indices, void* updates,
                uint32_t expected = KERNEL_STATUS_OK, void* output = nullptr)
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "ScatterAddWithAxis", "ScatterAddWithAxis")
        .Input({"var", inputs.varType, inputs.varShape, var})
        .Input({"indices", inputs.indexType, inputs.indexShape, indices})
        .Input({"updates", inputs.updateType, inputs.updateShape, updates})
        .Attr("axis", inputs.axis)
        .Output({"var", inputs.varType, inputs.varShape, output == nullptr ? var : output});
    RUN_KERNEL(node, HOST, expected);
}

TEST(ScatterAddWithAxis, NegativeAxisRepeatedAndNegativeIndices)
{
    std::array<float, 6> var = {10, 20, 30, 40, 50, 60};
    int64_t indices[] = {1, 1, -1, -3, 2, 2};
    float updates[] = {1, 2, 3, 4, 5, 6};
    RunScatter({{2, 3}, {2, 3}, {2, 3}, DT_FLOAT, DT_INT64, DT_FLOAT, -1}, var.data(), indices, updates);
    EXPECT_EQ(var, (std::array<float, 6>{10, 23, 33, 44, 50, 71}));
}

TEST(ScatterAddWithAxis, SeparateOutputPreservesInput)
{
    std::array<float, 3> var = {10, 20, 30};
    std::array<float, 3> output = {-1, -1, -1};
    int64_t indices[] = {1, 1, -1};
    float updates[] = {1, 2, 3};
    RunScatter({{3}, {3}, {3}}, var.data(), indices, updates, KERNEL_STATUS_OK, output.data());
    EXPECT_EQ(var, (std::array<float, 3>{10, 20, 30}));
    EXPECT_EQ(output, (std::array<float, 3>{10, 23, 33}));
}

TEST(ScatterAddWithAxis, DifferentStridesAndInt32Indices)
{
    std::array<int32_t, 6> var = {10, 20, 30, 40, 50, 60};
    int32_t indices[] = {1, 0, 0, 0, 1, 1};
    int32_t updates[] = {1, 2, 99, 3, 4, 99, 5, 6, 99};
    RunScatter({{2, 3}, {3, 2}, {3, 3}, DT_INT32, DT_INT32, DT_INT32, -2}, var.data(), indices, updates);
    EXPECT_EQ(var, (std::array<int32_t, 6>{13, 26, 30, 46, 56, 60}));
}

TEST(ScatterAddWithAxis, Int32UpperBoundWraps)
{
    int32_t var = std::numeric_limits<int32_t>::max();
    int32_t index = 0;
    int32_t update = 1;
    RunScatter({{1}, {1}, {1}, DT_INT32, DT_INT32, DT_INT32}, &var, &index, &update);
    EXPECT_EQ(var, std::numeric_limits<int32_t>::min());
}

TEST(ScatterAddWithAxis, Int32LowerBoundWraps)
{
    int32_t var = std::numeric_limits<int32_t>::min();
    int32_t index = 0;
    int32_t update = -1;
    RunScatter({{1}, {1}, {1}, DT_INT32, DT_INT32, DT_INT32}, &var, &index, &update);
    EXPECT_EQ(var, std::numeric_limits<int32_t>::max());
}

template <typename T>
void CheckRepeatedIndexWrap(DataType dtype)
{
    constexpr T initial = std::numeric_limits<T>::max() - 1;
    T var = initial;
    T output = 0;
    int64_t indices[] = {0, 0};
    T updates[] = {1, 1};
    RunScatter({{1}, {2}, {2}, dtype, DT_INT64, dtype}, &var, indices, updates, KERNEL_STATUS_OK, &output);
    EXPECT_EQ(output, std::numeric_limits<T>::min());
    EXPECT_EQ(var, initial);
}

TEST(ScatterAddWithAxis, RepeatedIndicesWrapSignedIntegers)
{
    CheckRepeatedIndexWrap<int8_t>(DT_INT8);
    CheckRepeatedIndexWrap<int16_t>(DT_INT16);
    CheckRepeatedIndexWrap<int32_t>(DT_INT32);
    CheckRepeatedIndexWrap<int64_t>(DT_INT64);
}

TEST(ScatterAddWithAxis, MiddleAxisWithUnequalExtents)
{
    std::array<float, 12> var = {};
    int32_t indices[] = {1, 0, -1, 1, 0, -2, 0, 0};
    float updates[] = {1, 2, 99, 3, 4, 99, 5, 6, 99, 7, 8, 99};
    RunScatter({{2, 2, 3}, {2, 2, 2}, {2, 2, 3}, DT_FLOAT, DT_INT32, DT_FLOAT, 1}, var.data(), indices, updates);
    EXPECT_EQ(var, (std::array<float, 12>{0, 2, 0, 4, 4, 0, 12, 14, 0, 0, 0, 0}));
}

TEST(ScatterAddWithAxis, MissingAxis)
{
    float var[] = {1};
    int32_t index[] = {0};
    float update[] = {2};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node.get(), "ScatterAddWithAxis", "ScatterAddWithAxis")
        .Input({"var", DT_FLOAT, {1}, var})
        .Input({"indices", DT_INT32, {1}, index})
        .Input({"updates", DT_FLOAT, {1}, update})
        .Output({"var", DT_FLOAT, {1}, var});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(ScatterAddWithAxis, EmptyIndices)
{
    std::array<float, 3> var = {10, 20, 30};
    int64_t index = 0;
    float update = 1;
    RunScatter({{3}, {0}, {0}}, var.data(), &index, &update);
    EXPECT_EQ(var, (std::array<float, 3>{10, 20, 30}));
    std::array<float, 3> output = {};
    RunScatter({{3}, {0}, {0}}, var.data(), &index, &update, KERNEL_STATUS_OK, output.data());
    EXPECT_EQ(output, var);
}

template <typename T>
void CheckType(DataType dtype)
{
    T var[] = {T(1), T(2), T(3)};
    int64_t indices[] = {-1, 0};
    T updates[] = {T(2), T(1)};
    RunScatter({{3}, {2}, {2}, dtype, DT_INT64, dtype}, var, indices, updates);
    EXPECT_EQ(var[0], T(2));
    EXPECT_EQ(var[1], T(2));
    EXPECT_EQ(var[2], T(5));
}

TEST(ScatterAddWithAxis, KernelDataTypes)
{
    CheckType<Eigen::half>(DT_FLOAT16);
    CheckType<Eigen::bfloat16>(DT_BFLOAT16);
    CheckType<int8_t>(DT_INT8);
    CheckType<uint8_t>(DT_UINT8);
    CheckType<double>(DT_DOUBLE);
    CheckType<int16_t>(DT_INT16);
    CheckType<int64_t>(DT_INT64);
    CheckType<uint16_t>(DT_UINT16);
    CheckType<uint32_t>(DT_UINT32);
    CheckType<uint64_t>(DT_UINT64);
    CheckType<std::complex<float>>(DT_COMPLEX64);
    CheckType<std::complex<double>>(DT_COMPLEX128);
}

TEST(ScatterAddWithAxis, BoolAccumulation)
{
    bool var[] = {false, true, false};
    int64_t indices[] = {0, 1};
    bool updates[] = {true, true};
    RunScatter({{3}, {2}, {2}, DT_BOOL, DT_INT64, DT_BOOL}, var, indices, updates);
    EXPECT_TRUE(var[0]);
    EXPECT_TRUE(var[1]);
    EXPECT_FALSE(var[2]);
}

TEST(ScatterAddWithAxis, IndexBoundsAndNoInt64Truncation)
{
    for (const int64_t index : std::array<int64_t, 3>{-4, 3, 1LL << 32}) {
        std::array<float, 3> var = {1, 2, 3};
        int64_t indices[] = {index, 0};
        float updates[] = {1, 2};
        RunScatter({}, var.data(), indices, updates, KERNEL_STATUS_PARAM_INVALID);
        EXPECT_EQ(var, (std::array<float, 3>{1, 2, 3}));
    }
}

TEST(ScatterAddWithAxis, LateInvalidIndexDoesNotWrite)
{
    std::array<float, 3> var = {10, 20, 30};
    std::array<float, 3> output = {-1, -1, -1};
    int32_t indices[] = {1, 3};
    float updates[] = {1, 2};
    const ScatterInputs inputs = {{3}, {2}, {2}, DT_FLOAT, DT_INT32, DT_FLOAT};
    RunScatter(inputs, var.data(), indices, updates, KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(var, (std::array<float, 3>{10, 20, 30}));
    RunScatter(inputs, var.data(), indices, updates, KERNEL_STATUS_PARAM_INVALID, output.data());
    EXPECT_EQ(var, (std::array<float, 3>{10, 20, 30}));
    EXPECT_EQ(output, (std::array<float, 3>{-1, -1, -1}));
}

TEST(ScatterAddWithAxis, InvalidOutputShapeTypeOrCapacity)
{
    auto check = [](const Shape& shape, DataType type, uint64_t bytes) {
        std::array<float, 3> var = {10, 20, 30};
        std::array<float, 3> output = {-1, -1, -1};
        int64_t index = 1;
        float update = 2;
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(node.get(), "ScatterAddWithAxis", "ScatterAddWithAxis")
            .Input({"var", DT_FLOAT, {3}, var.data()})
            .Input({"indices", DT_INT64, {1}, &index})
            .Input({"updates", DT_FLOAT, {1}, &update})
            .Attr("axis", int64_t{0})
            .Output({"var", type, shape, output.data()});
        CpuKernelContext ctx(HOST);
        ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
        ctx.Output(0)->SetDataSize(bytes);
        EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
        EXPECT_EQ(var, (std::array<float, 3>{10, 20, 30}));
        EXPECT_EQ(output, (std::array<float, 3>{-1, -1, -1}));
    };
    check({2}, DT_FLOAT, 2 * sizeof(float));
    check({1, 3}, DT_FLOAT, 3 * sizeof(float));
    check({3}, DT_INT32, 3 * sizeof(int32_t));
    check({3}, DT_FLOAT, 2 * sizeof(float));
}

void CheckInvalid(const ScatterInputs& inputs)
{
    float var[6] = {};
    int64_t indices[6] = {};
    float updates[6] = {};
    RunScatter(inputs, var, indices, updates, KERNEL_STATUS_PARAM_INVALID);
}

TEST(ScatterAddWithAxis, InvalidShapesAndAxis)
{
    CheckInvalid({{3}, {1, 2}, {2}});
    CheckInvalid({{3}, {2}, {1, 2}});
    CheckInvalid({{3}, {2}, {1}});
    CheckInvalid({{2, 2}, {2, 3}, {2, 3}});
    CheckInvalid({{3}, {2}, {2}, DT_FLOAT, DT_INT64, DT_FLOAT, 1});
    CheckInvalid({{3}, {2}, {2}, DT_FLOAT, DT_INT64, DT_FLOAT, -2});
}

TEST(ScatterAddWithAxis, InvalidDataTypes)
{
    CheckInvalid({{3}, {2}, {2}, DT_FLOAT, DT_FLOAT, DT_FLOAT});
    CheckInvalid({{3}, {2}, {2}, DT_FLOAT, DT_INT64, DT_INT32});
    CheckInvalid({{3}, {2}, {2}, DT_STRING, DT_INT64, DT_STRING});
}
} // namespace
