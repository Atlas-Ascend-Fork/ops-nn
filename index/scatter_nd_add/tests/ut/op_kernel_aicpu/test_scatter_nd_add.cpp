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
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include "gtest/gtest.h"
#ifndef private
#define private public
#define protected public
#endif
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#undef private
#undef protected
#include "Eigen/Dense"

using namespace std;
using namespace aicpu;

class TEST_SCATTER_ND_ADD_UT : public testing::Test {};

auto CreateScatterNdAddNodeDef(const vector<vector<int64_t>>& shapes, const vector<DataType>& data_types,
                               const vector<void*>& datas) -> decltype(CpuKernelUtils::CreateNodeDef())
{
    auto node_def = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder(node_def.get(), "ScatterNdAdd", "ScatterNdAdd")
        .Input({"var", data_types[0], shapes[0], datas[0]})
        .Input({"indices", data_types[1], shapes[1], datas[1]})
        .Input({"updates", data_types[2], shapes[2], datas[2]})
        .Output({"var", data_types[3], shapes[3], datas[3]});
    return node_def;
}

template <typename T>
uint64_t ShapeSize(const vector<int64_t>& shape)
{
    // A rank-0 tensor is a scalar and still contains one element.
    return shape.empty() ? 1 : std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<int64_t>());
}

template <typename T, typename Index>
void RunScatterNdAddKernel(const vector<vector<int64_t>>& shapes, const vector<DataType>& data_types,
                           const T* input_var, const Index* input_indices, const T* input_updates,
                           const T* expect_output)
{
    const uint64_t var_size = ShapeSize<T>(shapes[0]);
    const uint64_t indices_size = ShapeSize<Index>(shapes[1]);
    const uint64_t updates_size = ShapeSize<T>(shapes[2]);
    const uint64_t output_size = ShapeSize<T>(shapes[3]);

    auto var_data = std::make_unique<T[]>(var_size);
    auto indices_data = std::make_unique<Index[]>(indices_size);
    auto updates_data = std::make_unique<T[]>(updates_size);
    auto output_data = std::make_unique<T[]>(output_size);
    auto expect = std::make_unique<T[]>(output_size);

    for (uint64_t i = 0; i < var_size; ++i) {
        var_data[i] = input_var[i];
    }
    for (uint64_t i = 0; i < indices_size; ++i) {
        indices_data[i] = input_indices[i];
    }
    for (uint64_t i = 0; i < updates_size; ++i) {
        updates_data[i] = input_updates[i];
    }
    for (uint64_t i = 0; i < output_size; ++i) {
        output_data[i] = T();
        expect[i] = expect_output[i];
    }

    vector<void*> datas = {static_cast<void*>(var_data.get()), static_cast<void*>(indices_data.get()),
                           static_cast<void*>(updates_data.get()), static_cast<void*>(output_data.get())};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);

    EXPECT_TRUE(CompareResult(output_data.get(), expect.get(), output_size));
}

template <typename T, typename Index>
void RunScatterNdAddInplaceKernel(const vector<vector<int64_t>>& shapes, const vector<DataType>& data_types,
                                  const T* input_var, const Index* input_indices, const T* input_updates,
                                  const T* expect_output)
{
    const uint64_t var_size = ShapeSize<T>(shapes[0]);
    const uint64_t indices_size = ShapeSize<Index>(shapes[1]);
    const uint64_t updates_size = ShapeSize<T>(shapes[2]);

    auto var_data = std::make_unique<T[]>(var_size);
    auto indices_data = std::make_unique<Index[]>(indices_size);
    auto updates_data = std::make_unique<T[]>(updates_size);
    auto expect = std::make_unique<T[]>(var_size);

    for (uint64_t i = 0; i < var_size; ++i) {
        var_data[i] = input_var[i];
        expect[i] = expect_output[i];
    }
    for (uint64_t i = 0; i < indices_size; ++i) {
        indices_data[i] = input_indices[i];
    }
    for (uint64_t i = 0; i < updates_size; ++i) {
        updates_data[i] = input_updates[i];
    }

    vector<void*> datas = {static_cast<void*>(var_data.get()), static_cast<void*>(indices_data.get()),
                           static_cast<void*>(updates_data.get()), static_cast<void*>(var_data.get())};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);

    EXPECT_TRUE(CompareResult(var_data.get(), expect.get(), var_size));
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_FLOAT_INT32_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4, 1}, {4}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[4] = {4, 3, 1, 7};
    float input_updates[4] = {9, 10, 11, 12};
    float expect_output[8] = {1, 13, 3, 14, 14, 6, 7, 20};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_DOUBLE_INT64_SUCC)
{
    vector<DataType> data_types = {DT_DOUBLE, DT_INT64, DT_DOUBLE, DT_DOUBLE};
    vector<vector<int64_t>> shapes = {{2, 3}, {2, 1}, {2, 3}, {2, 3}};
    double input_var[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    int64_t input_indices[2] = {0, 1};
    double input_updates[6] = {1.5, 2.5, 3.5, 4.5, 5.5, 6.5};
    double expect_output[6] = {2.5, 4.5, 6.5, 8.5, 10.5, 12.5};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_FLOAT16_INT32_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT16, DT_INT32, DT_FLOAT16, DT_FLOAT16};
    vector<vector<int64_t>> shapes = {{4}, {2, 1}, {2}, {4}};
    Eigen::half input_var[4] = {Eigen::half(1.0f), Eigen::half(2.0f), Eigen::half(3.0f), Eigen::half(4.0f)};
    int32_t input_indices[2] = {0, 2};
    Eigen::half input_updates[2] = {Eigen::half(1.5f), Eigen::half(2.5f)};
    Eigen::half expect_output[4] = {Eigen::half(2.5f), Eigen::half(2.0f), Eigen::half(5.5f), Eigen::half(4.0f)};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_INT32_INT64_SUCC)
{
    vector<DataType> data_types = {DT_INT32, DT_INT64, DT_INT32, DT_INT32};
    vector<vector<int64_t>> shapes = {{4}, {2, 1}, {2}, {4}};
    int32_t input_var[4] = {1, 2, 3, 4};
    int64_t input_indices[2] = {1, 3};
    int32_t input_updates[2] = {10, 20};
    int32_t expect_output[4] = {1, 12, 3, 24};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_COMPLEX128_INT32_SUCC)
{
    using Complex128 = std::complex<double>;
    vector<DataType> data_types = {DT_COMPLEX128, DT_INT32, DT_COMPLEX128, DT_COMPLEX128};
    vector<vector<int64_t>> shapes = {{3}, {2, 1}, {2}, {3}};
    Complex128 input_var[3] = {Complex128(1.0, 1.0), Complex128(2.0, 2.0), Complex128(3.0, 3.0)};
    int32_t input_indices[2] = {0, 2};
    Complex128 input_updates[2] = {Complex128(1.0, 2.0), Complex128(3.0, 4.0)};
    Complex128 var_data[3] = {input_var[0], input_var[1], input_var[2]};
    Complex128 output_data[3] = {Complex128(), Complex128(), Complex128()};
    vector<void*> datas = {static_cast<void*>(var_data), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output_data)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_DOUBLE_EQ(output_data[0].real(), 2.0);
    EXPECT_DOUBLE_EQ(output_data[0].imag(), 3.0);
    EXPECT_DOUBLE_EQ(output_data[1].real(), 2.0);
    EXPECT_DOUBLE_EQ(output_data[1].imag(), 2.0);
    EXPECT_DOUBLE_EQ(output_data[2].real(), 6.0);
    EXPECT_DOUBLE_EQ(output_data[2].imag(), 7.0);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_COMPLEX64_INT32_SUCC)
{
    using Complex64 = std::complex<float>;
    vector<DataType> data_types = {DT_COMPLEX64, DT_INT32, DT_COMPLEX64, DT_COMPLEX64};
    vector<vector<int64_t>> shapes = {{3}, {2, 1}, {2}, {3}};
    Complex64 var_data[3] = {Complex64(1.0f, 1.5f), Complex64(2.0f, 2.5f), Complex64(3.0f, 3.5f)};
    int32_t input_indices[2] = {0, 0};
    Complex64 input_updates[2] = {Complex64(0.5f, 1.0f), Complex64(1.5f, 2.0f)};
    Complex64 output_data[3] = {Complex64(), Complex64(), Complex64()};
    vector<void*> datas = {static_cast<void*>(var_data), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output_data)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_OK);
    EXPECT_FLOAT_EQ(output_data[0].real(), 3.0f);
    EXPECT_FLOAT_EQ(output_data[0].imag(), 4.5f);
    EXPECT_FLOAT_EQ(output_data[1].real(), 2.0f);
    EXPECT_FLOAT_EQ(output_data[1].imag(), 2.5f);
    EXPECT_FLOAT_EQ(output_data[2].real(), 3.0f);
    EXPECT_FLOAT_EQ(output_data[2].imag(), 3.5f);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_INT64_INT32_SUCC)
{
    vector<DataType> data_types = {DT_INT64, DT_INT32, DT_INT64, DT_INT64};
    vector<vector<int64_t>> shapes = {{3}, {2, 1}, {2}, {3}};
    const int64_t kMax = std::numeric_limits<int64_t>::max();
    const int64_t kMin = std::numeric_limits<int64_t>::min();
    int64_t input_var[3] = {10, kMax, -5};
    int32_t input_indices[2] = {0, 1};
    int64_t input_updates[2] = {25, 1};
    int64_t expect_output[3] = {35, kMin, -5};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_UINT32_INT32_SUCC)
{
    vector<DataType> data_types = {DT_UINT32, DT_INT32, DT_UINT32, DT_UINT32};
    vector<vector<int64_t>> shapes = {{3}, {2, 1}, {2}, {3}};
    const uint32_t kMax = std::numeric_limits<uint32_t>::max();
    uint32_t input_var[3] = {10U, kMax, 5U};
    int32_t input_indices[2] = {0, 1};
    uint32_t input_updates[2] = {20U, 2U};
    uint32_t expect_output[3] = {30U, 1U, 5U};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_UINT64_INT64_SUCC)
{
    vector<DataType> data_types = {DT_UINT64, DT_INT64, DT_UINT64, DT_UINT64};
    vector<vector<int64_t>> shapes = {{3}, {2, 1}, {2}, {3}};
    const uint64_t kMax = std::numeric_limits<uint64_t>::max();
    uint64_t input_var[3] = {100ULL, kMax, 7ULL};
    int64_t input_indices[2] = {0, 1};
    uint64_t input_updates[2] = {50ULL, 3ULL};
    uint64_t expect_output[3] = {150ULL, 2ULL, 7ULL};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, INPLACE_FLOAT16_ACCUMULATES_IN_FLOAT32_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT16, DT_INT32, DT_FLOAT16, DT_FLOAT16};
    vector<vector<int64_t>> shapes = {{2}, {100, 1}, {100}, {2}};
    Eigen::half input_var[2] = {Eigen::half(1024.0f), Eigen::half(3.5f)};
    int32_t input_indices[100];
    Eigen::half input_updates[100];
    for (int i = 0; i < 100; ++i) {
        input_indices[i] = 0;
        input_updates[i] = Eigen::half(0.5f);
    }
    Eigen::half expect_output[2] = {Eigen::half(1074.0f), Eigen::half(3.5f)};
    RunScatterNdAddInplaceKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, INPLACE_INT32_SUCC)
{
    vector<DataType> data_types = {DT_INT32, DT_INT32, DT_INT32, DT_INT32};
    vector<vector<int64_t>> shapes = {{4}, {3, 1}, {3}, {4}};
    int32_t input_var[4] = {1, 2, 3, 4};
    int32_t input_indices[3] = {1, 3, 1};
    int32_t input_updates[3] = {10, 20, 5};
    int32_t expect_output[4] = {1, 17, 3, 24};
    RunScatterNdAddInplaceKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, INPLACE_BOOL_SUCC)
{
    vector<DataType> data_types = {DT_BOOL, DT_INT32, DT_BOOL, DT_BOOL};
    vector<vector<int64_t>> shapes = {{4}, {2, 1}, {2}, {4}};
    bool input_var[4] = {false, true, false, false};
    int32_t input_indices[2] = {0, 2};
    bool input_updates[2] = {true, false};
    bool expect_output[4] = {true, true, false, false};
    RunScatterNdAddInplaceKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, INPLACE_EMPTY_INDICES_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{4}, {0, 1}, {0}, {4}};
    float input_var[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int32_t input_indices[1] = {0};
    float input_updates[1] = {0.0f};
    float expect_output[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    RunScatterNdAddInplaceKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DATA_TYPE_DT_BOOL_INT32_SUCC)
{
    vector<DataType> data_types = {DT_BOOL, DT_INT32, DT_BOOL, DT_BOOL};
    vector<vector<int64_t>> shapes = {{4}, {2, 1}, {2}, {4}};
    bool input_var[4] = {false, false, false, true};
    int32_t input_indices[2] = {0, 2};
    bool input_updates[2] = {true, true};
    bool expect_output[4] = {true, false, true, true};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, ONE_D_INDICES_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{2, 3}, {1}, {3}, {2, 3}};
    float input_var[6] = {1, 2, 3, 4, 5, 6};
    int32_t input_indices[1] = {1};
    float input_updates[3] = {4, 5, 6};
    float expect_output[6] = {1, 2, 3, 8, 10, 12};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, ONE_D_INDICES_SCALAR_UPDATES_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    // K == var rank and indices rank == 1: the updates shape is the 0D scalar [].
    vector<vector<int64_t>> shapes = {{2, 2}, {2}, {}, {2, 2}};
    float input_var[4] = {1, 2, 3, 4};
    int32_t input_indices[2] = {0, 1};
    float input_updates[1] = {5};
    float expect_output[4] = {1, 7, 3, 4};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, DUPLICATE_INDEX_ACCUMULATES_SUCC)
{
    vector<DataType> data_types = {DT_INT32, DT_INT32, DT_INT32, DT_INT32};
    vector<vector<int64_t>> shapes = {{1}, {2, 1}, {2}, {1}};
    int32_t input_var[1] = {10};
    int32_t input_indices[2] = {0, 0};
    int32_t input_updates[2] = {2, 3};
    int32_t expect_output[1] = {15};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, MULTI_DIM_SLICE_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{2, 2, 2}, {1, 2}, {1, 2}, {2, 2, 2}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[2] = {0, 1};
    float input_updates[2] = {10, 20};
    float expect_output[8] = {1, 2, 13, 24, 5, 6, 7, 8};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FLOAT16_ACCUMULATES_IN_FLOAT32_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT16, DT_INT32, DT_FLOAT16, DT_FLOAT16};
    vector<vector<int64_t>> shapes = {{1}, {100, 1}, {100}, {1}};
    Eigen::half input_var[1] = {Eigen::half(1024.0f)};
    int32_t input_indices[100];
    Eigen::half input_updates[100];
    for (int i = 0; i < 100; ++i) {
        input_indices[i] = 0;
        input_updates[i] = Eigen::half(0.5f);
    }
    Eigen::half expect_output[1] = {Eigen::half(1074.0f)};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, EMPTY_INDICES_RETURNS_VAR_COPY)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {0, 1}, {0}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[1] = {0};
    float input_updates[1] = {0};
    float expect_output[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, ZERO_LENGTH_INDEXED_DIM_EMPTY_INDICES_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{0, 3}, {0, 1}, {0, 3}, {0, 3}};
    float input_var[1] = {0};
    int32_t input_indices[1] = {0};
    float input_updates[1] = {0};
    float expect_output[1] = {0};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, ZERO_LENGTH_INDEXED_DIM_NON_EMPTY_INDICES_RETURNS_ERROR)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{0, 3}, {2, 1}, {2, 3}, {0, 3}};
    float input_var[1] = {0};
    int32_t input_indices[2] = {0, 1};
    float input_updates[6] = {0};
    float output[1] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, OUT_OF_BOUND_INDEX_RETURNS_ERROR)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT64, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4, 1}, {4}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int64_t input_indices[4] = {4, -1, 8, 7};
    float input_updates[4] = {9, 10, 11, 12};
    float output[8] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
    EXPECT_FLOAT_EQ(output[0], 0.0f);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, MULTI_DIM_COMPONENT_OUT_OF_BOUND_RETURNS_ERROR)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{2, 3}, {2, 2}, {2}, {2, 3}};
    float input_var[6] = {1, 2, 3, 4, 5, 6};
    // Second index [0, 3] has component 3 >= shape[1]; it must be rejected before any output write.
    int32_t input_indices[4] = {0, 0, 0, 3};
    float input_updates[2] = {10, 20};
    float output[6] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
    EXPECT_FLOAT_EQ(output[0], 0.0f);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, INT8_OVERFLOW_WRAPS)
{
    vector<DataType> data_types = {DT_INT8, DT_INT32, DT_INT8, DT_INT8};
    vector<vector<int64_t>> shapes = {{1}, {1, 1}, {1}, {1}};
    int8_t input_var[1] = {127};
    int32_t input_indices[1] = {0};
    int8_t input_updates[1] = {1};
    int8_t expect_output[1] = {-128};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, INT16_OVERFLOW_WRAPS)
{
    vector<DataType> data_types = {DT_INT16, DT_INT32, DT_INT16, DT_INT16};
    vector<vector<int64_t>> shapes = {{1}, {1, 1}, {1}, {1}};
    int16_t input_var[1] = {32767};
    int32_t input_indices[1] = {0};
    int16_t input_updates[1] = {1};
    int16_t expect_output[1] = {-32768};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, UINT8_OVERFLOW_WRAPS)
{
    vector<DataType> data_types = {DT_UINT8, DT_INT32, DT_UINT8, DT_UINT8};
    vector<vector<int64_t>> shapes = {{1}, {1, 1}, {1}, {1}};
    uint8_t input_var[1] = {255};
    int32_t input_indices[1] = {0};
    uint8_t input_updates[1] = {1};
    uint8_t expect_output[1] = {0};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, UINT16_OVERFLOW_WRAPS)
{
    vector<DataType> data_types = {DT_UINT16, DT_INT32, DT_UINT16, DT_UINT16};
    vector<vector<int64_t>> shapes = {{1}, {1, 1}, {1}, {1}};
    uint16_t input_var[1] = {65535};
    int32_t input_indices[1] = {0};
    uint16_t input_updates[1] = {1};
    uint16_t expect_output[1] = {0};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FAILED_INDICES_TYPE)
{
    vector<DataType> data_types = {DT_FLOAT, DT_DOUBLE, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4, 1}, {4}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    double input_indices[4] = {4.0, 3.0, 1.0, 7.0};
    float input_updates[4] = {9, 10, 11, 12};
    float output[8] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FAILED_UPDATES_DTYPE_MISMATCH)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_DOUBLE, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4, 1}, {4}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[4] = {4, 3, 1, 7};
    double input_updates[4] = {9.0, 10.0, 11.0, 12.0};
    float output[8] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FAILED_UPDATES_SHAPE_MISMATCH)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4, 1}, {3}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[4] = {4, 3, 1, 7};
    float input_updates[3] = {9, 10, 11};
    float output[8] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FAILED_VAR_RANK)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{}, {2, 1}, {2}, {}};
    float input_var[1] = {1};
    int32_t input_indices[2] = {0, 0};
    float input_updates[2] = {1, 2};
    float output[1] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FAILED_INDICES_DEPTH_MISMATCH)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4}, {4}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[4] = {4, 3, 1, 7};
    float input_updates[4] = {9, 10, 11, 12};
    float output[8] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FAILED_UPDATES_RANK)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4, 1}, {}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[4] = {4, 3, 1, 7};
    float input_updates[1] = {9};
    float output[8] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FAILED_INDICES_LAST_DIM_ZERO)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4, 0}, {4, 8}, {8}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[1] = {0};
    float input_updates[32] = {0};
    float output[8] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, INDICES_LAST_DIM_EIGHT_SUCC)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{1, 1, 1, 1, 1, 1, 1, 1}, {2, 8}, {2}, {1, 1, 1, 1, 1, 1, 1, 1}};
    float input_var[1] = {1};
    int32_t input_indices[16] = {0};
    float input_updates[2] = {1, 2};
    float expect_output[1] = {4};
    RunScatterNdAddKernel(shapes, data_types, input_var, input_indices, input_updates, expect_output);
}

TEST_F(TEST_SCATTER_ND_ADD_UT, FAILED_OUTPUT_SHAPE_MISMATCH)
{
    vector<DataType> data_types = {DT_FLOAT, DT_INT32, DT_FLOAT, DT_FLOAT};
    vector<vector<int64_t>> shapes = {{8}, {4, 1}, {4}, {4}};
    float input_var[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t input_indices[4] = {4, 3, 1, 7};
    float input_updates[4] = {9, 10, 11, 12};
    float output[4] = {0};
    vector<void*> datas = {static_cast<void*>(input_var), static_cast<void*>(input_indices),
                           static_cast<void*>(input_updates), static_cast<void*>(output)};
    auto node_def = CreateScatterNdAddNodeDef(shapes, data_types, datas);
    RUN_KERNEL(node_def, HOST, KERNEL_STATUS_PARAM_INVALID);
}
