/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnn_index_v2.h"

// Standalone Ascend 950 system tests. Link with the real runtime and this operator, without UT launcher stubs.
namespace {
using Dims = std::vector<int64_t>;
using Tensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using DeviceMemory = std::unique_ptr<void, decltype(&aclrtFree)>;

class IndexValues : public testing::Test {
protected:
    static void SetUpTestSuite()
    {
        ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
        ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
        ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
    }

    static void TearDownTestSuite()
    {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
            aclrtResetDevice(0);
        }
        aclFinalize();
    }

    template <typename T>
    Tensor Upload(const std::vector<T>& values, aclDataType type, const Dims& shape, const Dims& strides = {},
                  const Dims& storage = {})
    {
        void* ptr = nullptr;
        const size_t bytes = values.size() * sizeof(T);
        if (aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            return Tensor(nullptr, aclDestroyTensor);
        }
        buffers.emplace_back(ptr, aclrtFree);
        EXPECT_EQ(aclrtMemcpy(ptr, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        const auto& base = storage.empty() ? shape : storage;
        return Tensor(aclCreateTensor(shape.data(), shape.size(), type, strides.empty() ? nullptr : strides.data(), 0,
                                      ACL_FORMAT_ND, base.data(), base.size(), ptr),
                      aclDestroyTensor);
    }

    void Check(Tensor x, Tensor first, Tensor second, const Dims& shape, const std::vector<float>& expected)
    {
        ASSERT_NE(x.get(), nullptr);
        ASSERT_NE(first.get(), nullptr);
        ASSERT_NE(second.get(), nullptr);
        aclTensor* tensors[] = {first.get(), second.get()};
        std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> indices(aclCreateTensorList(tensors, 2),
                                                                                aclDestroyTensorList);
        ASSERT_NE(indices.get(), nullptr);
        first.release();
        second.release();
        std::vector<float> actual(expected.size(), -1);
        auto out = Upload(actual, ACL_FLOAT, shape);
        ASSERT_NE(out.get(), nullptr);
        auto* result = buffers.back().get();
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        ASSERT_EQ(aclnnIndexGetWorkspaceSize(x.get(), indices.get(), out.get(), &bytes, &executor), ACL_SUCCESS);
        void* workspace = nullptr;
        if (bytes > 0) {
            ASSERT_EQ(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
            buffers.emplace_back(workspace, aclrtFree);
        }
        ASSERT_EQ(aclnnIndex(workspace, bytes, executor, stream), ACL_SUCCESS);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        const size_t size = actual.size() * sizeof(float);
        ASSERT_EQ(aclrtMemcpy(actual.data(), size, result, size, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(actual, expected);
    }

    inline static aclrtStream stream = nullptr;
    std::vector<DeviceMemory> buffers;
};

TEST_F(IndexValues, TransposedInputRankFive)
{
    const Dims shape = {1, 1, 1, 1, 2};
    Check(Upload<float>({0, 1, 2, 3}, ACL_FLOAT, {2, 2}, {1, 2}), Upload<int64_t>({0, 1}, ACL_INT64, shape),
          Upload<int64_t>({1, 0}, ACL_INT64, shape), shape, {2, 1});
}

TEST_F(IndexValues, PartialScalarIndex)
{
    Check(Upload<float>({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, ACL_FLOAT, {2, 2, 3}, {3, 6, 1}),
          Upload<int64_t>({0}, ACL_INT64, {}), Upload<int64_t>({1}, ACL_INT64, {}), {3}, {6, 7, 8});
}

TEST_F(IndexValues, CompleteScalarIndex)
{
    Check(Upload<float>({0, 1, 2, 3}, ACL_FLOAT, {2, 2}, {1, 2}), Upload<int64_t>({1}, ACL_INT64, {}),
          Upload<int64_t>({0}, ACL_INT64, {}), {}, {1});
}

TEST_F(IndexValues, MixedEqualIndices)
{
    Check(Upload<float>({0, 1, 2, 3}, ACL_FLOAT, {2, 2}), Upload<int32_t>({0, 1}, ACL_INT32, {2}),
          Upload<int64_t>({1, 1, 0}, ACL_INT64, {2}, {2}, {3}), {2}, {1, 2});
}

TEST_F(IndexValues, MixedBroadcastIndices)
{
    Check(Upload<float>({0, 1, 2, 3}, ACL_FLOAT, {2, 2}), Upload<int32_t>({0, 1}, ACL_INT32, {2, 1}),
          Upload<int64_t>({1, 1, 0}, ACL_INT64, {2}, {2}, {3}), {2, 2}, {1, 0, 3, 2});
}
} // namespace
