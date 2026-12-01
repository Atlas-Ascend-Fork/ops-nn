/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_scatter_add.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
struct BroadcastIndexCase {
    const char* name;
    std::vector<int64_t> selfShape;
    std::vector<int64_t> indexShape;
    std::vector<int64_t> indexStrides;
    int64_t offset;
    int64_t storageSize;
    int64_t dim;
};

class ScatterAddBroadcastIndexTest : public testing::TestWithParam<BroadcastIndexCase> {};

TEST_P(ScatterAddBroadcastIndexTest, WorkspaceQueriesPreserveIndexMetadata)
{
    op::SocVersionManager platform(op::SocVersion::ASCEND910B);
    const auto& item = GetParam();
    auto self = TensorDesc(item.selfShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto index = TensorDesc(item.indexShape, ACL_INT64, ACL_FORMAT_ND, item.indexStrides, item.offset,
                            {item.storageSize})
                     .ToAclType();
    auto src = TensorDesc(item.indexShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto out = TensorDesc(item.selfShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    const auto originalShape = index->GetViewShape();
    const auto originalStrides = index->GetViewStrides();
    const auto originalStorageShape = index->GetStorageShape();

    // Reuse the descriptor to catch input mutation on the first workspace query.
    constexpr int queryCount = 3;
    for (int query = 0; query < queryCount; ++query) {
        SCOPED_TRACE(query);
        uint64_t workspaceSize = 0;
        aclOpExecutor* rawExecutor = nullptr;
        auto status = aclnnScatterAddGetWorkspaceSize(self.get(), item.dim, index.get(), src.get(), out.get(),
                                                      &workspaceSize, &rawExecutor);
        std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> executor(rawExecutor,
                                                                                    aclDestroyAclOpExecutor);
        ASSERT_EQ(status, ACLNN_SUCCESS);
        ASSERT_NE(executor.get(), nullptr);
        ASSERT_EQ(index->GetViewShape(), originalShape);
        EXPECT_EQ(index->GetViewStrides(), originalStrides);
        EXPECT_EQ(index->GetStorageShape(), originalStorageShape);
        EXPECT_EQ(index->GetViewOffset(), item.offset);
    }
}

INSTANTIATE_TEST_SUITE_P(
    BroadcastLayouts, ScatterAddBroadcastIndexTest,
    testing::Values(BroadcastIndexCase{"Rank3Batched", {2, 4, 128}, {2, 3, 128}, {3, 1, 0}, 0, 6, 1},
                    BroadcastIndexCase{"Rank3GappedOffset", {2, 4, 128}, {2, 3, 128}, {7, 1, 0}, 2, 16, 1},
                    BroadcastIndexCase{"Rank3SingleBatch", {1, 4, 128}, {1, 3, 128}, {3, 1, 0}, 1, 8, 1},
                    BroadcastIndexCase{"Rank2Offset", {4, 128}, {3, 128}, {1, 0}, 2, 8, 0},
                    BroadcastIndexCase{"Rank2SingleRow", {4, 128}, {1, 128}, {1, 0}, 3, 8, 0}),
    [](const testing::TestParamInfo<BroadcastIndexCase>& info) { return info.param.name; });
} // namespace
