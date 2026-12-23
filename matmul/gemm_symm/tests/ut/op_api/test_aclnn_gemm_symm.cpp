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
#include <gtest/gtest.h>

#include "../../../op_api/aclnn_gemm_symm.h"
#include "aclnn/acl_meta.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_errno.h"
#include "opdev/platform.h"

namespace {

constexpr int64_t kAboveDimLimit = static_cast<int64_t>(INT32_MAX) + 1;

// Exercises the full-mode branch of aclnnGemmSymmGetWorkspaceSize.
void ExpectWorkspaceStatus(const TensorDesc& aDesc, const TensorDesc& bDesc, const TensorDesc& outputDesc,
                           aclnnStatus expectedStatus, const char* fillMode = "full")
{
    op::SocVersionManager socVersionManager(op::SocVersion::ASCEND950);
    const auto a = aDesc.ToAclType();
    const auto b = bDesc.ToAclType();
    const auto c = outputDesc.ToAclType();
    const auto y = outputDesc.ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const auto status = aclnnGemmSymmGetWorkspaceSize(a.get(), b.get(), c.get(), y.get(), nullptr, nullptr, false,
                                                      false, false, fillMode, "out", 0, &workspaceSize, &executor);
    const std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> executorGuard(executor,
                                                                                           aclDestroyAclOpExecutor);

    EXPECT_EQ(status, expectedStatus);
    EXPECT_EQ(executor != nullptr, expectedStatus == ACLNN_SUCCESS);
}

void ExpectUnifiedStatus(const TensorDesc& aDesc, const TensorDesc& bDesc, const TensorDesc& cDesc, bool withY,
                         bool isInplace, const char* fillMode, const char* side, aclnnStatus expectedStatus,
                         int8_t cubeMathType = 0, op::SocVersion soc = op::SocVersion::ASCEND950,
                         bool transposeB = false)
{
    op::SocVersionManager socVersionManager(soc);
    const auto a = aDesc.ToAclType();
    const auto b = bDesc.ToAclType();
    const auto c = cDesc.ToAclType();
    const auto y = cDesc.ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    const auto status = aclnnGemmSymmGetWorkspaceSize(a.get(), b.get(), c.get(), withY ? y.get() : nullptr, nullptr,
                                                      nullptr, false, transposeB, isInplace, fillMode, side,
                                                      cubeMathType, &workspaceSize, &executor);
    const std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> executorGuard(executor,
                                                                                           aclDestroyAclOpExecutor);

    EXPECT_EQ(status, expectedStatus);
    EXPECT_EQ(executor != nullptr, expectedStatus == ACLNN_SUCCESS);
}

} // namespace

TEST(GemmSymmApiTest, AcceptKAtInt32Max)
{
    ExpectWorkspaceStatus(TensorDesc({1, INT32_MAX}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({INT32_MAX, 1}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({1, 1}, ACL_FLOAT16, ACL_FORMAT_ND), ACLNN_SUCCESS);
}

TEST(GemmSymmApiTest, RejectKAboveInt32Max)
{
    for (const int64_t k : {kAboveDimLimit, int64_t{1} << 32}) {
        SCOPED_TRACE(k);
        ExpectWorkspaceStatus(TensorDesc({1, k}, ACL_FLOAT16, ACL_FORMAT_ND),
                              TensorDesc({k, 1}, ACL_FLOAT16, ACL_FORMAT_ND),
                              TensorDesc({1, 1}, ACL_FLOAT16, ACL_FORMAT_ND), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST(GemmSymmApiTest, RejectMAboveInt32Max)
{
    // Use a view over one element to describe the large square output.
    const TensorDesc output({kAboveDimLimit, kAboveDimLimit}, ACL_FLOAT16, ACL_FORMAT_ND, {0, 0}, 0, {1, 1});
    ExpectWorkspaceStatus(TensorDesc({kAboveDimLimit, 1}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({1, kAboveDimLimit}, ACL_FLOAT16, ACL_FORMAT_ND), output, ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectBatchAboveInt32Max)
{
    const TensorDesc desc({kAboveDimLimit, 1, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    ExpectWorkspaceStatus(desc, desc, desc, ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, AcceptFullWithOutAndFull)
{
    ExpectUnifiedStatus(TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), true, false, "full", "out", ACLNN_SUCCESS);
}

TEST(GemmSymmApiTest, AcceptFullWithDefaultFillModeAndSide)
{
    ExpectUnifiedStatus(TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), true, false, nullptr, nullptr, ACLNN_SUCCESS);
}

TEST(GemmSymmApiTest, RejectFullBadFillMode)
{
    ExpectUnifiedStatus(
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), true, false, "up", "out", ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectFullBadSide)
{
    ExpectUnifiedStatus(
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), true, false, "full", "left", ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, AcceptInplace)
{
    ExpectUnifiedStatus(TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left", ACLNN_SUCCESS);
}

TEST(GemmSymmApiTest, RejectInplaceNzFormat)
{
    const TensorDesc ndA({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc ndC({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND);
    ExpectUnifiedStatus(TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ), ndC, ndC, false, true, "up", "left",
                        ACLNN_ERR_PARAM_INVALID);
    ExpectUnifiedStatus(ndA, TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ), ndC, false, true, "up", "left",
                        ACLNN_ERR_PARAM_INVALID);
    ExpectUnifiedStatus(ndA, ndC, TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ), false, true, "up", "left",
                        ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectInplaceWithY)
{
    ExpectUnifiedStatus(
        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), true, true, "up", "left", ACLNN_ERR_PARAM_INVALID);
}
TEST(GemmSymmApiTest, AcceptInplaceLowBf16)
{
    ExpectUnifiedStatus(TensorDesc({32, 32}, ACL_BF16, ACL_FORMAT_ND), TensorDesc({32, 16}, ACL_BF16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_BF16, ACL_FORMAT_ND), false, true, "low", "left", ACLNN_SUCCESS);
}

TEST(GemmSymmApiTest, RejectInplaceBadFillMode)
{
    ExpectUnifiedStatus(
        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "full", "left", ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectInplaceBadSide)
{
    ExpectUnifiedStatus(
        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "out", ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectInplaceRightSide)
{
    ExpectUnifiedStatus(
        TensorDesc({16, 16}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "low", "right", ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, InplaceFp32RequiresHf32CubeMode)
{
    const TensorDesc a({32, 32}, ACL_FLOAT, ACL_FORMAT_ND);
    const TensorDesc b({32, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    const TensorDesc c({32, 16}, ACL_FLOAT, ACL_FORMAT_ND);
    ExpectUnifiedStatus(a, b, c, false, true, "up", "left", ACLNN_ERR_PARAM_INVALID, 0);
    ExpectUnifiedStatus(a, b, c, false, true, "up", "left", ACLNN_SUCCESS, 1);
    ExpectUnifiedStatus(a, b, c, false, true, "up", "left", ACLNN_SUCCESS, 3);
    ExpectUnifiedStatus(a, b, c, false, true, "up", "left", ACLNN_ERR_PARAM_INVALID, 2);
}

TEST(GemmSymmApiTest, RejectInplaceMAboveInt32Max)
{
    // Use a view over one element to describe the large square a.
    const TensorDesc a({kAboveDimLimit, kAboveDimLimit}, ACL_FLOAT16, ACL_FORMAT_ND, {0, 0}, 0, {1, 1});
    const TensorDesc bc({kAboveDimLimit, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    ExpectUnifiedStatus(a, bc, bc, false, true, "up", "left", ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectInplaceNAboveInt32Max)
{
    const TensorDesc a({1, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc bc({1, kAboveDimLimit}, ACL_FLOAT16, ACL_FORMAT_ND);
    ExpectUnifiedStatus(a, bc, bc, false, true, "up", "left", ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectInplaceShapeMismatch)
{
    ExpectUnifiedStatus(
        TensorDesc({32, 31}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left", ACLNN_ERR_PARAM_INVALID);
    ExpectUnifiedStatus(
        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({31, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left", ACLNN_ERR_PARAM_INVALID);
    ExpectUnifiedStatus(
        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 15}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left", ACLNN_ERR_PARAM_INVALID);
    ExpectUnifiedStatus(
        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({32, 15}, ACL_FLOAT16, ACL_FORMAT_ND),
        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left", ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, InplaceTransposeBShapeCheck)
{
    ExpectUnifiedStatus(TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({16, 31}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left",
                        ACLNN_ERR_PARAM_INVALID, 0, op::SocVersion::ASCEND950, true);
    ExpectUnifiedStatus(TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left", ACLNN_SUCCESS, 0,
                        op::SocVersion::ASCEND950, true);
}

TEST(GemmSymmApiTest, RejectFullFp32)
{
    ExpectWorkspaceStatus(TensorDesc({32, 16}, ACL_FLOAT, ACL_FORMAT_ND),
                          TensorDesc({16, 32}, ACL_FLOAT, ACL_FORMAT_ND),
                          TensorDesc({32, 32}, ACL_FLOAT, ACL_FORMAT_ND), ACLNN_ERR_PARAM_INVALID);
}

TEST(GemmSymmApiTest, RejectFullRank4)
{
    ExpectWorkspaceStatus(TensorDesc({1, 2, 32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({1, 2, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                          TensorDesc({1, 2, 32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), ACLNN_ERR_PARAM_INVALID);
}
TEST(GemmSymmApiTest, FullRejectedOnDav9201)
{
    ExpectUnifiedStatus(TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND), true, false, "full", "out",
                        ACLNN_ERR_PARAM_INVALID, 0, op::SocVersion::ASCEND960DT);
}

TEST(GemmSymmApiTest, InplaceAcceptedOnDav9201)
{
    ExpectUnifiedStatus(TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left", ACLNN_SUCCESS, 0,
                        op::SocVersion::ASCEND960DT);
}

TEST(GemmSymmApiTest, RejectUnsupportedArch)
{
    ExpectUnifiedStatus(TensorDesc({32, 32}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND),
                        TensorDesc({32, 16}, ACL_FLOAT16, ACL_FORMAT_ND), false, true, "up", "left",
                        ACLNN_ERR_RUNTIME_ERROR, 0, op::SocVersion::ASCEND910B);
}
