/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <dlfcn.h>
#include <memory>
#include <tuple>
#include <vector>

#include <acl/acl.h>
#include "gtest/gtest.h"
#include "aclnnInner_trans_quant_param_v2.h"
#include "../../../../op_host/op_api/aclnn_trans_quant_param_v2.h"
#include "../../../../op_host/op_api/aclnn_trans_quant_param_v3.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_trans_quant_param_v2_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_trans_quant_param_v2_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_trans_quant_param_v2_test TearDown" << endl; }
};

TEST_F(l2_trans_quant_param_v2_test, test_trans_quant_param_first_api)
{
    TensorDesc scale_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransQuantParamV2, INPUT(scale_desc, offset_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_trans_quant_param_v2_test, test_trans_quant_param_third_api)
{
    TensorDesc scale_desc = TensorDesc({3, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({3, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransQuantParamV2, INPUT(scale_desc, offset_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_trans_quant_param_v2_test, test_trans_quant_param_fourth_api)
{
    TensorDesc scale_desc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransQuantParamV2, INPUT(scale_desc, offset_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_trans_quant_param_v2_test, test_trans_quant_param_fifth_api)
{
    TensorDesc scale_desc = TensorDesc({1, 3}, ACL_UINT64, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransQuantParamV2, INPUT(scale_desc, offset_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_trans_quant_param_v2_test, test_trans_quant_param_sixth_api)
{
    TensorDesc scale_desc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset_desc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransQuantParamV2, INPUT(scale_desc, offset_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_trans_quant_param_v2_test, test_offset_nullptr_invaild_api)
{
    TensorDesc scale_desc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransQuantParamV2, INPUT(scale_desc, (aclTensor*)nullptr), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_trans_quant_param_v2_test, test_format_invalid_api)
{
    TensorDesc scale_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
    TensorDesc offset_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransQuantParamV2, INPUT(scale_desc, offset_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
}

TEST_F(l2_trans_quant_param_v2_test, ascend950_test_trans_quant_param_first_dim_less_0)
{
    TensorDesc scale_desc = TensorDesc({-1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out_desc = TensorDesc({-1, 3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransQuantParamV2, INPUT(scale_desc, (aclTensor*)nullptr), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_quant_param_v2_test, ascend950_shape_validation_v2_and_v3)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    struct ShapeCase {
        std::vector<int64_t> scale;
        std::vector<int64_t> offset;
    };
    const std::vector<ShapeCase> invalidCases = {
        {{3}, {2}}, {{2, 8}, {2, 1}}, {{2, 0}, {1}}, {{4294967296LL}, {}}, {{65536, 65536}, {}}, {{1}, {4294967296LL}},
    };
    // Descriptors only: no data allocation or kernel launch for oversized/invalid inputs.
    float dummy = 0.0F;
    auto makeTensor = [&dummy](const std::vector<int64_t>& dims, aclDataType dtype) {
        std::vector<int64_t> strides(dims.size(), 1);
        for (size_t i = dims.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * dims[i - 1];
        }
        return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(
            aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, dims.data(), dims.size(),
                            &dummy),
            aclDestroyTensor);
    };
    for (const auto& param : invalidCases) {
        SCOPED_TRACE(testing::PrintToString(param.scale) + "/" + testing::PrintToString(param.offset));
        auto scale = makeTensor(param.scale, ACL_FLOAT);
        auto offset = makeTensor(param.offset.empty() ? std::vector<int64_t>{1} : param.offset, ACL_FLOAT);
        auto out = makeTensor({1}, ACL_UINT64);
        ASSERT_NE(scale.get(), nullptr);
        ASSERT_NE(offset.get(), nullptr);
        ASSERT_NE(out.get(), nullptr);
        const aclTensor* offsetArg = param.offset.empty() ? nullptr : offset.get();
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnTransQuantParamV2GetWorkspaceSize(scale.get(), offsetArg, out.get(), &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(
            aclnnTransQuantParamV3GetWorkspaceSize(scale.get(), offsetArg, 1, out.get(), &workspaceSize, &executor),
            ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(l2_trans_quant_param_v2_test, RejectsNullExecutorForBothVersions)
{
    EXPECT_EQ(aclnnTransQuantParamV2(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnTransQuantParamV3(nullptr, 0, nullptr, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_trans_quant_param_v2_test, ascend950_requires_scale_and_out)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    TensorDesc scale({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc offset({1}, ACL_FLOAT, ACL_FORMAT_ND);
    TensorDesc out({2, 8}, ACL_UINT64, ACL_FORMAT_ND);
    aclTensor* missing = nullptr;
    int64_t roundMode = 1;
    uint64_t workspaceSize = 0;
    auto noScale = OP_API_UT(aclnnTransQuantParamV2, INPUT(missing, offset), OUTPUT(out));
    EXPECT_EQ(noScale.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
    auto noOut = OP_API_UT(aclnnTransQuantParamV3, INPUT(scale, offset, roundMode), OUTPUT(missing));
    EXPECT_EQ(noOut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

namespace {
using WorkspaceArgs = std::tuple<const aclTensor*, const aclTensor*, int64_t, const aclTensor*, uint64_t*,
                                 aclOpExecutor**>;

// Only intercept the inner query while this test is checking the public API's argument forwarding.
struct ScopedWorkspaceCalls {
    static inline thread_local ScopedWorkspaceCalls* active = nullptr;
    std::vector<WorkspaceArgs> calls;
    ScopedWorkspaceCalls() { active = this; }
    ~ScopedWorkspaceCalls() { active = nullptr; }
};
} // namespace

extern "C" aclnnStatus aclnnInnerTransQuantParamV2GetWorkspaceSize(const aclTensor* scale, const aclTensor* offset,
                                                                   int64_t roundMode, const aclTensor* out,
                                                                   uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (auto* mock = ScopedWorkspaceCalls::active) {
        mock->calls.emplace_back(scale, offset, roundMode, out, workspaceSize, executor);
        return ACLNN_SUCCESS;
    }
    static const auto realQuery = reinterpret_cast<decltype(&aclnnInnerTransQuantParamV2GetWorkspaceSize)>(
        dlsym(RTLD_NEXT, "aclnnInnerTransQuantParamV2GetWorkspaceSize"));
    if (realQuery == nullptr) {
        ADD_FAILURE() << "Cannot resolve aclnnInnerTransQuantParamV2GetWorkspaceSize";
        return ACLNN_ERR_INNER;
    }
    return realQuery(scale, offset, roundMode, out, workspaceSize, executor);
}

TEST_F(l2_trans_quant_param_v2_test, ascend950_forwards_compatible_views_v2_and_v3)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    auto check = [](const std::vector<int64_t>& scaleShape, const std::vector<int64_t>& offsetShape,
                    const std::vector<int64_t>& outShape) {
        SCOPED_TRACE(testing::PrintToString(scaleShape) + "/" + testing::PrintToString(offsetShape) + "/" +
                     testing::PrintToString(outShape));
        auto scale = TensorDesc(scaleShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto offset = TensorDesc(offsetShape, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        auto out = TensorDesc(outShape, ACL_UINT64, ACL_FORMAT_ND).ToAclType();
        ASSERT_NE(scale.get(), nullptr);
        ASSERT_NE(offset.get(), nullptr);
        ASSERT_NE(out.get(), nullptr);
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        ScopedWorkspaceCalls mock;
        auto status = aclnnTransQuantParamV2GetWorkspaceSize(scale.get(), offset.get(), out.get(), &workspaceSize,
                                                             &executor);
        ASSERT_EQ(status, ACLNN_SUCCESS);
        ASSERT_EQ(mock.calls.size(), 1U);
        EXPECT_EQ(mock.calls.front(),
                  WorkspaceArgs(scale.get(), offset.get(), 0, out.get(), &workspaceSize, &executor));

        status = aclnnTransQuantParamV3GetWorkspaceSize(scale.get(), offset.get(), 1, out.get(), &workspaceSize,
                                                        &executor);
        ASSERT_EQ(status, ACLNN_SUCCESS);
        ASSERT_EQ(mock.calls.size(), 2U);
        EXPECT_EQ(mock.calls.back(), WorkspaceArgs(scale.get(), offset.get(), 1, out.get(), &workspaceSize, &executor));
    };
    check({8}, {1, 8}, {8});
    check({8}, {1, 8}, {1, 8});
    // These combinations only exercise the API boundary. Grouped matmul requires offset to be omitted.
    check({2, 8}, {1}, {2, 8});
    check({2, 8}, {1, 16}, {2, 8});
}

TEST_F(l2_trans_quant_param_v2_test, ascend950_rejects_noncontiguous_output)
{
    op::NpuArchManager archManager(NpuArch::DAV_3510);
    struct LayoutCase {
        std::vector<int64_t> shape;
        std::vector<int64_t> strides;
        int64_t offset;
    };
    const std::vector<LayoutCase> cases = {
        {{2}, {2}, 0}, {{2}, {3}, 1}, {{2, 3}, {1, 2}, 0}, {{2, 3}, {8, 1}, 2}, {{2}, {0}, 0},
    };
    uint64_t data[32] = {};
    const int64_t storageSize = 32;
    auto makeTensor = [&](const LayoutCase& layout, aclDataType dtype) {
        return std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>(
            aclCreateTensor(layout.shape.data(), layout.shape.size(), dtype, layout.strides.data(), layout.offset,
                            ACL_FORMAT_ND, &storageSize, 1, data),
            aclDestroyTensor);
    };
    for (const auto& layout : cases) {
        SCOPED_TRACE(testing::PrintToString(layout.shape) + "/" + testing::PrintToString(layout.strides));
        LayoutCase scaleLayout = layout;
        scaleLayout.strides = layout.shape.size() == 1 ? std::vector<int64_t>{1} :
                                                         std::vector<int64_t>{layout.shape[1], 1};
        scaleLayout.offset = 0;
        auto scale = makeTensor(scaleLayout, ACL_FLOAT);
        ASSERT_NE(scale.get(), nullptr);
        for (auto dtype : {ACL_INT64, ACL_UINT64}) {
            auto out = makeTensor(layout, dtype);
            ASSERT_NE(out.get(), nullptr);
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            EXPECT_EQ(
                aclnnTransQuantParamV2GetWorkspaceSize(scale.get(), nullptr, out.get(), &workspaceSize, &executor),
                ACLNN_ERR_PARAM_INVALID);
            for (int64_t roundMode : {0, 1}) {
                EXPECT_EQ(aclnnTransQuantParamV3GetWorkspaceSize(scale.get(), nullptr, roundMode, out.get(),
                                                                 &workspaceSize, &executor),
                          ACLNN_ERR_PARAM_INVALID);
            }
        }
    }
}
