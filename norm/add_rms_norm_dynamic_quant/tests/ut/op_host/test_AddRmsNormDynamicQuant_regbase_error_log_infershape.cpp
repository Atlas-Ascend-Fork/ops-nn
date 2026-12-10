/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * @file test_AddRmsNormDynamicQuant_regbase_error_log_infershape.cpp
 *
 * @brief
 *
 * @version 1.0
 *
 */

#include <gtest/gtest.h>
#include <iostream>
#include <string>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "ut_op_util.h"
#include "../../../op_graph/add_rms_norm_dynamic_quant_proto.h"

namespace {
class GeAscend950Scope {
public:
    GeAscend950Scope()
    {
        auto& manager = fe::PlatformInfoManager::GeInstance();
        savedLegacy_ = manager.opti_compilation_info_;
        savedOptions_ = manager.opti_compilation_infos_;
        fe::PlatformInfo platformInfo;
        platformInfo.soc_info.ai_core_cnt = 64;
        platformInfo.str_info.short_soc_version = "Ascend950";
        manager.platform_info_map_[kKey] = platformInfo;
        fe::OptionalInfo optiInfo;
        optiInfo.soc_version = kKey;
        manager.SetOptionalCompilationInfo(optiInfo);
    }

    ~GeAscend950Scope()
    {
        auto& manager = fe::PlatformInfoManager::GeInstance();
        manager.opti_compilation_info_ = savedLegacy_;
        manager.opti_compilation_infos_ = savedOptions_;
        manager.platform_info_map_.erase(kKey);
    }

private:
    static constexpr const char* kKey = "AddRmsNormDynamicQuantRegbaseErrorLogUt";
    fe::OptionalInfo savedLegacy_;
    fe::OptionalInfos savedOptions_;
};

ge::op::AddRmsNormDynamicQuant MakeOp(std::initializer_list<int64_t> gammaDims, std::vector<bool> outputMask,
                                      int64_t dstType)
{
    ge::op::AddRmsNormDynamicQuant op;
    op.UpdateInputDesc("x1", create_desc({8, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x2", create_desc({8, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc(gammaDims, ge::DT_FLOAT16));
    op.UpdateInputDesc("smooth_scale1", create_desc({64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("smooth_scale2", create_desc({64}, ge::DT_FLOAT16));
    op.SetAttr("epsilon", static_cast<float>(1e-6));
    op.SetAttr("output_mask", outputMask);
    op.SetAttr("dst_type", dstType);
    return op;
}

std::string RunInferShapeAndCollectMessage(ge::op::AddRmsNormDynamicQuant& op)
{
    Runtime2TestParam param{{"epsilon", "output_mask", "dst_type"}, {}, {}};
    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
    const auto message = manager.GetErrorMessage();
    (void)manager.GetRawErrorMessages();
    return message;
}
} // namespace

class AddRmsNormDynamicQuantRegbaseErrorLog : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddRmsNormDynamicQuantRegbaseErrorLog SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AddRmsNormDynamicQuantRegbaseErrorLog TearDown" << std::endl; }
};

// gamma 的秩不为 1 时，RegBase InferShape 拒绝并输出 gamma 的实际维数
TEST_F(AddRmsNormDynamicQuantRegbaseErrorLog, regbase_infershape_rejects_two_dimensional_gamma)
{
    GeAscend950Scope scope;
    auto op = MakeOp({1, 64}, {true, true}, 2);
    const auto message = RunInferShapeAndCollectMessage(op);
    EXPECT_NE(message.find("gamma must be one-dimensional, but got 2 dims."), std::string::npos) << message;
}

// output_mask 的个数与期望不符时，RegBase InferShape 拒绝并输出期望个数与实际个数
TEST_F(AddRmsNormDynamicQuantRegbaseErrorLog, regbase_infershape_rejects_single_flag_output_mask)
{
    GeAscend950Scope scope;
    auto op = MakeOp({64}, {true}, 2);
    const auto message = RunInferShapeAndCollectMessage(op);
    EXPECT_NE(message.find("output_mask must be empty or contain 2 flags, but got 1."), std::string::npos) << message;
}

// dst_type 不在支持列表内时，RegBase InferDataType 拒绝并列出合法取值
TEST_F(AddRmsNormDynamicQuantRegbaseErrorLog, regbase_infer_datatype_rejects_unsupported_dst_type)
{
    GeAscend950Scope scope;
    auto op = MakeOp({64}, {true, true}, 0);
    Runtime2TestParam param{{"epsilon", "output_mask", "dst_type"}, {}, {}};
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(InferDataTypeTest(op, param), ge::GRAPH_FAILED);
    const auto message = manager.GetErrorMessage();
    EXPECT_NE(message.find("attr dst_type only supports"), std::string::npos) << message;
    EXPECT_NE(message.find("incorrect value 0"), std::string::npos) << message;
    (void)manager.GetRawErrorMessages();
}
