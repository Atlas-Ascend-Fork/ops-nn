/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include "gtest/gtest.h"
#include "log/log.h"
#include "base/err_mgr.h"
#include "ut_op_util.h"
#include "infer_shape_context_faker.h"
#include "base/registry/op_impl_space_registry_v2.h"

namespace {
class GemmaRmsNormInvalidRank : public testing::Test {};

// 负向用例：x 为 1 维、gamma 为 2 维，dim num of x 小于 dim num of gamma。根因层（InferShape4GemmaRmsNorm）
// 应产出唯一 EZ0013 正式首报（param_names="x and gamma" / incorrect_dims / reason 含双方实际 shape），
// 外层不重复上报（一次故障一个 ErrorManager 首错）。
TEST_F(GemmaRmsNormInvalidRank, GammaRankExceedsInputReportsSingleEz0013)
{
    // InferShape4GemmaRmsNorm 由 op_graph/gemma_rms_norm_graph_infer.cpp 的 IMPL_OP_INFERSHAPE 注册（属 graph
    // plugin，不在 op_host infershape 模块中）；与 index 的 op_graph UT 同法，只加载本算子的 graph 组件，
    // 避免 host/legacy 注册遮蔽缺失的回调。
    gert::OpImplSpaceRegistryV2 registry;
    gert::OppSoDesc graphSo({ge::AscendString(GEMMA_RMS_NORM_GRAPH_REGISTRY_SO)}, "gemma_rms_norm_graph_ut");
    ASSERT_EQ(registry.AddSoToRegistry(graphSo), ge::GRAPH_SUCCESS);
    const auto* impl = registry.GetOpImpl("GemmaRmsNorm");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_shape, nullptr);
    gert::StorageShape x = {{8}, {8}};
    gert::StorageShape gamma = {{1, 8}, {1, 8}};
    gert::StorageShape y;
    gert::StorageShape rstd;
    auto faker = gert::InferShapeContextFaker();
    faker.SetOpType("GemmaRmsNorm").NodeIoNum(2, 2).InputShapes({&x, &gamma}).OutputShapes({&y, &rstd});
    faker.NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    faker.NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = faker.Build();

    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_EQ(impl->infer_shape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
    const auto messages = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(messages.size(), 1U);
    const auto& message = messages.front();
    ASSERT_NE(message.error_id, nullptr);
    EXPECT_EQ(std::string(message.error_id.get()), "EZ0013");
    std::map<std::string, std::string> arguments;
    for (size_t i = 0; i < message.args_key.size(); ++i) {
        ASSERT_NE(message.args_key[i], nullptr);
        ASSERT_NE(message.args_value[i], nullptr);
        EXPECT_TRUE(arguments.emplace(message.args_key[i].get(), message.args_value[i].get()).second);
    }
    EXPECT_EQ(arguments.at("param_names"), "x and gamma");
    EXPECT_NE(arguments.at("incorrect_dims").find("1D and 2D"), std::string::npos);
    EXPECT_NE(arguments.at("reason").find("no less than"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
} // namespace
