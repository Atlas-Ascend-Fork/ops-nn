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
#include <vector>
#include "gtest/gtest.h"
#include "log/log.h"
#include "base/err_mgr.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "tiling_context_faker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;

namespace {
class MaxPool3DGradGradInvalidListSize : public testing::Test {};

// 负向用例：ksize 属性列表长度为 2（不在 1/3/5 合法集合）。根因层（tiling 的 ParseSpatial 属性校验）
// 应产出唯一 EZ0025 正式首报（param_name=ksize / incorrect_size=2 / correct_size="1, 3 or 5"），
// 外层不重复上报（一次故障一个 ErrorManager 首错）。
TEST_F(MaxPool3DGradGradInvalidListSize, KsizeListSize2ReportsSingleEz0025)
{
    std::string op_type("MaxPool3DGradGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    ASSERT_NE(tiling_func, nullptr);

    struct MaxPool3DGradGradCompileInfo {
    } compileInfo;
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    gert::StorageShape origX = {{1, 4, 4, 4, 2}, {1, 4, 4, 4, 2}};
    gert::StorageShape origY = {{1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}};
    gert::StorageShape grads = {{1, 4, 4, 4, 2}, {1, 4, 4, 4, 2}};
    gert::StorageShape y = {{1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}};

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&origX, &origY, &grads})
                      .OutputShapes({&y})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({2, 2})},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({2, 2, 2})},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(
                                               std::vector<int64_t>{0, 0, 0, 0, 0, 0})},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NDHWC")}})
                      .TilingData(param.get())
                      .Workspace(workspace)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);

    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    const auto messages = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(messages.size(), 1U);
    const auto& message = messages.front();
    ASSERT_NE(message.error_id, nullptr);
    EXPECT_EQ(std::string(message.error_id.get()), "EZ0025");
    std::map<std::string, std::string> arguments;
    for (size_t i = 0; i < message.args_key.size(); ++i) {
        ASSERT_NE(message.args_key[i], nullptr);
        ASSERT_NE(message.args_value[i], nullptr);
        EXPECT_TRUE(arguments.emplace(message.args_key[i].get(), message.args_value[i].get()).second);
    }
    EXPECT_EQ(arguments.at("param_name"), "ksize");
    EXPECT_EQ(arguments.at("incorrect_size"), "2");
    EXPECT_EQ(arguments.at("correct_size"), "1, 3 or 5");
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
} // namespace
