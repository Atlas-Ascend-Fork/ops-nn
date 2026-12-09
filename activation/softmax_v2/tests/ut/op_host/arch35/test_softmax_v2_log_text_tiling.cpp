/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_softmax_v2_log_text_tiling.cpp
 * \brief SoftmaxV2 arch35 日志文本用例：执行 TilingPrepareForSoftmaxV2AscendC 中核数越限的 ERROR 日志。
 */

#include <map>
#include <string>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "activation/softmax_v2/op_host/arch35/softmax_v2_tiling.h"

namespace {

// 执行 action，并返回这期间算子上报到 ErrorManager 的全部消息文本。
template <typename Action>
std::string CollectReportedMessages(Action action)
{
    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    action();
    std::string text;
    for (const auto& error : manager.GetRawErrorMessages()) {
        text += error.error_message + "\n";
    }
    (void)manager.GetRawErrorMessages();
    return text;
}

// 平台描述：CORE_NUM 与 vector_core_cnt 都取 coreNum，UB_SIZE 取 ubSize。
std::string MakeCompileInfoString(const char* coreNum, const char* ubSize)
{
    return std::string(
               R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": )") +
           ubSize +
           R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": )" +
           coreNum + R"(, "vector_core_cnt": )" + coreNum + R"(}})";
}

// 用 coreNum/ubSize 描述的平台执行 SoftmaxV2 注册的 tiling_parse，返回其状态。
ge::graphStatus RunTilingParse(const char* coreNum, const char* ubSize)
{
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    const auto text = MakeCompileInfoString(coreNum, ubSize);
    GetPlatFormInfos(text.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platform;
    platform.Init();
    optiling::SoftmaxV2CompileInfo compileInfo{};
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("SoftmaxV2");
    const auto parseFunc = opImpl->tiling_parse;
    auto holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(text.c_str()), reinterpret_cast<void*>(&platform)})
                      .Outputs({static_cast<void*>(&compileInfo)})
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingParseContext>();
    ctx->GetPlatformInfo()->Init();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return parseFunc(holder.GetContext<gert::KernelContext>());
}

} // namespace

// covers softmax_v2_base_tiling.cpp:282
// 场景：平台 CORE_NUM/vector_core_cnt 为 0 时，注册的 tiling_parse 取到的 AIV 核数为 0，
//       打印带合法范围（大于 0）的越限 ERROR 日志并返回失败。
TEST(SoftmaxV2LogTextTiling, softmax_v2_log_text_tiling_prepare_rejects_zero_core_num)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("SoftmaxV2"), nullptr);
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages([&] { status = RunTilingParse("0", "196608"); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("Get core num failed, core num: 0, which should be greater than 0"), std::string::npos)
        << messages;
}
