/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
// 与 op_host/add_layer_norm_tiling.h 中 optiling::AddLayerNormCompileInfo 布局一致的本地定义
// （同目录既有用例同此做法）。
struct LogTextAddLayerNormCompileInfo {
    int64_t aivCoreNum_ = 0;
    int64_t sysWorkspaceSize_ = 0;
    uint64_t ubSize_ = 0;
    int64_t vecRegSize_ = 0;
    int64_t blockSize_ = 0;
    bool isAscend950_ = false;
};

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

// Ascend950 平台的 compile info：GetPlatFormInfos 由其中的 socVersion 得到 NpuArch 3510，
// 使 tiling 走 RegBase 实现。
std::string MakeRegbaseCompileInfoString()
{
    return R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend950"}
                          })";
}

// 把 compile info 字符串解析出的 SoCInfo/AICoreSpec/version 写入平台信息。
void SetPlatformResource(const std::string& compileInfoString, fe::PlatFormInfos& platformInfo)
{
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> version;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics, version);

    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetCoreNumByCoreType("AICore");
    platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platformInfo.SetPlatformRes("version", version);
}
} // namespace

// covers add_layer_norm_tiling_arch35.cpp:218
// 场景：Ascend950（RegBase）下 x1/x2=[3,4]、gamma/beta=[4]、bias=[6,4]；bias 的元素数 24 既不等于
//       x1 的 12 也不等于 gamma 的 4，BiasShapeProcess 打印给出两个期望 shape size 的越限日志并使 tiling 失败。
TEST(AddLayerNormLogTextTiling, add_layer_norm_log_text_bias_size_mismatch)
{
    gert::StorageShape x_shape = {{3, 4}, {3, 4}};
    gert::StorageShape gamma_shape = {{4}, {4}};
    gert::StorageShape bias_shape = {{6, 4}, {6, 4}};
    gert::StorageShape y_shape = {{3, 4}, {3, 4}};
    gert::StorageShape reduce_shape = {{3, 1}, {3, 1}};

    const std::string compile_info_string = MakeRegbaseCompileInfoString();
    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    LogTextAddLayerNormCompileInfo compile_info;

    std::string op_type("AddLayerNorm");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    ASSERT_NE(tiling_func, nullptr);
    ASSERT_NE(tiling_parse_func, nullptr);

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    SetPlatformResource(compile_info_string, *kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo());

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    // TilingPrepare 按与 tiling 相同的 NpuArch 判定置位 isAscend950_，据此确认该平台被识别为 RegBase。
    ASSERT_TRUE(compile_info.isAscend950_);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&x_shape, &x_shape, &gamma_shape, &gamma_shape, &bias_shape})
                      .OutputShapes({&y_shape, &reduce_shape, &reduce_shape, &y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                                  {"additional_output", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetPlatformResource(compile_info_string, *tiling_context->GetPlatformInfo());

    // 非 RegBase 实现对 bias 没有元素数检查；tiling 失败且上报了 bias 的越限消息，
    // 说明走的是 RegBase 实现的被测分支。
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages([&] { status = tiling_func(tiling_context); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("equal to the shape size of x1 and x2 (12) or the shape size of gamma (4)"),
              std::string::npos)
        << messages;
    EXPECT_NE(messages.find("24"), std::string::npos) << messages;
}
