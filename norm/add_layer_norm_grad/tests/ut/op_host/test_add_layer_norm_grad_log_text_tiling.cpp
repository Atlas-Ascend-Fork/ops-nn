/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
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

// InferShape 用例覆盖的是 DEBUG 日志，只有全局日志级别为 DEBUG 时才会格式化输出；
// fixture 临时切换级别，结束后恢复为启动时的取值。
class AddLayerNormGradLogTextTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        const char* level = getenv("ASCEND_GLOBAL_LOG_LEVEL");
        hadLogLevel_ = (level != nullptr);
        savedLogLevel_ = (level == nullptr) ? "" : level;
        setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", true);
    }

    static void TearDownTestCase()
    {
        if (hadLogLevel_) {
            setenv("ASCEND_GLOBAL_LOG_LEVEL", savedLogLevel_.c_str(), true);
        } else {
            unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
        }
    }

private:
    static bool hadLogLevel_;
    static std::string savedLogLevel_;
};

bool AddLayerNormGradLogTextTiling::hadLogLevel_ = false;
std::string AddLayerNormGradLogTextTiling::savedLogLevel_;

namespace {
// 与 op_host/add_layer_norm_grad_tiling.h 中 optiling::AddLayerNormGradCompileInfo 布局一致的本地定义
// （同目录既有用例同此做法）。
struct LogTextAddLayerNormGradCompileInfo {
    int32_t totalCoreNum = 0;
    uint64_t ubSizePlatForm = 0;
    bool isRegBase = false;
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
// 使 tiling 走 arch35（RegBase）实现。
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

// covers add_layer_norm_grad_infershape.cpp:37
// 场景：gamma 为 2 维 [1,8] 时执行注册的 InferShape，循环逐维打印 gamma shape 的 DEBUG 日志；
//       推导成功，dx 等于 dy，dgamma/dbeta 等于 gamma。
TEST_F(AddLayerNormGradLogTextTiling, add_layer_norm_grad_log_text_infer_shape_logs_gamma_dims)
{
    auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl("AddLayerNormGrad");
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->infer_shape, nullptr);

    // 输入顺序：dy, x1, x2, mean, rstd, gamma, dsum；输出是出参，shape 由 InferShape 写入。
    gert::StorageShape dy = {{4, 1, 8}, {4, 1, 8}};
    gert::StorageShape mean = {{4, 1, 1}, {4, 1, 1}};
    gert::StorageShape gamma = {{1, 8}, {1, 8}};
    gert::Shape dx, dgamma, dbeta;
    auto holder = gert::InferShapeContextFaker()
                      .SetOpType("AddLayerNormGrad")
                      .NodeIoNum(7, 3)
                      .InputShapes({&dy, &dy, &dy, &mean, &mean, &gamma, &dy})
                      .OutputShapes({&dx, &dgamma, &dbeta})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_NE(context, nullptr);
    // 循环按 gamma 的维数逐维打印被测 DEBUG 日志（本例 2 维，打印 2 条）。
    EXPECT_EQ(op_impl->infer_shape(context), ge::GRAPH_SUCCESS);

    const gert::Shape* dx_shape = context->GetOutputShape(0);
    const gert::Shape* dgamma_shape = context->GetOutputShape(1);
    const gert::Shape* dbeta_shape = context->GetOutputShape(2);
    ASSERT_NE(dx_shape, nullptr);
    ASSERT_NE(dgamma_shape, nullptr);
    ASSERT_NE(dbeta_shape, nullptr);
    EXPECT_EQ(dx_shape->GetDimNum(), 3U);
    EXPECT_EQ(dx_shape->GetDim(0), 4);
    EXPECT_EQ(dx_shape->GetDim(1), 1);
    EXPECT_EQ(dx_shape->GetDim(2), 8);
    for (const gert::Shape* shape : {dgamma_shape, dbeta_shape}) {
        EXPECT_EQ(shape->GetDimNum(), 2U);
        EXPECT_EQ(shape->GetDim(0), 1);
        EXPECT_EQ(shape->GetDim(1), 8);
    }
}

// covers add_layer_norm_grad_tiling_arch35.cpp:383
// 场景：Ascend950（RegBase）下 dy/x1/x2/dx=[3,1,4]、gamma/dgamma/dbeta=[5]、mean/rstd=[3,1,1]；
//       秩、同形状、非空等检查都通过，但 gamma[0]=5 与 dy 的最后一维 4 不一致使 CheckDyGammaMean 返回 false，
//       随后执行改写后的 ERROR 日志并使 tiling 失败。
TEST_F(AddLayerNormGradLogTextTiling, add_layer_norm_grad_log_text_dy_gamma_mean_constraint)
{
    gert::StorageShape dy_shape = {{3, 1, 4}, {3, 1, 4}};
    gert::StorageShape mean_shape = {{3, 1, 1}, {3, 1, 1}};
    gert::StorageShape gamma_shape = {{5}, {5}};

    const std::string compile_info_string = MakeRegbaseCompileInfoString();
    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    LogTextAddLayerNormGradCompileInfo compile_info;

    std::string op_type("AddLayerNormGrad");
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
    // 只有 arch35 的 TilingPrepare 会置位 isRegBase，据此确认该平台被识别为 RegBase
    // （tiling 与 parse 用同一判定）。
    ASSERT_TRUE(compile_info.isRegBase);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(7, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&dy_shape, &dy_shape, &dy_shape, &mean_shape, &mean_shape, &gamma_shape, &dy_shape})
                      .OutputShapes({&dy_shape, &gamma_shape, &gamma_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    SetPlatformResource(compile_info_string, *tiling_context->GetPlatformInfo());

    // CheckDyGammaMean 返回 false 后紧接的被测语句只打日志不上报；tiling 失败且已上报
    // CheckDyGammaMean 的原因，即证明走到了该语句。
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages([&] { status = tiling_func(tiling_context); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("The 0 dim of gamma should be equal to the 2 dim of dy"), std::string::npos) << messages;
}
