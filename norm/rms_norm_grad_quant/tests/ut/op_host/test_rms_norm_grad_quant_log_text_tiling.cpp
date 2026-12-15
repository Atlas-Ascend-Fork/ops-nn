/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "op_host/op_const_def_nn.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "test_rms_norm_grad_quant_tiling.h"
#include "tiling_context_faker.h"
#include "ut_op_util.h"
#include "../../../op_host/rms_norm_grad_quant_tiling.h"

using namespace ge;

namespace {
using ErrSnapshot = std::decay_t<decltype(ErrorManager::GetInstance().GetRawErrorMessages())>;

// 运行 action，收集期间算子上报到 ErrorManager 的全部错误条目
template <typename Action>
ErrSnapshot CollectReportedErrors(Action action)
{
    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    action();
    return manager.GetRawErrorMessages();
}

// 把 error_id 等于 errorId 的条目拼成文本，每条一行：<error_message> | <key>=<value>;...；errorId 为空串时不过滤
std::string Describe(const ErrSnapshot& errors, const char* errorId)
{
    std::string text;
    for (const auto& error : errors) {
        if (errorId[0] != '\0' && error.error_id != errorId) {
            continue;
        }
        text += error.error_message + " | ";
        for (const auto& field : error.args_map) {
            text += field.first + "=" + field.second + ";";
        }
        text += "\n";
    }
    return text;
}

constexpr int64_t ROWS = 8;
constexpr int64_t COLS = 64;

// 依次为 dy、x、rstd、gamma、scalesX 的合法 dtype（dy 为 FLOAT16）
const std::vector<ge::DataType> kValidDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16,
                                                ge::DT_FLOAT};

std::string MakeCompileInfoString(const char* ubSize)
{
    return std::string(
               R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, )"
               R"("Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, )"
               R"("Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": )") +
           ubSize +
           R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, )"
           R"("CORE_NUM": 64, "socVersion": "Ascend950"}})";
}

// 直接驱动 RmsNormGradQuantRegbaseTiling::DoTiling，保证执行的是 RegBase 模板（模板注册表还会尝试 Empty/BigM，
// 它们的 dtype 校验文案与本文件无关）。输入为 dy/x=[8,64]、rstd=[8]、gamma=[64]、scalesX=[1]，不带 offsetX；
// 平台 UB 大小取自 ubSize，tiling data 缓冲区容量为 tilingDataCapacity 字节。
// tilingDataSizeOut：返回 tiling 结束后 raw tiling data 的数据长度，用于区分“容量预检查拒绝”与“已写入 tiling data”。
ge::graphStatus RunRegbaseTiling(const std::vector<ge::DataType>& inputDtypes, const char* ubSize,
                                 size_t tilingDataCapacity, ErrSnapshot& reported, size_t* tilingDataSizeOut = nullptr)
{
    gert::StorageShape dyShape = {{ROWS, COLS}, {ROWS, COLS}};
    gert::StorageShape rstdShape = {{ROWS}, {ROWS}};
    gert::StorageShape gammaShape = {{COLS}, {COLS}};
    gert::StorageShape scalesXShape = {{1}, {1}};
    gert::StorageShape dxOutShape = {{ROWS, COLS}, {ROWS, COLS}};
    gert::StorageShape dgammaOutShape = {{COLS}, {COLS}};
    std::vector<gert::StorageShape*> inputShapes = {&dyShape, &dyShape, &rstdShape, &gammaShape, &scalesXShape};
    std::vector<gert::StorageShape*> outputShapes = {&dxOutShape, &dgammaOutShape};

    const std::string compileInfoString = MakeCompileInfoString(ubSize);
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platform;
    platform.Init();
    optiling::RmsNormGradQuantCompileInfo compileInfo;

    auto tilingData = gert::TilingData::CreateCap(tilingDataCapacity);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("RmsNormGradQuant")
                      .NodeIoNum(6, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 0})
                      .InputShapes(inputShapes)
                      .OutputShapes(outputShapes)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platform))
                      .NodeInputTd(0, inputDtypes[0], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtypes[1], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, inputDtypes[2], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, inputDtypes[3], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, inputDtypes[4], ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_HIFLOAT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"quantMode", Ops::NN::AnyValue::CreateFrom<std::string>("static")},
                                  {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(34)}})
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(context->GetPlatformInfo(), nullptr);
    if (context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    optiling::RmsNormGradQuantRegbaseTiling tiling(context);
    ge::graphStatus status = ge::GRAPH_FAILED;
    reported = CollectReportedErrors([&] { status = tiling.DoTiling(); });
    if (tilingDataSizeOut != nullptr && context->GetRawTilingData() != nullptr) {
        *tilingDataSizeOut = context->GetRawTilingData()->GetDataSize();
    }
    return status;
}
} // namespace

// covers rms_norm_grad_quant_regbase_tiling.cpp:436
// gamma 为 BF16 而 dy 为 FLOAT16 时 dtype 校验拒绝，上报的 incorrect_dtype 同时给出 gamma 与 dy 的 dtype
TEST(RmsNormGradQuantLogTextTiling, gamma_dtype_report_includes_dy_dtype)
{
    auto dtypes = kValidDtypes;
    dtypes[3] = ge::DT_BF16;
    ErrSnapshot errors;
    const auto status = RunRegbaseTiling(dtypes, "245760", 4096, errors);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    const auto reported = Describe(errors, "EZ0020");
    EXPECT_NE(reported.find("param_name=gamma;"), std::string::npos) << Describe(errors, "");
    EXPECT_NE(reported.find("incorrect_dtype=DT_BFLOAT16 (dtype of dy is DT_FLOAT16);"), std::string::npos)
        << Describe(errors, "");
}

// covers rms_norm_grad_quant_regbase_tiling.cpp:454
// scalesX 为 INT32 而 dy 为 FLOAT16 时 dtype 校验拒绝，上报的 incorrect_dtype 同时给出 scalesX 与 dy 的 dtype
TEST(RmsNormGradQuantLogTextTiling, scale_x_dtype_report_includes_dy_dtype)
{
    auto dtypes = kValidDtypes;
    dtypes[4] = ge::DT_INT32;
    ErrSnapshot errors;
    const auto status = RunRegbaseTiling(dtypes, "245760", 4096, errors);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    const auto reported = Describe(errors, "EZ0020");
    EXPECT_NE(reported.find("param_name=scaleX;"), std::string::npos) << Describe(errors, "");
    EXPECT_NE(reported.find("incorrect_dtype=DT_INT32 (dtype of dy is DT_FLOAT16);"), std::string::npos)
        << Describe(errors, "");
}

// covers rms_norm_grad_quant_regbase_tiling.cpp:766（框架契约类失败按内部码 EZ9999 上报，ops-nn !19666）
// 平台 UB 只有 1 字节时 dgamma 放不下一行（maxRowsNumDG_ 为 0），CalcTilingDataDgamma 失败，DoOpTiling 记录 dgamma 的
// 失败日志后返回失败。该日志走 OP_LOGE_WITHOUT_REPORT，不进 ErrorManager；以 CalcTilingDataDgamma
// 上报的失败原因证明走到了 :765 的检查。
TEST(RmsNormGradQuantLogTextTiling, do_op_tiling_logs_when_dgamma_tiling_fails)
{
    ErrSnapshot errors;
    const auto status = RunRegbaseTiling(kValidDtypes, "1", 4096, errors);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    const auto reported = Describe(errors, "EZ9999");
    EXPECT_NE(reported.find("CalcTilingDataDgamma: maxRowsNumDG_ is 0;"), std::string::npos) << Describe(errors, "");
}

// covers rms_norm_grad_quant_regbase_tiling.cpp:591（框架契约类失败按内部码 EZ9999 上报，ops-nn !19666）
// tiling data 容量（8 字节）小于 tiling data 大小时，PostTiling 的容量预检查先拒绝。本补丁修改的 memcpy_s 分支
// （:608-613）排在预检查之后：容量不小于 tiling data 大小时 memcpy_s 必然成功，因此该分支在不改源码的前提下不可达。
TEST(RmsNormGradQuantLogTextTiling, post_tiling_small_capacity_is_rejected_by_precheck)
{
    ErrSnapshot errors;
    size_t tilingDataSize = static_cast<size_t>(-1);
    const auto status = RunRegbaseTiling(kValidDtypes, "245760", 8, errors, &tilingDataSize);
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    const auto reported = Describe(errors, "EZ9999");
    // EZ9999 内部码的文案在 error_message 且约 70 字符截断，容量数值断不到；用副作用补足判别力：
    // 容量预检查必须在写入 tiling data 之前拒绝，因此数据长度保持为 0（若走到 SaveToBuffer 则会变成 tiling data
    // 的大小）。
    EXPECT_NE(reported.find("PostTiling: tiling data size "), std::string::npos) << Describe(errors, "");
    EXPECT_NE(reported.find("exceeds the tiling buffer capacity"), std::string::npos) << Describe(errors, "");
    EXPECT_EQ(tilingDataSize, 0U);
}
