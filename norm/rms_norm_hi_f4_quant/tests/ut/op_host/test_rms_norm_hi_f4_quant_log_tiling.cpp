/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "op_host/op_const_def_nn.h"
#include "op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "tiling_context_faker.h"
#include "ut_op_util.h"
#include "../../../op_host/op_tiling/rms_norm_hi_f4_quant_tiling.h"

using namespace ge;

namespace {
// Runs `action` and returns the text of every message the operator reported to ErrorManager while it ran.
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

gert::StorageShape MakeShape(std::initializer_list<int64_t> dims)
{
    gert::StorageShape shape;
    for (auto dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

// Builds a tiling context; `tilingData` is the buffer returned by gert::TilingData::CreateCap.
gert::KernelRunContextHolder MakeTilingContext(optiling::RmsNormHiF4QuantCompileInfo* compileInfo,
                                               gert::StorageShape& xShape, gert::StorageShape& gammaShape,
                                               gert::StorageShape& betaShape, gert::StorageShape& yShape,
                                               gert::StorageShape& scaleShape, gert::StorageShape& rstdShape,
                                               void* tilingData)
{
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    static fe::PlatFormInfos platform;
    platform.Init();
    return gert::TilingContextFaker()
        .SetOpType("RmsNormHiF4Quant")
        .NodeIoNum(3, 3)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({&xShape, &gammaShape, &betaShape})
        .OutputShapes({&yShape, &scaleShape, &rstdShape})
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, Ops::NN::DT_HIFLOAT4, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, Ops::NN::DT_HIFLOAT4_SCALE, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({})
        .CompileInfo(compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .TilingData(tilingData)
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
        .Build();
}

std::string MakeCompileInfoString(const char* coreNum, const char* ubSize)
{
    return std::string(
               R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": )") +
           ubSize +
           R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": )" +
           coreNum + R"(, "ai_core_cnt": )" + coreNum + R"(, "vector_core_cnt": )" + coreNum + R"(}})";
}

// Runs the registered tiling_parse of `opType` with the platform description built from `coreNum` and `ubSize`.
template <typename CompileInfo>
ge::graphStatus RunTilingParse(const char* opType, const char* coreNum, const char* ubSize)
{
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    const auto text = MakeCompileInfoString(coreNum, ubSize);
    GetPlatFormInfos(text.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platform;
    platform.Init();
    CompileInfo compileInfo{};
    auto parseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType)->tiling_parse;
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

// Exposes the shape checks and PostTiling of the templates through which the log statements under test are reached.
struct ShapeCheckProbe : optiling::RmsNormHiF4QuantRFullLoadTiling {
    using RmsNormHiF4QuantRFullLoadTiling::RmsNormHiF4QuantRFullLoadTiling;
    ge::graphStatus CheckInputShape() { return CheckInputShapeValue(); }
    ge::graphStatus CheckOutputShape() { return CheckOutputShapeValue(); }
    void SetBetaFlag(bool enabled) { betaFlag_ = enabled ? 1U : 0U; }
    void SetNumCol(uint64_t numCol) { numCol_ = numCol; }
};

struct RFullLoadPostTilingProbe : optiling::RmsNormHiF4QuantRFullLoadTiling {
    using RmsNormHiF4QuantRFullLoadTiling::RmsNormHiF4QuantRFullLoadTiling;
    ge::graphStatus PostTilingWithReport() { return PostTiling(); }
};

struct ReduceEmptyProbe : optiling::RmsNormHiF4QuantReduceEmptyTiling {
    using RmsNormHiF4QuantReduceEmptyTiling::RmsNormHiF4QuantReduceEmptyTiling;
    void SetShape(uint64_t numCol, uint64_t numRow)
    {
        numCol_ = numCol;
        numRow_ = numRow;
    }
    ge::graphStatus PostTilingWithReport() { return PostTiling(); }
};
} // namespace

// beta 的形状与 gamma 不一致时，输入 shape 校验拒绝并给出两个形状
TEST(RmsNormHiF4QuantLogTiling, input_shape_value_rejects_beta_shape_mismatch)
{
    optiling::RmsNormHiF4QuantCompileInfo compileInfo{};
    auto xShape = MakeShape({8, 64});
    auto gammaShape = MakeShape({64});
    auto betaShape = MakeShape({65});
    auto yShape = MakeShape({8, 64});
    auto scaleShape = MakeShape({8, 1, 1});
    auto rstdShape = MakeShape({8, 1, 1});
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeTilingContext(&compileInfo, xShape, gammaShape, betaShape, yShape, scaleShape, rstdShape,
                                    tilingData.get());
    ShapeCheckProbe tiling(holder.GetContext<gert::TilingContext>());
    tiling.SetBetaFlag(true);
    EXPECT_EQ(tiling.CheckInputShape(), ge::GRAPH_FAILED);
}

// y 的形状与 x 不一致时，输出 shape 校验拒绝并给出两个形状
TEST(RmsNormHiF4QuantLogTiling, output_shape_value_rejects_y_shape_mismatch)
{
    optiling::RmsNormHiF4QuantCompileInfo compileInfo{};
    auto xShape = MakeShape({8, 64});
    auto gammaShape = MakeShape({64});
    auto betaShape = MakeShape({64});
    auto yShape = MakeShape({8, 65});
    auto scaleShape = MakeShape({8, 1, 1});
    auto rstdShape = MakeShape({8, 1, 1});
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeTilingContext(&compileInfo, xShape, gammaShape, betaShape, yShape, scaleShape, rstdShape,
                                    tilingData.get());
    ShapeCheckProbe tiling(holder.GetContext<gert::TilingContext>());
    tiling.SetNumCol(64);
    EXPECT_EQ(tiling.CheckOutputShape(), ge::GRAPH_FAILED);
}

// 行列都不为 0 时 ReduceEmpty 模板不适用
TEST(RmsNormHiF4QuantLogTiling, reduce_empty_template_is_not_applicable_when_row_and_col_are_non_zero)
{
    optiling::RmsNormHiF4QuantCompileInfo compileInfo{};
    auto xShape = MakeShape({8, 64});
    auto gammaShape = MakeShape({64});
    auto yShape = MakeShape({8, 64});
    auto scaleShape = MakeShape({8, 1, 1});
    auto rstdShape = MakeShape({8, 1, 1});
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto holder = MakeTilingContext(&compileInfo, xShape, gammaShape, gammaShape, yShape, scaleShape, rstdShape,
                                    tilingData.get());
    ReduceEmptyProbe tiling(holder.GetContext<gert::TilingContext>());
    tiling.SetShape(64, 8);
    EXPECT_FALSE(tiling.IsCapable());
}

// tiling data 容量小于 tiling data 大小时，RFullLoad 模板的 PostTiling 拒绝并给出两个字节数
TEST(RmsNormHiF4QuantLogTiling, r_full_load_post_tiling_rejects_small_tiling_data_capacity)
{
    optiling::RmsNormHiF4QuantCompileInfo compileInfo{};
    auto xShape = MakeShape({8, 64});
    auto gammaShape = MakeShape({64});
    auto yShape = MakeShape({8, 64});
    auto scaleShape = MakeShape({8, 1, 1});
    auto rstdShape = MakeShape({8, 1, 1});
    auto tilingData = gert::TilingData::CreateCap(8);
    auto holder = MakeTilingContext(&compileInfo, xShape, gammaShape, gammaShape, yShape, scaleShape, rstdShape,
                                    tilingData.get());
    RFullLoadPostTilingProbe tiling(holder.GetContext<gert::TilingContext>());
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages([&] { status = tiling.PostTilingWithReport(); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("actual tiling data size "), std::string::npos) << messages;
    EXPECT_NE(messages.find(" bytes > context tiling data size 8 bytes"), std::string::npos) << messages;
}

// tiling data 容量小于 tiling data 大小时，ReduceEmpty 模板的 PostTiling 拒绝并给出两个字节数
TEST(RmsNormHiF4QuantLogTiling, reduce_empty_post_tiling_rejects_small_tiling_data_capacity)
{
    optiling::RmsNormHiF4QuantCompileInfo compileInfo{};
    auto xShape = MakeShape({8, 64});
    auto gammaShape = MakeShape({64});
    auto yShape = MakeShape({8, 64});
    auto scaleShape = MakeShape({8, 1, 1});
    auto rstdShape = MakeShape({8, 1, 1});
    auto tilingData = gert::TilingData::CreateCap(8);
    auto holder = MakeTilingContext(&compileInfo, xShape, gammaShape, gammaShape, yShape, scaleShape, rstdShape,
                                    tilingData.get());
    ReduceEmptyProbe tiling(holder.GetContext<gert::TilingContext>());
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages([&] { status = tiling.PostTilingWithReport(); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("actual tiling data size "), std::string::npos) << messages;
    EXPECT_NE(messages.find(" bytes > context tiling data size 8 bytes"), std::string::npos) << messages;
}

// 平台核数为 0 时 TilingPrepare 拒绝，并给出核数与合法取值
TEST(RmsNormHiF4QuantLogTiling, tiling_prepare_rejects_zero_core_num)
{
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages(
        [&] { status = RunTilingParse<optiling::RmsNormHiF4QuantCompileInfo>("RmsNormHiF4Quant", "0", "196608"); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("Get core num failed, core num: 0, which should be greater than 0."), std::string::npos)
        << messages;
}

// 平台 UB 大小为 0 时 TilingPrepare 拒绝，并给出 UB 大小
TEST(RmsNormHiF4QuantLogTiling, tiling_prepare_rejects_zero_ub_size)
{
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto messages = CollectReportedMessages(
        [&] { status = RunTilingParse<optiling::RmsNormHiF4QuantCompileInfo>("RmsNormHiF4Quant", "32", "0"); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_NE(messages.find("Get ub size failed, total ub size: 0 bytes."), std::string::npos) << messages;
}
