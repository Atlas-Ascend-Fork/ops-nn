/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_add_rms_norm_dynamic_quant_log_text_tiling.cpp
 * \brief add_rms_norm_dynamic_quant arch35 日志文本改动的 tiling 用例
 */

#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "../../../../op_host/arch35/add_rms_norm_dynamic_quant_tiling_arch35.h"

namespace {
using ErrSnapshot = std::decay_t<decltype(ErrorManager::GetInstance().GetRawErrorMessages())>;

// Runs `action` and returns every error the operator reported to ErrorManager while it ran.
template <typename Action>
ErrSnapshot CollectReportedErrors(Action action)
{
    auto& manager = ErrorManager::GetInstance();
    EXPECT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    action();
    return manager.GetRawErrorMessages();
}

// Exposes PostTiling of the ReduceEmpty template, through which the log statement under test is reached.
struct EmptyPostTilingProbe : optiling::AddRmsNormDynamicQuantEmptyTiling {
    using AddRmsNormDynamicQuantEmptyTiling::AddRmsNormDynamicQuantEmptyTiling;
    ge::graphStatus PostTilingWithReport() { return PostTiling(); }
};

// x1/x2 are [3, 1, 640], gamma/smooth_scale1/smooth_scale2 are [640] and both quantized outputs are active.
// `compileInfo`, `platform` and `workspace` must outlive the returned context; `tilingData` is the buffer
// returned by gert::TilingData::CreateCap.
gert::KernelRunContextHolder MakeContext(optiling::AddRmsNormDynamicQuantCompileInfo* compileInfo,
                                         fe::PlatFormInfos* platform, const void* tilingData,
                                         const gert::ContinuousVector* workspace, ge::DataType inputDtype)
{
    gert::StorageShape inputShape = {{3, 1, 640}, {3, 1, 640}};
    gert::StorageShape gammaShape = {{640}, {640}};
    gert::StorageShape outShape = {{3, 1, 640}, {3, 1, 640}};
    gert::StorageShape reduceShape = {{3, 1}, {3, 1}};
    const int64_t dstType = static_cast<int64_t>(ge::DT_INT8);
    return gert::TilingContextFaker()
        .SetOpType("AddRmsNormDynamicQuant")
        .NodeIoNum(5, 5)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({&inputShape, &inputShape, &gammaShape, &gammaShape, &gammaShape})
        .OutputShapes({&outShape, &outShape, &outShape, &reduceShape, &reduceShape})
        .CompileInfo(compileInfo)
        .PlatformInfo(platform)
        .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6f)},
                    {"output_mask", Ops::NN::AnyValue::CreateFrom<std::vector<bool>>(std::vector<bool>{true, true})},
                    {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(dstType)}})
        .TilingData(tilingData)
        .Workspace(workspace)
        .Build();
}
} // namespace

class AddRmsNormDynamicQuantLogTextTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddRmsNormDynamicQuantLogTextTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AddRmsNormDynamicQuantLogTextTiling TearDown" << std::endl; }
};

// covers add_rms_norm_dynamic_quant_tiling_base_arch35.cpp:35
// 直接调用 CheckDtypeVaild 且 dtype 不在支持列表中：该语句通过 OP_LOGE_WITHOUT_REPORT 只写 plog、不上报 ErrorManager，
// 用例用返回值和“ErrorManager 无新增上报”固定这一行为；对照 dtype 在列表内时返回成功。
TEST_F(AddRmsNormDynamicQuantLogTextTiling, check_dtype_valid_rejects_unsupported_dtype_without_report)
{
    optiling::AddRmsNormDynamicQuantCompileInfo compileInfo;
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto holder = MakeContext(&compileInfo, &platform, tilingData.get(),
                              reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()), ge::DT_FLOAT16);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormDynamicQuantRegbaseTiling tiling(context);

    ge::DataType floatType = ge::DT_FLOAT;
    std::vector<ge::DataType> supportedXGammaDtypes = {ge::DataType::DT_FLOAT16, ge::DataType::DT_BF16};
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors(
        [&] { status = tiling.CheckDtypeVaild(floatType, supportedXGammaDtypes, "x1"); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    EXPECT_TRUE(errors.empty());

    ge::DataType float16Type = ge::DT_FLOAT16;
    const auto controlErrors = CollectReportedErrors(
        [&] { status = tiling.CheckDtypeVaild(float16Type, supportedXGammaDtypes, "x1"); });
    EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(controlErrors.empty());
}

// covers add_rms_norm_dynamic_quant_tiling_base_arch35.cpp:35
// 走 GetShapeAttrsInfo 的真实路径：x1/x2/gamma 均为白名单外的 fp32，CheckInputDtype 中对 x1 的 CheckDtypeVaild 失败
// （执行该语句）后紧随的上报给出 EZ0019（参数 x1、dtype fp32、应为 fp16 或 bf16），tiling 整体失败。
TEST_F(AddRmsNormDynamicQuantLogTextTiling, input_dtype_rejects_unsupported_x1_dtype_through_tiling_path)
{
    optiling::AddRmsNormDynamicQuantCompileInfo compileInfo;
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto holder = MakeContext(&compileInfo, &platform, tilingData.get(),
                              reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()), ge::DT_FLOAT);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormDynamicQuantRegbaseTiling tiling(context);
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors([&] { status = tiling.GetShapeAttrsInfo(); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0019");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "x1");
    EXPECT_EQ(errors[0].args_map.at("incorrect_dtype"), Ops::Base::ToString(ge::DT_FLOAT));
    EXPECT_EQ(errors[0].args_map.at("correct_dtype"), "float16 or bf16");
}

// covers add_rms_norm_dynamic_quant_tiling_empty.cpp:84
// tiling data 的容量只有 8 字节（小于 Empty 模板 tiling data 的大小）时，Empty 模板的 PostTiling 拒绝，
// 并在 ErrorManager 中给出带单位的新文本：实际的 tiling data 字节数和上下文的 tiling data 字节数。
TEST_F(AddRmsNormDynamicQuantLogTextTiling, empty_post_tiling_rejects_small_tiling_data_capacity)
{
    constexpr size_t capacity = 8U;
    const size_t tilingDataBytes = sizeof(AddRmsNormDynamicQuantEmptyTilingData);
    ASSERT_GT(tilingDataBytes, capacity);
    optiling::AddRmsNormDynamicQuantCompileInfo compileInfo;
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto tilingData = gert::TilingData::CreateCap(capacity);
    ASSERT_NE(tilingData, nullptr);
    auto holder = MakeContext(&compileInfo, &platform, tilingData.get(),
                              reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()), ge::DT_FLOAT16);
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetRawTilingData(), nullptr);
    ASSERT_EQ(context->GetRawTilingData()->GetCapacity(), capacity);
    EmptyPostTilingProbe tiling(context);
    ge::graphStatus status = ge::GRAPH_SUCCESS;
    const auto errors = CollectReportedErrors([&] { status = tiling.PostTilingWithReport(); });
    EXPECT_EQ(status, ge::GRAPH_FAILED);
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ9999");
    const std::string expected = "actual tiling data size " + std::to_string(tilingDataBytes) +
                                 " bytes > context tiling data size " + std::to_string(capacity) + " bytes";
    EXPECT_NE(errors[0].error_message.find(expected), std::string::npos) << errors[0].error_message;
}
