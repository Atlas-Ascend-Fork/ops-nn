/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "base/err_mgr.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "loss/binary_cross_entropy/op_host/arch35/binary_cross_entropy_tiling_arch35.h"

using namespace std;
using namespace ge;
using namespace ut_util;

class BinaryCrossEntropyTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BinaryCrossEntropyTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BinaryCrossEntropyTilingTest TearDown" << std::endl; }
};

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics, bool setCoreNum = true)
{
    string hardwareInfo = setCoreNum ? R"({
        "hardware_info": {"UB_SIZE": 253952, "CORE_NUM": 64}
                          })" :
                                       R"({
        "hardware_info": {"UB_SIZE": 253952}
                          })";
    GetPlatFormInfos(hardwareInfo.c_str(), socInfos, aicoreSpec, intrinsics);

    platFormInfo.Init();
}

static void DoBceTilingDtypeCase(ge::DataType xDtype, ge::DataType yDtype, ge::DataType weightDtype, bool hasWeight,
                                 std::string reduction, ge::graphStatus expectedStatus, bool setCoreNum = true)
{
    fe::PlatFormInfos platFormInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> socVersion = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    InitPlatForm(platFormInfo, socInfos, aicoreSpec, intrinsics, setCoreNum);

    optiling::BinaryCrossEntropyCompileInfo compileInfo;
    compileInfo.dtype = xDtype;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;
    std::string opType("BinaryCrossEntropy");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);

    string compileInfoStr = R"({
        "device_id": null})";

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platFormInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    gert::StorageShape xShape = {{2048, 1, 48}, {2048, 1, 48}};
    gert::StorageShape yShape = {{2048, 1, 48}, {2048, 1, 48}};
    gert::StorageShape wShape = {{2048, 1, 48}, {2048, 1, 48}};
    gert::StorageShape oShape = {{2048, 1, 48}, {2048, 1, 48}};
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(16 * 4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);

    gert::TilingContextFaker builder;
    builder.SetOpType(opType);
    if (hasWeight) {
        builder.NodeIoNum(3, 1).IrInstanceNum({1, 1, 1}).InputShapes({&xShape, &yShape, &wShape});
    } else {
        builder.NodeIoNum(2, 1).IrInstanceNum({1, 1}).InputShapes({&xShape, &yShape});
    }
    builder.OutputShapes({&oShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
        .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, yDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (hasWeight) {
        builder.NodeInputTd(2, weightDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    builder.NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(reduction)}})
        .TilingData(param.get())
        .Workspace(wsSize);
    auto holder = builder.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    EXPECT_EQ(tilingFunc(tiling_context), expectedStatus);
}

// tiling 全路径矩阵：dtype(fp16/bf16/fp32) × reduction(none/mean/sum) × weight(有/无)，
// 覆盖 DoElewiseTiling/DoReduceTiling 全分支（CI 增量覆盖率门禁按整文件统计）
TEST_F(BinaryCrossEntropyTilingTest, binary_cross_entropy_tiling_matrix)
{
    const ge::DataType dtypes[] = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT};
    const std::string reductions[] = {"none", "mean", "sum"};
    for (auto dtype : dtypes) {
        for (const auto& reduction : reductions) {
            DoBceTilingDtypeCase(dtype, dtype, dtype, false, reduction, ge::GRAPH_SUCCESS);
            DoBceTilingDtypeCase(dtype, dtype, dtype, true, reduction, ge::GRAPH_SUCCESS);
        }
    }
}

TEST_F(BinaryCrossEntropyTilingTest, reduce_lower_error_is_not_rereported)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    DoBceTilingDtypeCase(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, false, "sum", ge::GRAPH_FAILED, false);
    auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_GE(errors.size(), 1U);
    ASSERT_LE(errors.size(), 2U);
    EXPECT_EQ(std::string(errors[0].error_id.get()), "EZ0026");
    std::map<std::string, std::string> fields;
    for (size_t i = 0; i < errors[0].args_key.size(); ++i) {
        fields.emplace(errors[0].args_key[i].get(), errors[0].args_value[i].get());
    }
    EXPECT_EQ(fields.at("param_name"), "vectorCoreNum");
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
