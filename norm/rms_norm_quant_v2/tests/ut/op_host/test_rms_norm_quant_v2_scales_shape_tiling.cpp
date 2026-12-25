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

#include <gtest/gtest.h>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/rms_norm_quant_v2_tiling.h"

namespace {
constexpr size_t TILING_DATA_CAPACITY = 4096U;
constexpr size_t WORKSPACE_ELEMENT_CAPACITY = 4096U;

struct ScalesShapeCase {
    const char* name;
    bool isV3;
    std::vector<int64_t> xDims;
    std::vector<int64_t> gammaDims;
    std::vector<int64_t> scales1Dims;
    const char* expectedError = nullptr;
    uint64_t expectedKey = 0;
};

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape storageShape;
    for (int64_t dim : dims) {
        storageShape.MutableOriginShape().AppendDim(dim);
        storageShape.MutableStorageShape().AppendDim(dim);
    }
    return storageShape;
}

class RmsNormQuantV2ScalesShape : public testing::TestWithParam<ScalesShapeCase> {};

TEST_P(RmsNormQuantV2ScalesShape, validates_scales1_shape_against_gamma)
{
    const auto& testCase = GetParam();
    gert::StorageShape xShape = MakeStorageShape(testCase.xDims);
    gert::StorageShape gammaShape = MakeStorageShape(testCase.gammaDims);
    gert::StorageShape scales1Shape = MakeStorageShape(testCase.scales1Dims);
    gert::StorageShape placeholderShape = MakeStorageShape({1});
    gert::StorageShape rstdShape = MakeStorageShape({1});

    auto tilingData = gert::TilingData::CreateCap(TILING_DATA_CAPACITY);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_ELEMENT_CAPACITY);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    optiling::RmsNormQuantV2CompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    compileInfo.maxUbSize = 245760;
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> version = {{"NpuArch", "3510"}};
    platformInfo.SetPlatformRes("version", version);

    std::vector<gert::StorageShape*> inputShapes = {&xShape, &gammaShape, &scales1Shape, nullptr,
                                                    nullptr, nullptr,     nullptr};
    std::vector<gert::StorageShape*> outputShapes = {&xShape, &placeholderShape};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6F)},
        {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}};
    if (testCase.isV3) {
        outputShapes.push_back(&rstdShape);
        attrs.emplace_back("output_rstd", Ops::NN::AnyValue::CreateFrom<bool>(false));
    }

    gert::TilingContextFaker faker;
    faker.SetOpType(testCase.isV3 ? "RmsNormQuantV3" : "RmsNormQuantV2")
        .NodeIoNum(inputShapes.size(), outputShapes.size())
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo));
    if (testCase.isV3) {
        faker.NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }

    auto holder = faker.NodeAttrs(attrs).TilingData(tilingData.get()).Workspace(workspace).Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    const auto status = Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
    const auto errors = manager.GetRawErrorMessages();
    if (testCase.expectedError != nullptr) {
        EXPECT_EQ(status, ge::GRAPH_FAILED);
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, testCase.expectedError);
    } else {
        ASSERT_EQ(status, ge::GRAPH_SUCCESS);
        EXPECT_TRUE(errors.empty());
        EXPECT_EQ(context->GetTilingKey(), testCase.expectedKey);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Regbase, RmsNormQuantV2ScalesShape,
    testing::Values(
        ScalesShapeCase{"V2AcceptsPerTensorOne", false, {4, 128}, {128}, {1}},
        ScalesShapeCase{"V2AcceptsScalar", false, {4, 128}, {128}, {}},
        ScalesShapeCase{"V2AcceptsMultiDimAllOne", false, {4, 128}, {128}, {1, 1, 1}},
        ScalesShapeCase{"V2AcceptsMatchingGamma1D", false, {4, 128}, {128}, {128}},
        ScalesShapeCase{"V2AcceptsMatchingGammaMultiAxis", false, {2, 4, 128}, {4, 128}, {4, 128}},
        ScalesShapeCase{"V2AcceptsLeadingOneInScale", false, {2, 1, 128}, {128}, {1, 128}},
        ScalesShapeCase{"V2AcceptsLeadingOneInGamma", false, {24, 1, 2560}, {1, 2560}, {2560}},
        ScalesShapeCase{"V2AcceptsLeadingOneMultiAxis", false, {1, 73, 2}, {73, 2}, {1, 73, 2}},
        ScalesShapeCase{"V2AcceptsMultipleLeadingOnes", false, {1, 1, 2}, {2}, {1, 1, 2}},
        ScalesShapeCase{"V2RecomputeLeadingOneInScale", false, {2, 1, 32768}, {32768}, {1, 32768}, nullptr, 1},
        ScalesShapeCase{"V2RejectsMultiRowMatchingX", false, {4, 128}, {128}, {4, 128}, "EZ0016"},
        ScalesShapeCase{"V2RejectsMultiRowUnitGamma", false, {36, 1}, {1}, {36, 1}, "EZ0016"},
        ScalesShapeCase{"V2Rejects3DMultiRow", false, {2, 3, 128}, {128}, {3, 128}, "EZ0016"},
        ScalesShapeCase{
            "V2Rejects8DMultiRow", false, {6, 1, 3, 2, 3, 2, 3, 2}, {3, 2}, {6, 1, 3, 2, 3, 2, 3, 2}, "EZ0016"},
        ScalesShapeCase{"V2RejectsFewerAxesThanGamma", false, {2, 4, 128}, {4, 128}, {128}, "EZ0016"},
        ScalesShapeCase{"V2RejectsBroadcastOnly", false, {4, 128}, {128}, {1, 128}, "EZ0010"},
        ScalesShapeCase{"V2RejectsRankAboveX", false, {128}, {128}, {1, 128}, "EZ0013"},
        ScalesShapeCase{"V2RejectsFlattenedGamma", false, {2, 4, 128}, {4, 128}, {512}, "EZ0010"},
        ScalesShapeCase{"V2RejectsReshapedGamma", false, {2, 4, 128}, {4, 128}, {2, 256}, "EZ0010"},
        ScalesShapeCase{"V2RejectsEmptyTiling", false, {3, 0}, {0}, {0}, "EZ0015"},
        ScalesShapeCase{"V3AcceptsMatchingGamma1D", true, {4, 128}, {128}, {128}},
        ScalesShapeCase{"V3AcceptsLeadingOneInScale", true, {2, 1, 128}, {128}, {1, 128}},
        ScalesShapeCase{"V3AcceptsLeadingOneInGamma", true, {24, 1, 2560}, {1, 2560}, {2560}},
        ScalesShapeCase{"V3RecomputeLeadingOneInGamma", true, {2, 1, 32768}, {1, 32768}, {32768}, nullptr, 1},
        ScalesShapeCase{"V3RejectsMultiRowMatchingX", true, {4, 128}, {128}, {4, 128}, "EZ0016"},
        ScalesShapeCase{"V3RejectsFewerAxesThanGamma", true, {2, 4, 128}, {4, 128}, {128}, "EZ0016"},
        ScalesShapeCase{"V3RejectsTransposedGamma", true, {2, 6, 2}, {6, 2}, {2, 6}, "EZ0010"},
        ScalesShapeCase{"V3RejectsEmptyTiling", true, {3, 0}, {0}, {0}, "EZ0015"}),
    [](const testing::TestParamInfo<ScalesShapeCase>& info) { return std::string(info.param.name); });
} // namespace
