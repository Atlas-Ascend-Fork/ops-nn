/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "../../../op_host/rms_norm_quant_v2_tiling.h"

namespace {
struct ZeroPointsDtypeCase {
    const char* name;
    ge::DataType xType;
    ge::DataType scaleType;
    ge::DataType zeroPoints1Type;
    ge::DataType zeroPoints2Type;
    bool hasScales2;
    bool hasZeroPoints1;
    bool hasZeroPoints2;
    ge::graphStatus expected;
};

class RmsNormQuantV2DtypeTilingForTest : public optiling::RmsNormQuantV2RegbaseTilingFullLoad {
public:
    explicit RmsNormQuantV2DtypeTilingForTest(gert::TilingContext* context)
        : optiling::RmsNormQuantV2RegbaseTilingFullLoad(context)
    {}

    ge::graphStatus ValidateInputs() { return optiling::RmsNormQuantV2RegbaseTilingBase::GetShapeAttrsInfo(); }
};

class RmsNormQuantV2ZeroPointsDtype : public testing::TestWithParam<ZeroPointsDtypeCase> {};

TEST_P(RmsNormQuantV2ZeroPointsDtype, validates_zero_points_dtype_relationships)
{
    const auto& testCase = GetParam();
    gert::StorageShape xShape = {{2, 64}, {2, 64}};
    gert::StorageShape gammaShape = {{64}, {64}};
    gert::StorageShape scaleShape = {{1}, {1}};
    gert::StorageShape placeholderShape = {{1}, {1}};
    auto tilingData = gert::TilingData::CreateCap(4096U);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096U);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    optiling::RmsNormQuantV2CompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("RmsNormQuantV2")
                      .NodeIoNum(7, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &scaleShape, testCase.hasScales2 ? &scaleShape : nullptr,
                                    testCase.hasZeroPoints1 ? &scaleShape : nullptr,
                                    testCase.hasZeroPoints2 ? &scaleShape : nullptr, nullptr})
                      .OutputShapes({&xShape, testCase.hasScales2 ? &xShape : &placeholderShape})
                      .NodeInputTd(0, testCase.xType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, testCase.xType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, testCase.scaleType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, testCase.scaleType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, testCase.zeroPoints1Type, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, testCase.zeroPoints2Type, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, testCase.xType, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6)},
                                  {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    RmsNormQuantV2DtypeTilingForTest tiling(context);
    EXPECT_EQ(tiling.ValidateInputs(), testCase.expected);
}

INSTANTIATE_TEST_SUITE_P(
    Regbase, RmsNormQuantV2ZeroPointsDtype,
    testing::Values(ZeroPointsDtypeCase{"FloatRejectsInt8Second", ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT8,
                                        true, true, true, ge::GRAPH_FAILED},
                    ZeroPointsDtypeCase{"HalfRejectsInt32Second", ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                        ge::DT_INT32, true, true, true, ge::GRAPH_FAILED},
                    ZeroPointsDtypeCase{"HalfFloatScaleRejectsMixed", ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT,
                                        ge::DT_INT32, true, true, true, ge::GRAPH_FAILED},
                    ZeroPointsDtypeCase{"BfloatFloatScaleRejectsMixed", ge::DT_BF16, ge::DT_FLOAT, ge::DT_INT32,
                                        ge::DT_FLOAT, true, true, true, ge::GRAPH_FAILED},
                    ZeroPointsDtypeCase{"HalfScaleRejectsMixed", ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                        ge::DT_INT8, true, true, true, ge::GRAPH_FAILED},
                    ZeroPointsDtypeCase{"BfloatScaleRejectsMixed", ge::DT_BF16, ge::DT_BF16, ge::DT_INT8, ge::DT_BF16,
                                        true, true, true, ge::GRAPH_FAILED},
                    ZeroPointsDtypeCase{"FloatAcceptsMatching", ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                        true, true, true, ge::GRAPH_SUCCESS},
                    ZeroPointsDtypeCase{"HalfAcceptsMatchingInt32", ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32,
                                        ge::DT_INT32, true, true, true, ge::GRAPH_SUCCESS},
                    ZeroPointsDtypeCase{"BfloatAcceptsMatchingFloat", ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT,
                                        ge::DT_FLOAT, true, true, true, ge::GRAPH_SUCCESS},
                    ZeroPointsDtypeCase{"HalfAcceptsMatchingInt8", ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8,
                                        ge::DT_INT8, true, true, true, ge::GRAPH_SUCCESS},
                    ZeroPointsDtypeCase{"BfloatAcceptsMatching", ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
                                        true, true, true, ge::GRAPH_SUCCESS},
                    ZeroPointsDtypeCase{"AcceptsFirstOnly", ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT8,
                                        false, true, false, ge::GRAPH_SUCCESS},
                    ZeroPointsDtypeCase{"AcceptsSecondOnly", ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT32,
                                        true, false, true, ge::GRAPH_SUCCESS},
                    ZeroPointsDtypeCase{"RejectsInvalidSecondOnly", ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                        ge::DT_INT8, true, false, true, ge::GRAPH_FAILED},
                    ZeroPointsDtypeCase{"AcceptsNeither", ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8, ge::DT_INT8, false,
                                        false, false, ge::GRAPH_SUCCESS},
                    ZeroPointsDtypeCase{"RejectsSecondWithoutScale", ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                        ge::DT_FLOAT, false, true, true, ge::GRAPH_FAILED}),
    [](const testing::TestParamInfo<ZeroPointsDtypeCase>& info) { return std::string(info.param.name); });
} // namespace
