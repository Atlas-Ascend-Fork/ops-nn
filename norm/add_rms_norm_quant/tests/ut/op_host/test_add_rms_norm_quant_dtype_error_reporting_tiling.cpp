/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <map>
#include <string>
#include <tuple>
#include <vector>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "../../../op_host/add_rms_norm_quant_tiling.h"

TEST(AddRmsNormQuantRegbaseTilingErrorReporting, UnsupportedDtypeReportsSupportedTypesOnce)
{
    gert::StorageShape x({8, 64}, {8, 64});
    gert::StorageShape weight({64}, {64});
    optiling::AddRmsNormQuantCompileInfo compileInfo{};
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AddRmsNormQuant")
                      .NodeIoNum(8, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&x, &x, &weight, &weight, &weight, &weight, &weight, &weight})
                      .OutputShapes({&x, &x, &x})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormQuantRegbaseTiling tiling(context);
    ge::DataType dtype = ge::DT_INT32;
    std::vector<ge::DataType> supported{ge::DT_FLOAT16, ge::DT_BF16};
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(tiling.CheckDtypeVaild(dtype, supported, "x1"), ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0020");
    EXPECT_EQ(errors[0].args_map.at("param_name"), "x1");
    EXPECT_EQ(errors[0].args_map.at("incorrect_dtype"), Ops::Base::ToString(dtype));
    EXPECT_NE(errors[0].args_map.at("reason").find("Supported dtypes are"), std::string::npos);
}

namespace {
class AddRmsNormQuantXOutputDtype : public testing::TestWithParam<std::tuple<ge::DataType, ge::DataType>> {};

TEST_P(AddRmsNormQuantXOutputDtype, MatchesInputDtype)
{
    const auto x1Dtype = std::get<0>(GetParam());
    const auto xOutDtype = std::get<1>(GetParam());
    gert::StorageShape x({8, 64}, {8, 64});
    optiling::AddRmsNormQuantCompileInfo compileInfo{};
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AddRmsNormQuant")
                      .NodeIoNum(1, 3)
                      .IrInstanceNum({1})
                      .InputShapes({&x})
                      .OutputShapes({&x, &x, &x})
                      .NodeInputTd(0, x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, xOutDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_NE(context->GetInputDesc(0), nullptr);
    optiling::AddRmsNormQuantRegbaseTiling tiling(context);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(tiling.CheckOutputDtype(), x1Dtype == xOutDtype);
    const auto errors = manager.GetRawErrorMessages();
    if (x1Dtype == xOutDtype) {
        EXPECT_TRUE(errors.empty());
    } else {
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, "EZ0021");
        EXPECT_EQ(errors[0].args_map.at("param_names"), "x1 and x");
    }
}

INSTANTIATE_TEST_SUITE_P(
    Regbase, AddRmsNormQuantXOutputDtype,
    testing::Values(std::make_tuple(ge::DT_FLOAT, ge::DT_INT8), std::make_tuple(ge::DT_FLOAT16, ge::DT_BOOL),
                    std::make_tuple(ge::DT_FLOAT16, ge::DT_FLOAT), std::make_tuple(ge::DT_FLOAT, ge::DT_FLOAT16),
                    std::make_tuple(ge::DT_BF16, ge::DT_FLOAT16), std::make_tuple(ge::DT_FLOAT16, ge::DT_FLOAT16),
                    std::make_tuple(ge::DT_BF16, ge::DT_BF16), std::make_tuple(ge::DT_FLOAT, ge::DT_FLOAT)));
} // namespace

namespace {
struct OutputCheckCase {
    std::string name;
    std::string opType = "AddRmsNormQuant";
    gert::StorageShape xShape = {{8, 64}, {8, 64}};
    gert::StorageShape y2Shape = {{1}, {1}};
    gert::StorageShape resShape = {{8, 64}, {8, 64}};
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType resDtype = ge::DT_FLOAT16;
    bool scales2 = false;
    bool zeroPoints2 = false;
    bool outputRes = false;
    bool resSlot = false;
    ge::graphStatus expected = ge::GRAPH_SUCCESS;
};

std::vector<OutputCheckCase> OutputCheckCases()
{
    std::vector<OutputCheckCase> cases;
    for (const auto& opType : {"AddRmsNormQuant", "AddRmsNormQuantV2"}) {
        OutputCheckCase c;
        c.opType = opType;
        c.name = std::string(opType) + "_inactive_placeholder";
        cases.push_back(c);
        int shapeIndex = 0;
        for (const auto& shape : {gert::StorageShape({2}, {2}), gert::StorageShape({8, 64}, {8, 64}),
                                  gert::StorageShape({}, {}), gert::StorageShape({1, 1}, {1, 1})}) {
            c.y2Shape = shape;
            c.name = std::string(opType) + "_inactive_ignores_shape_" + std::to_string(shapeIndex++);
            cases.push_back(c);
        }
        c = OutputCheckCase{};
        c.opType = opType;
        c.y2Shape = c.xShape;
        c.scales2 = true;
        c.name = std::string(opType) + "_scales2_active";
        cases.push_back(c);
        c.y2Shape = {{1}, {1}};
        c.expected = ge::GRAPH_FAILED;
        c.name = std::string(opType) + "_active_placeholder_rejected";
        cases.push_back(c);
        c.y2Shape = {{64, 8}, {64, 8}};
        c.name = std::string(opType) + "_active_same_numel_wrong_shape";
        cases.push_back(c);
        c.y2Shape = c.xShape;
        c.scales2 = false;
        c.zeroPoints2 = true;
        c.expected = ge::GRAPH_SUCCESS;
        c.name = std::string(opType) + "_zero_points2_only_active";
        cases.push_back(c);
        c.y2Shape = {{1}, {1}};
        c.expected = ge::GRAPH_FAILED;
        c.name = std::string(opType) + "_zero_points2_only_bad_shape";
        cases.push_back(c);

        c = OutputCheckCase{};
        c.opType = opType;
        c.xShape = {{0, 64}, {0, 64}};
        c.y2Shape = {{0}, {0}};
        c.name = std::string(opType) + "_empty_inactive_zero_placeholder";
        cases.push_back(c);
        c.y2Shape = {{1}, {1}};
        c.name = std::string(opType) + "_empty_inactive_ignores_nonempty_placeholder";
        cases.push_back(c);
        c.y2Shape = c.xShape;
        c.name = std::string(opType) + "_empty_inactive_ignores_input_shape";
        cases.push_back(c);
        c.xShape = {{8, 0}, {8, 0}};
        c.y2Shape = {{0}, {0}};
        c.expected = ge::GRAPH_SUCCESS;
        c.name = std::string(opType) + "_empty_reduction_zero_placeholder";
        cases.push_back(c);
        c.xShape = {{0, 64}, {0, 64}};
        c.y2Shape = c.xShape;
        c.scales2 = true;
        c.name = std::string(opType) + "_empty_active_matches_input";
        cases.push_back(c);
        c.y2Shape = {{0}, {0}};
        c.expected = ge::GRAPH_FAILED;
        c.name = std::string(opType) + "_empty_active_flat_placeholder_rejected";
        cases.push_back(c);
    }

    OutputCheckCase c;
    c.opType = "AddRmsNormQuantV2";
    c.outputRes = true;
    c.resSlot = true;
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
        c.xDtype = dtype;
        c.resDtype = dtype;
        c.name = "res_matching_dtype_" + std::to_string(dtype);
        cases.push_back(c);
    }
    c.xDtype = ge::DT_FLOAT16;
    c.expected = ge::GRAPH_FAILED;
    for (auto dtype : {ge::DT_FLOAT, ge::DT_BOOL}) {
        c.resDtype = dtype;
        c.name = "res_wrong_dtype_" + std::to_string(dtype);
        cases.push_back(c);
    }
    c.resDtype = c.xDtype;
    c.resShape = {{1}, {1}};
    c.name = "res_wrong_shape";
    cases.push_back(c);
    c.resShape = {{64, 8}, {64, 8}};
    c.name = "res_same_numel_wrong_shape";
    cases.push_back(c);
    c.resSlot = false;
    c.name = "res_enabled_missing_output";
    cases.push_back(c);
    c.resSlot = true;
    c.outputRes = false;
    c.resDtype = ge::DT_BOOL;
    c.expected = ge::GRAPH_SUCCESS;
    c.name = "res_disabled_ignores_shape_and_dtype";
    cases.push_back(c);
    c.outputRes = true;
    c.resDtype = c.xDtype;
    c.xShape = {{0, 64}, {0, 64}};
    c.resShape = c.xShape;
    c.y2Shape = {{0}, {0}};
    c.name = "res_enabled_empty_leading_dimension";
    cases.push_back(c);
    return cases;
}

class AddRmsNormQuantOutputChecks : public testing::TestWithParam<OutputCheckCase> {};

TEST_P(AddRmsNormQuantOutputChecks, ValidatesEnabledOutputs)
{
    auto c = GetParam();
    SCOPED_TRACE(c.name);
    const auto& xShape = c.xShape.GetStorageShape();
    const int64_t normSize = xShape.GetDim(xShape.GetDimNum() - 1);
    gert::StorageShape weight({normSize}, {normSize});
    optiling::AddRmsNormQuantCompileInfo compileInfo{};
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> version{{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platform.SetPlatformRes("version", version);
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    ASSERT_NE(tilingData, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    std::vector<gert::StorageShape*> outputs{&c.xShape, &c.y2Shape, &c.xShape};
    if (c.resSlot) {
        outputs.push_back(&c.resShape);
    }
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs{
        {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
        {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6F)},
        {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}};
    if (c.opType == "AddRmsNormQuantV2") {
        attrs.emplace_back("output_res", Ops::NN::AnyValue::CreateFrom<bool>(c.outputRes));
    }
    gert::TilingContextFaker faker;
    faker.SetOpType(c.opType)
        .NodeIoNum(8, outputs.size())
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&c.xShape, &c.xShape, &weight, &weight, c.scales2 ? &weight : nullptr, nullptr,
                      c.zeroPoints2 ? &weight : nullptr, nullptr})
        .OutputShapes(outputs)
        .NodeInputTd(0, c.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, c.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, c.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(7, c.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, c.xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (c.resSlot) {
        faker.NodeOutputTd(3, c.resDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.NodeAttrs(attrs)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    optiling::AddRmsNormQuantRegbaseTiling tiling(context);
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    manager.GetRawErrorMessages();
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), c.expected);
    const auto errors = manager.GetRawErrorMessages();
    if (c.expected == ge::GRAPH_FAILED) {
        EXPECT_EQ(errors.size(), 1U);
    }
}

INSTANTIATE_TEST_SUITE_P(Regbase, AddRmsNormQuantOutputChecks, testing::ValuesIn(OutputCheckCases()),
                         [](const testing::TestParamInfo<OutputCheckCase>& info) { return info.param.name; });
} // namespace
