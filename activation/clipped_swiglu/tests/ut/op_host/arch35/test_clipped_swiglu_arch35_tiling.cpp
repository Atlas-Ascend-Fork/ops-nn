/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_clipped_swiglu_arch35_tiling.cpp
 * \brief Arch35 (Ascend 950) tiling UT for ClippedSwiglu
 */

#include <iostream>
#include <map>
#include <string>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "array_ops.h"
#include "../../../../op_host/clipped_swiglu_tiling.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "error_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class ClippedSwigluArch35TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ClippedSwigluArch35TilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ClippedSwigluArch35TilingTest TearDown" << std::endl; }
};

static const string kArch35CompileInfoStr = R"({
  "hardware_info": {
    "BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 64, "socVersion": "Ascend950"}
})";

struct Arch35TilingFakerOptions {
    enum class MissingShape { NONE, DECLARED_X, DECLARED_Y };
    MissingShape missingShape = MissingShape::NONE;
    bool setPlatform = true;   // tiling上下文是否设置PlatformInfo
    bool setTilingData = true; // 是否设置TilingData
    bool setWorkspace = true;  // 是否设置Workspace
    bool setAttrs = true;      // 是否设置NodeAttrs
    bool setXDesc = true;      // 是否设置x输入desc
    bool setGroupDesc = true;  // 是否设置group_index输入desc
    bool setYDesc = true;      // 是否设置y输出desc
    bool xShapeNull = false;   // x输入shape为nullptr
    bool yShapeNull = false;   // y输出shape为nullptr
    // tiling上下文使用的平台信息JSON，空串表示沿用kArch35CompileInfoStr。
    // TilingParse（TilingPrepareForClippedSwiglu）自身也校验核数/UB非0，若整条链都用
    // 异常平台信息则在parse阶段就失败，走不到arch35 tiling的平台校验，故两段分开设置。
    std::string tilingPlatformInfo;
};

static void RunArch35TilingCase(const initializer_list<int64_t>& xDims, const initializer_list<int64_t>* groupDims,
                                const initializer_list<int64_t>& yDims, ge::DataType xDtype = ge::DT_FLOAT16,
                                ge::DataType groupDtype = ge::DT_INT64, int64_t dim = -1, float alpha = 1.702f,
                                float limit = 7.0f, float bias = 1.0f, bool interleaved = false,
                                ge::graphStatus expected = ge::GRAPH_SUCCESS,
                                const Arch35TilingFakerOptions& opt = Arch35TilingFakerOptions())
{
    map<string, string> socVersion = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(kArch35CompileInfoStr.c_str(), soc_infos, aicore_spec, intrinsics, socVersion);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::ClippedSwigluCompileInfo compile_info;
    string op_type("ClippedSwiglu");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(kArch35CompileInfoStr.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    gert::StorageShape xShape(xDims, xDims);
    gert::StorageShape yShape(yDims, yDims);
    gert::StorageShape groupShape;
    gert::StorageShape* groupShapePtr = nullptr;
    if (groupDims != nullptr) {
        groupShape = gert::StorageShape(*groupDims, *groupDims);
        groupShapePtr = &groupShape;
    }
    gert::StorageShape* xShapePtr = opt.xShapeNull ? nullptr : &xShape;
    gert::StorageShape* yShapePtr = opt.yShapeNull ? nullptr : &yShape;

    gert::TilingContextFaker tilingFaker;
    tilingFaker.SetOpType("ClippedSwiglu")
        .NodeIoNum(2, 1)
        .IrInstanceNum({1, 1})
        .InputShapes({xShapePtr, groupShapePtr})
        .OutputShapes({yShapePtr})
        .CompileInfo(&compile_info);
    if (opt.setPlatform) {
        tilingFaker.PlatformInfo(reinterpret_cast<char*>(&platform_info));
    } else {
        tilingFaker.PlatformInfo(nullptr);
    }
    if (opt.setXDesc) {
        tilingFaker.NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (opt.setGroupDesc) {
        tilingFaker.NodeInputTd(1, groupDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (opt.setYDesc) {
        tilingFaker.NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (opt.setAttrs) {
        tilingFaker.NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(dim)},
                               {"alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha)},
                               {"limit", Ops::NN::AnyValue::CreateFrom<float>(limit)},
                               {"bias", Ops::NN::AnyValue::CreateFrom<float>(bias)},
                               {"interleaved", Ops::NN::AnyValue::CreateFrom<bool>(interleaved)}});
    }
    if (opt.setTilingData) {
        tilingFaker.TilingData(param.get());
    }
    if (opt.setWorkspace) {
        tilingFaker.Workspace(ws_size);
    }
    auto holder = tilingFaker.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    map<string, string> tilingSocVersion = socVersion;
    map<string, string> tilingSocInfos = soc_infos;
    map<string, string> tilingAicoreSpec = aicore_spec;
    map<string, string> tilingIntrinsics = intrinsics;
    if (!opt.tilingPlatformInfo.empty()) {
        tilingSocInfos.clear();
        tilingAicoreSpec.clear();
        tilingIntrinsics.clear();
        GetPlatFormInfos(opt.tilingPlatformInfo.c_str(), tilingSocInfos, tilingAicoreSpec, tilingIntrinsics,
                         tilingSocVersion);
    }

    if (opt.setPlatform) {
        ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", tilingSocVersion);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", tilingSocInfos);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", tilingAicoreSpec);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                    tilingIntrinsics);
    }

    if (opt.missingShape != Arch35TilingFakerOptions::MissingShape::NONE) {
        const bool isX = opt.missingShape == Arch35TilingFakerOptions::MissingShape::DECLARED_X;
        ASSERT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
        // Clear only the shape slot; omitting the tensor from the faker can change its descriptor too.
        auto index = isX ? 0U : tiling_context->GetComputeNodeInfo()->GetInputsNum();
        auto slot = holder.GetContext<gert::KernelContext>()->MutableInput(index);
        ASSERT_NE(slot, nullptr);
        ASSERT_FALSE(slot->HasDeleter());
        slot->Set(nullptr, nullptr);
        ASSERT_NE(isX ? tiling_context->GetInputDesc(0) : tiling_context->GetOutputDesc(0), nullptr);
    }
    EXPECT_EQ(tiling_func(tiling_context), expected);
}

// ========== Normal cases: half (interleaved=false), ungrouped ==========

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_half_ungrouped) { RunArch35TilingCase({5760}, nullptr, {2880}); }

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp32_half_ungrouped)
{
    RunArch35TilingCase({3200, 5760}, nullptr, {1600, 5760}, ge::DT_FLOAT, ge::DT_INT64, 0);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_bf16_half_ungrouped)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_BF16);
}

// ========== Normal cases: interleaved, ungrouped ==========

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_interleaved_ungrouped)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, true);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp32_interleaved_ungrouped)
{
    RunArch35TilingCase({3200, 5760}, nullptr, {1600, 5760}, ge::DT_FLOAT, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f, true);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_bf16_interleaved_ungrouped)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_BF16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, true);
}

// ========== Normal cases: half (interleaved=false), grouped ==========

static const std::initializer_list<int64_t> kG200 = {200};
static const std::initializer_list<int64_t> kG200x2 = {200, 2};
static const std::initializer_list<int64_t> kG8193 = {8193};

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_half_grouped)
{
    RunArch35TilingCase({3200, 5760}, &kG200, {1600, 5760}, ge::DT_FLOAT16, ge::DT_INT64, 0);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp32_half_grouped)
{
    RunArch35TilingCase({3200, 5760}, &kG200, {1600, 5760}, ge::DT_FLOAT, ge::DT_INT64, 0);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_bf16_half_grouped)
{
    RunArch35TilingCase({3200, 5760}, &kG200, {1600, 5760}, ge::DT_BF16, ge::DT_INT64, 0);
}

// ========== Normal cases: interleaved, grouped ==========

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_interleaved_grouped)
{
    RunArch35TilingCase({3200, 5760}, &kG200, {1600, 5760}, ge::DT_FLOAT16, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f, true);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp32_interleaved_grouped)
{
    RunArch35TilingCase({3200, 5760}, &kG200, {1600, 5760}, ge::DT_FLOAT, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f, true);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_bf16_interleaved_grouped)
{
    RunArch35TilingCase({3200, 5760}, &kG200, {1600, 5760}, ge::DT_BF16, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f, true);
}

// ========== Normal cases: custom attrs ==========

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_custom_alpha)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.5f);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_custom_bias)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 0.5f);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_custom_limit)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 10.0f);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_positive_dim)
{
    RunArch35TilingCase({2, 4, 5760}, nullptr, {2, 4, 2880}, ge::DT_FLOAT16, ge::DT_INT64, 2);
}

// ========== Normal: large shape ==========

TEST_F(ClippedSwigluArch35TilingTest, arch35_fp16_large_shape)
{
    RunArch35TilingCase({64, 4096}, nullptr, {32, 4096}, ge::DT_FLOAT16, ge::DT_INT64, 0);
}

// ========== Error cases ==========

TEST_F(ClippedSwigluArch35TilingTest, arch35_x_is_none_wrong)
{
    RunArch35TilingCase({}, nullptr, {}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false, ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_x_dim_div2_wrong)
{
    RunArch35TilingCase({3200, 5761}, nullptr, {3200, 2880}, ge::DT_FLOAT16, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_x_dtype_wrong)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_INT8, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_limit_zero_wrong)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 0.0f, 1.0f, false,
                        ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_limit_negative_wrong)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, -1.0f, 1.0f, false,
                        ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_limit_nan_wrong)
{
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f,
                        std::numeric_limits<float>::quiet_NaN(), 1.0f, false, ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_groupindex_dtype_wrong)
{
    RunArch35TilingCase({3200, 5760}, &kG200, {1600, 5760}, ge::DT_FLOAT16, ge::DT_FLOAT, 0, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_groupindex_dims_wrong)
{
    RunArch35TilingCase({3200, 5760}, &kG200x2, {1600, 5760}, ge::DT_FLOAT16, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f,
                        false, ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_y_dims_diff_wrong)
{
    RunArch35TilingCase({3200, 5760}, nullptr, {3200, 2880, 2}, ge::DT_FLOAT16, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f,
                        false, ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_y_dim_equal_x_dim_div2_wrong)
{
    RunArch35TilingCase({3200, 5760}, nullptr, {3200, 2800}, ge::DT_FLOAT16, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_dim_value_wrong)
{
    RunArch35TilingCase({3200, 5760}, nullptr, {1600, 5760}, ge::DT_FLOAT16, ge::DT_INT64, 10, 1.702f, 7.0f, 1.0f,
                        false, ge::GRAPH_FAILED);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_groupnum_8193_wrong)
{
    // groupNum > MAX_GROUP_NUM (8192) must be rejected by CheckAndGetGroupIndex
    RunArch35TilingCase({3200, 5760}, &kG8193, {1600, 5760}, ge::DT_FLOAT16, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED);
}

// ========== Null branch cases: tiling框架对象缺失场景 ==========

TEST_F(ClippedSwigluArch35TilingTest, arch35_tilingdata_null_failed)
{
    Arch35TilingFakerOptions opt;
    opt.setTilingData = false;
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED, opt);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_workspace_null_failed)
{
    Arch35TilingFakerOptions opt;
    opt.setWorkspace = false;
    auto& manager = ErrorManager::GetInstance();
    manager.GetRawErrorMessages();
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED, opt);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_EQ(errors[0].args_map.at("reason"), "GetWorkspaceSizes(1) returned a null pointer");
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_x_desc_null_failed)
{
    Arch35TilingFakerOptions opt;
    opt.setXDesc = false;
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED, opt);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_x_shape_null_failed)
{
    Arch35TilingFakerOptions opt;
    opt.xShapeNull = true;
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED, opt);
}

TEST_F(ClippedSwigluArch35TilingTest, declared_input_or_output_missing_storage_shape)
{
    using MissingShape = Arch35TilingFakerOptions::MissingShape;
    auto& manager = ErrorManager::GetInstance();
    for (const auto missing : {MissingShape::DECLARED_X, MissingShape::DECLARED_Y}) {
        Arch35TilingFakerOptions opt;
        opt.missingShape = missing;
        manager.GetRawErrorMessages();
        RunArch35TilingCase({2, 32}, nullptr, {2, 16}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                            ge::GRAPH_FAILED, opt);
        const auto errors = manager.GetRawErrorMessages();
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, "EZ1008");
        EXPECT_EQ(errors[0].args_map.at("reason"), missing == MissingShape::DECLARED_X ?
                                                       "Missing tiling storage shape for input x" :
                                                       "Missing tiling storage shape for output y");
    }
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_group_desc_null_failed)
{
    Arch35TilingFakerOptions opt;
    opt.setGroupDesc = false;
    RunArch35TilingCase({3200, 5760}, &kG200, {1600, 5760}, ge::DT_FLOAT16, ge::DT_INT64, 0, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED, opt);
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_y_desc_null_failed)
{
    Arch35TilingFakerOptions opt;
    opt.setYDesc = false;
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED, opt);
}

// ========== 平台信息异常分支 ==========
// 平台信息注入只改本用例栈上的fe::PlatFormInfos，设备ST无法构造这类平台。

// kArch35CompileInfoStr中的单个硬件字段替换为异常值。
static std::string Arch35PlatformInfoWith(const std::string& from, const std::string& to)
{
    std::string json = kArch35CompileInfoStr;
    const auto pos = json.find(from);
    EXPECT_NE(pos, std::string::npos);
    if (pos != std::string::npos) {
        json.replace(pos, from.size(), to);
    }
    return json;
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_aiv_core_num_zero_failed)
{
    Arch35TilingFakerOptions opt;
    opt.tilingPlatformInfo = Arch35PlatformInfoWith("\"CORE_NUM\": 64", "\"CORE_NUM\": 0");
    auto& manager = ErrorManager::GetInstance();
    manager.GetRawErrorMessages();
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED, opt);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_EQ(errors[0].args_map.at("reason"), "AIV core count is 0, expected a positive count");
}

TEST_F(ClippedSwigluArch35TilingTest, arch35_ub_size_zero_failed)
{
    Arch35TilingFakerOptions opt;
    opt.tilingPlatformInfo = Arch35PlatformInfoWith("\"UB_SIZE\": 245760", "\"UB_SIZE\": 0");
    auto& manager = ErrorManager::GetInstance();
    manager.GetRawErrorMessages();
    RunArch35TilingCase({5760}, nullptr, {2880}, ge::DT_FLOAT16, ge::DT_INT64, -1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED, opt);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ1008");
    EXPECT_EQ(errors[0].args_map.at("reason"), "UB size is 0 bytes, expected a positive size");
}

// ========== 诊断文案回归：x元素个数与TilingParse平台信息 ==========

TEST_F(ClippedSwigluArch35TilingTest, arch35_zero_element_x_reports_element_count)
{
    // x={0,32}使xSize=0但dim与维数均合法，只触发元素个数校验。
    auto& manager = ErrorManager::GetInstance();
    manager.GetRawErrorMessages();
    RunArch35TilingCase({0, 32}, nullptr, {0, 16}, ge::DT_FLOAT16, ge::DT_INT64, 1, 1.702f, 7.0f, 1.0f, false,
                        ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0016");
    EXPECT_EQ(errors[0].args_map.at("param_names"), "x");
    EXPECT_EQ(errors[0].args_map.at("incorrect_sizes"), "0");
    EXPECT_EQ(errors[0].args_map.at("reason"), "The number of elements in x must be greater than 0");
}

// TilingPrepareForClippedSwiglu在950上同样执行，这里单独构造parse上下文，
// 因为RunArch35TilingCase断言parse必须成功。
static void RunTilingParseCase(const std::string& platformJson, ge::graphStatus expected, std::string* reasonOut)
{
    map<string, string> socVersion = {{"NpuArch", "3510"}, {"Short_SoC_version", "ASCEND950"}};
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(platformJson.c_str(), soc_infos, aicore_spec, intrinsics, socVersion);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::ClippedSwigluCompileInfo compile_info;
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("ClippedSwiglu"), nullptr);
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl("ClippedSwiglu")->tiling_parse;
    ASSERT_NE(tiling_parse_func, nullptr);

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(platformJson.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    auto* parseContext = kernel_holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    parseContext->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto& manager = ErrorManager::GetInstance();
    manager.GetRawErrorMessages();
    EXPECT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), expected);
    const auto errors = manager.GetRawErrorMessages();
    if (expected == ge::GRAPH_SUCCESS) {
        EXPECT_TRUE(errors.empty());
        return;
    }
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ9999");
    *reasonOut = errors[0].error_message;
}

TEST_F(ClippedSwigluArch35TilingTest, tiling_parse_legal_platform_info)
{
    std::string reason;
    RunTilingParseCase(kArch35CompileInfoStr, ge::GRAPH_SUCCESS, &reason);
}

TEST_F(ClippedSwigluArch35TilingTest, tiling_parse_zero_aiv_core_count_reports_expected_range)
{
    std::string reason;
    RunTilingParseCase(Arch35PlatformInfoWith("\"CORE_NUM\": 64", "\"CORE_NUM\": 0"), ge::GRAPH_FAILED, &reason);
    EXPECT_NE(reason.find("expected a positive platform AIV core count, but got 0"), std::string::npos);
}

TEST_F(ClippedSwigluArch35TilingTest, tiling_parse_zero_ub_size_reports_unit)
{
    std::string reason;
    RunTilingParseCase(Arch35PlatformInfoWith("\"UB_SIZE\": 245760", "\"UB_SIZE\": 0"), ge::GRAPH_FAILED, &reason);
    EXPECT_NE(reason.find("expected a positive platform UB size, but got 0 bytes"), std::string::npos);
}
