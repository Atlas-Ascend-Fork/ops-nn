/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gather_nd_missing_attr_tiling.cpp
 * \brief
 */

#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "log/log.h"
#include "base/err_msg.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/gather_nd_tiling.h"

using namespace std;
using namespace ge;

namespace {
constexpr uint64_t TILING_KEY_NEG_INDEX_SUPPORT_FALSE = 10000000001231100032UL;
constexpr uint64_t TILING_KEY_NEG_INDEX_SUPPORT_TRUE = 10000000001231100122UL;
constexpr uint64_t TILING_KEY_INDEX_ADDR_32 = 10000000001231100032UL;
constexpr uint64_t TILING_KEY_INDEX_ADDR_64 = 10000000001231101022UL;

class GatherNdMissingAttrTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GatherNdMissingAttrTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GatherNdMissingAttrTilingTest TearDown" << std::endl; }
};

struct GatherNdTilingCase {
    size_t inputNum;
    bool withAttr;
    bool negIndexSupport;
    ge::graphStatus expectStatus;
    uint64_t expectKey;
};

static void RunGatherNdTilingCase(const GatherNdTilingCase& c)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2out": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::GatherNdCompileInfo compile_info;

    string op_type("GatherNd");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape x = {{8, 4, 32}, {8, 4, 32}};
    gert::StorageShape indices = {{4, 2}, {4, 2}};
    gert::StorageShape y = {{4, 32}, {4, 32}};
    vector<gert::StorageShape*> inputShapes = {&x};
    if (c.inputNum > 1) {
        inputShapes.push_back(&indices);
    }
    vector<uint32_t> irInstanceNum(c.inputNum, 1);

    vector<pair<string, Ops::NN::AnyValue>> attrs;
    if (c.withAttr) {
        attrs = {{"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(c.negIndexSupport)}};
    }

    gert::TilingContextFaker faker;
    faker.NodeIoNum(c.inputNum, 1)
        .IrInstanceNum(irInstanceNum)
        .InputShapes(inputShapes)
        .OutputShapes({&y})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs(attrs)
        .TilingData(param.get())
        .Workspace(ws_size);
    if (c.inputNum > 1) {
        faker.NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    (void)ErrorManager::GetInstance().GetRawErrorMessages();
    EXPECT_EQ(tiling_func(tiling_context), c.expectStatus);
    if (c.expectStatus != ge::GRAPH_SUCCESS) {
        const auto errs = ErrorManager::GetInstance().GetRawErrorMessages();
        for (const auto& item : errs) {
            std::cout << "[ut-dump] error_id=" << item.error_id << " message=" << item.error_message << std::endl;
        }
        ASSERT_EQ(errs.size(), 1UL);
        EXPECT_NE(errs[0].error_message.find("is nullptr"), string::npos);
        return;
    }
    EXPECT_EQ(tiling_context->GetTilingKey(), c.expectKey);
}
} // namespace

TEST_F(GatherNdMissingAttrTilingTest, repro_arch35_missing_negative_index_support_default_semantics)
{
    GatherNdTilingCase c{2, false, false, ge::GRAPH_SUCCESS, TILING_KEY_NEG_INDEX_SUPPORT_FALSE};
    RunGatherNdTilingCase(c);
}

TEST_F(GatherNdMissingAttrTilingTest, explicit_negative_index_support_false_align_default_semantics)
{
    GatherNdTilingCase c{2, true, false, ge::GRAPH_SUCCESS, TILING_KEY_NEG_INDEX_SUPPORT_FALSE};
    RunGatherNdTilingCase(c);
}

TEST_F(GatherNdMissingAttrTilingTest, explicit_negative_index_support_true_selects_negative_tiling)
{
    GatherNdTilingCase c{2, true, true, ge::GRAPH_SUCCESS, TILING_KEY_NEG_INDEX_SUPPORT_TRUE};
    RunGatherNdTilingCase(c);
}

TEST_F(GatherNdMissingAttrTilingTest, missing_indices_input_returns_graph_failed)
{
    GatherNdTilingCase c{1, true, false, ge::GRAPH_FAILED, 0};
    RunGatherNdTilingCase(c);
}

namespace {
static void RunGatherNdShapeCase(gert::StorageShape x, ge::DataType xDtype, gert::StorageShape indices,
                                 ge::DataType indicesDtype, gert::StorageShape y, ge::graphStatus expectStatus,
                                 uint64_t expectKey = 0)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 40}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::GatherNdCompileInfo compile_info;
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherNd")->tiling;
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("GatherNd")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&x, &indices})
                      .OutputShapes({&y})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    auto* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), expectStatus);
    if (expectStatus == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(tiling_context->GetTilingKey(), expectKey);
    }
}
} // namespace

TEST_F(GatherNdMissingAttrTilingTest, arch35_invalid_indices_dtype_rejected)
{
    RunGatherNdShapeCase({{2, 3}, {2, 3}}, ge::DT_FLOAT, {{2, 1}, {2, 1}}, ge::DT_FLOAT, {{2, 3}, {2, 3}},
                         ge::GRAPH_FAILED);
}

TEST_F(GatherNdMissingAttrTilingTest, arch35_indices_zero_dim_rejected)
{
    RunGatherNdShapeCase({{2, 3}, {2, 3}}, ge::DT_FLOAT, {{}, {}}, ge::DT_INT32, {{2, 3}, {2, 3}}, ge::GRAPH_FAILED);
}

TEST_F(GatherNdMissingAttrTilingTest, arch35_invalid_x_dtype_rejected)
{
    RunGatherNdShapeCase({{2, 3}, {2, 3}}, ge::DT_COMPLEX64, {{2, 1}, {2, 1}}, ge::DT_INT32, {{2, 3}, {2, 3}},
                         ge::GRAPH_FAILED);
}

TEST_F(GatherNdMissingAttrTilingTest, arch35_x_zero_dim_rejected)
{
    RunGatherNdShapeCase({{}, {}}, ge::DT_FLOAT, {{2, 1}, {2, 1}}, ge::DT_INT32, {{2}, {2}}, ge::GRAPH_FAILED);
}

TEST_F(GatherNdMissingAttrTilingTest, arch35_x_dtype_improve_b16_success)
{
    RunGatherNdShapeCase({{2, 8}, {2, 8}}, ge::DT_INT16, {{1, 1}, {1, 1}}, ge::DT_INT32, {{1, 8}, {1, 8}},
                         ge::GRAPH_SUCCESS, TILING_KEY_INDEX_ADDR_32);
}

TEST_F(GatherNdMissingAttrTilingTest, arch35_large_index_size_addr_key_success)
{
    RunGatherNdShapeCase({{4294967296LL, 1}, {4294967296LL, 1}}, ge::DT_FLOAT, {{2147483648LL, 1}, {2147483648LL, 1}},
                         ge::DT_INT32, {{2147483648LL, 1}, {2147483648LL, 1}}, ge::GRAPH_SUCCESS,
                         TILING_KEY_INDEX_ADDR_64);
}
