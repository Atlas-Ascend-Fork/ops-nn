/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_gather_elements_no_contiguous_tiling.cpp
 * \brief
 */
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/runtime_tensor.h"
#include "../../../../op_host/arch35/gather_elements_tiling.h"

using namespace std;
using namespace ge;

namespace {
constexpr size_t DEFAULT_TILING_CAP = 4096;
constexpr uint64_t EXPECTED_KEY_NON_CONTIGUOUS_FP32 = 20201UL;
constexpr uint64_t EXPECTED_KEY_NON_CONTIGUOUS_FP16 = 21302UL;
constexpr uint64_t EXPECTED_KEY_CONTIGUOUS_FALLBACK = 201UL;
constexpr uint64_t EXPECTED_KEY_SIMT_FULL_LOAD_AXIS0 = 1200UL;
constexpr uint64_t EXPECTED_KEY_SIMT_FULL_LOAD_AXIS1 = 1210UL;
constexpr uint64_t EXPECTED_KEY_SIMT_MERGE_AXIS_NORMAL = 301UL;
struct TilingEnv {
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> version;
    fe::PlatFormInfos platformInfo;
    optiling::GatherElementsCompileInfo compileInfo{};

    explicit TilingEnv(uint32_t ubSize = 245760, uint32_t coreNum = 64, const char* arch = nullptr)
    {
        string compileInfoString = string(R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",)") +
                                   R"("Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,)" +
                                   R"("Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,)" +
                                   R"("UB_SIZE": )" + to_string(ubSize) +
                                   R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536,)" +
                                   R"("L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": )" + to_string(coreNum) +
                                   R"(}})";
        GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
        if (!platformInfo.Init()) {
            return;
        }
        platformInfo.SetPlatformRes("SoCInfo", socInfos);
        platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
        platformInfo.SetCoreNumByCoreType("AICore");
        platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        if (arch != nullptr) {
            version["NpuArch"] = arch;
            platformInfo.SetPlatformRes("version", version);
        }
        compileInfo.core_num = static_cast<int32_t>(coreNum);
        compileInfo.ub_size = 262144;
    }
};

struct TilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t key = 0;
};

TilingResult RunTiling(gert::TensorV2* xTensor, gert::TensorV2* indexTensor, gert::StorageShape* xShape,
                       gert::StorageShape* indexShape, gert::StorageShape* yShape, ge::DataType xDtype,
                       ge::DataType indexDtype, int64_t axis, TilingEnv* env, bool usePlatform, bool useCompileInfo,
                       size_t tilingCap = DEFAULT_TILING_CAP)
{
    TilingResult result;
    if (tilingCap == 0 || (xTensor == nullptr && (xShape == nullptr || indexShape == nullptr || yShape == nullptr)) ||
        (xTensor != nullptr && indexTensor == nullptr)) {
        return result;
    }
    auto param = gert::TilingData::CreateCap(tilingCap);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(1);
    if (param == nullptr || wsHolder == nullptr) {
        return result;
    }
    auto* workspace = static_cast<gert::ContinuousVector*>(static_cast<void*>(wsHolder.get()));
    if (workspace == nullptr) {
        return result;
    }
    auto faker = gert::TilingContextFaker();
    faker.SetOpType("GatherElements").NodeIoNum(2, 1).IrInstanceNum({1, 1});
    if (xTensor != nullptr) {
        faker.InputTensors(std::vector<gert::TensorV2*>{xTensor, indexTensor});
    } else {
        faker.InputShapes(std::vector<gert::StorageShape*>{xShape, indexShape});
    }
    faker.OutputShapes(std::vector<gert::StorageShape*>{yShape})
        .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, indexDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)}})
        .TilingData(param.get())
        .Workspace(workspace);
    faker.PlatformInfo((usePlatform && env != nullptr) ? static_cast<const void*>(&env->platformInfo) : nullptr);
    faker.CompileInfo((useCompileInfo && env != nullptr) ? &env->compileInfo : nullptr);
    auto holder = faker.Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr) {
        return result;
    }
    if (usePlatform && env != nullptr && context->GetPlatformInfo() != nullptr) {
        context->GetPlatformInfo()->SetPlatformRes("SoCInfo", env->socInfos);
        context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", env->aicoreSpec);
        context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", env->intrinsics);
        if (!env->version.empty()) {
            context->GetPlatformInfo()->SetPlatformRes("version", env->version);
        }
    }
    auto* nodeInfo = context->GetComputeNodeInfo();
    if (nodeInfo != nullptr) {
        auto* xDesc = nodeInfo->MutableInputTdInfo(0);
        if (xDesc != nullptr) {
            xDesc->SetDataType(xDtype);
            xDesc->SetOriginFormat(ge::FORMAT_ND);
            xDesc->SetStorageFormat(ge::FORMAT_ND);
        }
        auto* indexDesc = nodeInfo->MutableInputTdInfo(1);
        if (indexDesc != nullptr) {
            indexDesc->SetDataType(indexDtype);
            indexDesc->SetOriginFormat(ge::FORMAT_ND);
            indexDesc->SetStorageFormat(ge::FORMAT_ND);
        }
    }
    auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherElements");
    if (impl == nullptr || impl->tiling == nullptr) {
        return result;
    }
    result.status = impl->tiling(context);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.key = context->GetTilingKey();
    }
    return result;
}

class GatherElementsNoContiguousTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GatherElementsNoContiguousTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "GatherElementsNoContiguousTiling TearDown" << std::endl; }
};
} // namespace

TEST_F(GatherElementsNoContiguousTiling, non_contiguous_index_small_y)
{
    TilingEnv env;
    gert::StorageShape xShape = {{4, 8}, {4, 8}};
    gert::StorageShape indexShape = {{4, 2}, {4, 2}};
    gert::StorageShape yShape = {{4, 2}, {4, 2}};
    const gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::TensorV2 xTensor(xShape, format, gert::kOnHost, ge::DT_FLOAT, nullptr, nullptr, gert::Stride({8, 1}), 0);
    gert::TensorV2 indexTensor(indexShape, format, gert::kOnHost, ge::DT_INT32, nullptr, nullptr, gert::Stride({4, 1}),
                               0);

    auto result = RunTiling(&xTensor, &indexTensor, nullptr, nullptr, &yShape, ge::DT_FLOAT, ge::DT_INT32, 1, &env,
                            true, true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, EXPECTED_KEY_NON_CONTIGUOUS_FP32);
}

TEST_F(GatherElementsNoContiguousTiling, non_contiguous_index_medium_y)
{
    TilingEnv env;
    gert::StorageShape xShape = {{4, 200}, {4, 200}};
    gert::StorageShape indexShape = {{4, 200}, {4, 200}};
    gert::StorageShape yShape = {{4, 200}, {4, 200}};
    const gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::TensorV2 xTensor(xShape, format, gert::kOnHost, ge::DT_FLOAT, nullptr, nullptr, gert::Stride({200, 1}), 0);
    gert::TensorV2 indexTensor(indexShape, format, gert::kOnHost, ge::DT_INT32, nullptr, nullptr,
                               gert::Stride({400, 1}), 0);

    auto result = RunTiling(&xTensor, &indexTensor, nullptr, nullptr, &yShape, ge::DT_FLOAT, ge::DT_INT32, 1, &env,
                            true, true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, EXPECTED_KEY_NON_CONTIGUOUS_FP32);
}

TEST_F(GatherElementsNoContiguousTiling, non_contiguous_index_transpose)
{
    TilingEnv env;
    gert::StorageShape xShape = {{2, 128, 300}, {2, 128, 300}};
    gert::StorageShape indexShape = {{2, 128, 300}, {2, 128, 300}};
    gert::StorageShape yShape = {{2, 128, 300}, {2, 128, 300}};
    const gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::TensorV2 xTensor(xShape, format, gert::kOnHost, ge::DT_FLOAT16, nullptr, nullptr,
                           gert::Stride({38400, 300, 1}), 0);
    gert::TensorV2 indexTensor(indexShape, format, gert::kOnHost, ge::DT_INT32, nullptr, nullptr,
                               gert::Stride({0, 300, 1}), 0);

    auto result = RunTiling(&xTensor, &indexTensor, nullptr, nullptr, &yShape, ge::DT_FLOAT16, ge::DT_INT32, 2, &env,
                            true, true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, EXPECTED_KEY_NON_CONTIGUOUS_FP16);
}

TEST_F(GatherElementsNoContiguousTiling, view_without_stride_falls_back_to_contiguous)
{
    TilingEnv env;
    gert::StorageShape xShape = {{2, 4}, {2, 4}};
    gert::StorageShape indexShape = {{2, 4}, {2, 4}};
    gert::StorageShape yShape = {{2, 4}, {2, 4}};
    const gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::TensorV2 xTensor(xShape, format, gert::kOnHost, ge::DT_FLOAT, nullptr, nullptr);
    gert::TensorV2 indexTensor(indexShape, format, gert::kOnHost, ge::DT_INT32, nullptr, nullptr);

    auto result = RunTiling(&xTensor, &indexTensor, nullptr, nullptr, &yShape, ge::DT_FLOAT, ge::DT_INT32, 1, &env,
                            true, true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, EXPECTED_KEY_CONTIGUOUS_FALLBACK);
}

TEST_F(GatherElementsNoContiguousTiling, simt_full_load_axis_zero)
{
    TilingEnv env;
    gert::StorageShape xShape = {{64, 64}, {64, 64}};
    gert::StorageShape indexShape = {{64, 64}, {64, 64}};
    gert::StorageShape yShape = {{64, 64}, {64, 64}};

    auto result = RunTiling(nullptr, nullptr, &xShape, &indexShape, &yShape, ge::DT_FLOAT, ge::DT_INT32, 0, &env, true,
                            true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, EXPECTED_KEY_SIMT_FULL_LOAD_AXIS0);
}

TEST_F(GatherElementsNoContiguousTiling, simt_full_load_axis_one_else_branch)
{
    TilingEnv env;
    gert::StorageShape xShape = {{128, 64}, {128, 64}};
    gert::StorageShape indexShape = {{128, 64}, {128, 64}};
    gert::StorageShape yShape = {{128, 64}, {128, 64}};

    auto result = RunTiling(nullptr, nullptr, &xShape, &indexShape, &yShape, ge::DT_FLOAT, ge::DT_INT32, 1, &env, true,
                            true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, EXPECTED_KEY_SIMT_FULL_LOAD_AXIS1);
}

TEST_F(GatherElementsNoContiguousTiling, simt_dav920x_clamps_load_num)
{
    TilingEnv env(20000000, 64, "9201");
    gert::StorageShape xShape = {{64, 8}, {64, 8}};
    gert::StorageShape indexShape = {{64, 8}, {64, 8}};
    gert::StorageShape yShape = {{64, 8}, {64, 8}};

    auto result = RunTiling(nullptr, nullptr, &xShape, &indexShape, &yShape, ge::DT_FLOAT, ge::DT_INT32, 1, &env, true,
                            true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
}

TEST_F(GatherElementsNoContiguousTiling, simt_merge_axis_normal)
{
    TilingEnv env;
    gert::StorageShape xShape = {{2, 3, 4, 5}, {2, 3, 4, 5}};
    gert::StorageShape indexShape = {{2, 3, 2, 5}, {2, 3, 2, 5}};
    gert::StorageShape yShape = {{2, 3, 2, 5}, {2, 3, 2, 5}};

    auto result = RunTiling(nullptr, nullptr, &xShape, &indexShape, &yShape, ge::DT_FLOAT, ge::DT_INT32, 2, &env, true,
                            true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, EXPECTED_KEY_SIMT_MERGE_AXIS_NORMAL);
}

TEST_F(GatherElementsNoContiguousTiling, simt_merge_axis_overflow_keeps_original_dims)
{
    TilingEnv env;
    gert::StorageShape xShape = {{50000, 50000, 2, 2}, {50000, 50000, 2, 2}};
    gert::StorageShape indexShape = {{50000, 50000, 1, 2}, {50000, 50000, 1, 2}};
    gert::StorageShape yShape = {{50000, 50000, 1, 2}, {50000, 50000, 1, 2}};

    auto result = RunTiling(nullptr, nullptr, &xShape, &indexShape, &yShape, ge::DT_FLOAT, ge::DT_INT32, 2, &env, true,
                            true);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.key, 412UL);
}
