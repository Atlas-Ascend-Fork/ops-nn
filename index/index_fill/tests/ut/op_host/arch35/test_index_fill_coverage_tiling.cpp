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
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "version/metadef_version.h"
#include "../../../../op_host/arch35/index_fill_tiling_common.h"
#include "../../../../op_host/arch35/index_fill_tiling_simt_dense_indices.h"
#include "../../../../op_kernel/arch35/index_fill_struct.h"

using namespace ge;
using namespace std;

namespace {

constexpr const char* COMPILE_INFO_STRING = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                   "Intrinsic_fix_pipe_l0c2out": false,
                                                   "Intrinsic_data_move_l12ub": true,
                                                   "Intrinsic_data_move_l0c2ub": true,
                                                   "Intrinsic_data_move_out2l1_nd2nz": false,
                                                   "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                   "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                   "CORE_NUM": 48}})";

constexpr size_t TILING_DATA_CAP = 4096;
constexpr size_t WORKSPACE_VEC_CAP = 4096;
constexpr size_t SYS_WORKSPACE_SIZE = 16U * 1024U * 1024U;

struct IndexFillCompileInfo {
    int32_t totalCoreNum = 48;
    uint64_t ubSizePlatForm = 0;
    uint32_t sysWorkspaceSize = 0;
};

struct TilingRunResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t blockDim = 0;
    size_t workspaceSize = 0;
};

struct TilingCase {
    ge::DataType xDtype = ge::DT_FLOAT;
    ge::DataType indicesDtype = ge::DT_INT32;
    ge::DataType valueDtype = ge::DT_FLOAT;
    ge::DataType yDtype = ge::DT_FLOAT;
    gert::StorageShape xShape = {{2, 3}, {2, 3}};
    gert::StorageShape indicesShape = {{1}, {1}};
    gert::StorageShape valueShape = {{1}, {1}};
    gert::StorageShape yShape = {{2, 3}, {2, 3}};
    int64_t dim = 0;
    bool hasDim = true;
    bool is960 = false;
};

void FillPlatformRes(fe::PlatFormInfos* platformInfo, map<string, string>& socInfos, map<string, string>& aicoreSpec,
                     map<string, string>& intrinsics, bool is960)
{
    platformInfo->SetPlatformRes("SoCInfo", socInfos);
    platformInfo->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo->SetCoreNumByCoreType("AICore");
    platformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    std::map<std::string, std::string> version = {{"Short_SoC_version", is960 ? "Ascend960DT" : "Ascend950"},
                                                  {"NpuArch", is960 ? "9201" : "3510"}};
    platformInfo->SetPlatformRes("version", version);
}

TilingRunResult RunIndexFillTiling(const TilingCase& tc)
{
    TilingRunResult result;
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill");
    if (opImpl == nullptr || opImpl->tiling == nullptr || opImpl->tiling_parse == nullptr) {
        return result;
    }

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_STRING, socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    if (!platformInfo.Init()) {
        return result;
    }
    IndexFillCompileInfo compileInfo;
    std::string compileInfoString = COMPILE_INFO_STRING;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({compileInfoString.data(), static_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    if (parseContext == nullptr || parseContext->GetPlatformInfo() == nullptr ||
        !parseContext->GetPlatformInfo()->Init()) {
        return result;
    }
    FillPlatformRes(parseContext->GetPlatformInfo(), socInfos, aicoreSpec, intrinsics, tc.is960);
    if (opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return result;
    }

    auto param = gert::TilingData::CreateCap(TILING_DATA_CAP);
    if (param == nullptr) {
        return result;
    }
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_VEC_CAP);
    if (workspaceHolder == nullptr) {
        return result;
    }
    auto* workspace = static_cast<gert::ContinuousVector*>(static_cast<void*>(workspaceHolder.get()));
    if (workspace == nullptr) {
        return result;
    }
    gert::StorageShape xShape = tc.xShape;
    gert::StorageShape indicesShape = tc.indicesShape;
    gert::StorageShape valueShape = tc.valueShape;
    gert::StorageShape yShape = tc.yShape;

    gert::TilingContextFaker faker;
    faker.SetOpType("IndexFill")
        .NodeIoNum(3, 1)
        .IrInstanceNum({1, 1, 1})
        .InputShapes({&xShape, &indicesShape, &valueShape})
        .OutputShapes({&yShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(&platformInfo)
        .NodeInputTd(0, tc.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, tc.indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, tc.valueDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, tc.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .TilingData(param.get())
        .Workspace(workspace);
    if (tc.hasDim) {
        faker.NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(tc.dim)}});
    } else {
        faker.NodeAttrs({});
    }
    auto holder = faker.Build();

    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return result;
    }
    FillPlatformRes(tilingContext->GetPlatformInfo(), socInfos, aicoreSpec, intrinsics, tc.is960);

    result.status = opImpl->tiling(tilingContext);
    result.blockDim = tilingContext->GetBlockDim();
    size_t* workspaceSizes = tilingContext->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        result.workspaceSize = workspaceSizes[0];
    }
    return result;
}

class IndexFillCommonTilingTestAccess : public optiling::IndexFillCommonTiling {
public:
    explicit IndexFillCommonTilingTestAccess(gert::TilingContext* context) : IndexFillCommonTiling(context) {}
    ge::graphStatus CallGetWorkspaceSize() { return GetWorkspaceSize(); }

protected:
    bool IsCapable() override { return true; }
    ge::graphStatus DoOpTiling() override { return ge::GRAPH_SUCCESS; }
    uint64_t GetTilingKey() const override { return 0; }
    void SetTilingData() override {}
};

} // namespace

class IndexFillCoverageTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "IndexFillCoverageTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "IndexFillCoverageTiling TearDown" << std::endl; }
};

TEST_F(IndexFillCoverageTiling, rejects_output_dtype_mismatch)
{
    TilingCase tc;
    tc.yDtype = ge::DT_FLOAT16;
    EXPECT_EQ(RunIndexFillTiling(tc).status, ge::GRAPH_FAILED);
}

TEST_F(IndexFillCoverageTiling, rejects_output_shape_mismatch)
{
    TilingCase tc;
    tc.xShape = {{2, 3}, {2, 3}};
    tc.yShape = {{2, 4}, {2, 4}};
    EXPECT_EQ(RunIndexFillTiling(tc).status, ge::GRAPH_FAILED);
}

TEST_F(IndexFillCoverageTiling, rejects_value_dtype_mismatch)
{
    TilingCase tc;
    tc.valueDtype = ge::DT_FLOAT16;
    EXPECT_EQ(RunIndexFillTiling(tc).status, ge::GRAPH_FAILED);
}

TEST_F(IndexFillCoverageTiling, rejects_out_of_range_dim)
{
    TilingCase tc;
    tc.xShape = {{2, 3, 4}, {2, 3, 4}};
    tc.yShape = tc.xShape;
    for (int64_t dim : {3L, -4L}) {
        tc.dim = dim;
        EXPECT_EQ(RunIndexFillTiling(tc).status, ge::GRAPH_FAILED) << "dim=" << dim;
    }
}

TEST_F(IndexFillCoverageTiling, platform_fallback_zero_core_fails)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling, nullptr);

    IndexFillCompileInfo compileInfo;
    compileInfo.totalCoreNum = 0;
    compileInfo.ubSizePlatForm = 196608;
    compileInfo.sysWorkspaceSize = SYS_WORKSPACE_SIZE;
    auto param = gert::TilingData::CreateCap(TILING_DATA_CAP);
    ASSERT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_VEC_CAP);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = static_cast<gert::ContinuousVector*>(static_cast<void*>(workspaceHolder.get()));
    ASSERT_NE(workspace, nullptr);
    gert::StorageShape xShape = {{2, 3}, {2, 3}};
    gert::StorageShape indicesShape = {{1}, {1}};
    gert::StorageShape valueShape = {{1}, {1}};
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("IndexFill")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &indicesShape, &valueShape})
                      .OutputShapes({&xShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(param.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* kernelContext = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernelContext, nullptr);
    auto* nodeInfo = context->GetComputeNodeInfo();
    ASSERT_NE(nodeInfo, nullptr);
    const size_t platformIndex = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum() + 1;
    auto* platformSlot = kernelContext->MutableInput(platformIndex);
    ASSERT_NE(platformSlot, nullptr);
    platformSlot->Set(nullptr, nullptr);
    ASSERT_EQ(context->GetPlatformInfo(), nullptr);
    EXPECT_EQ(opImpl->tiling(context), ge::GRAPH_FAILED);
}

TEST_F(IndexFillCoverageTiling, tiling_parse_rejects_zero_ub)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexFill");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    std::string info = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                               "Intrinsic_fix_pipe_l0c2out": false,
                                               "Intrinsic_data_move_l12ub": true,
                                               "Intrinsic_data_move_l0c2ub": true,
                                               "Intrinsic_data_move_out2l1_nd2nz": false,
                                               "UB_SIZE": 0, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                               "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                               "CORE_NUM": 48}})";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(info.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    IndexFillCompileInfo compileInfo;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({info.data(), static_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(parseContext, nullptr);
    ASSERT_NE(parseContext->GetPlatformInfo(), nullptr);
    ASSERT_TRUE(parseContext->GetPlatformInfo()->Init());
    FillPlatformRes(parseContext->GetPlatformInfo(), socInfos, aicoreSpec, intrinsics, false);
    EXPECT_EQ(opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
    EXPECT_EQ(compileInfo.ubSizePlatForm, 0U);
}

TEST_F(IndexFillCoverageTiling, simd_splits_q_and_handles_small_pn)
{
    TilingCase tc;
    tc.xShape = {{1, 2, 2048}, {1, 2, 2048}};
    tc.yShape = tc.xShape;
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, simd_large_q_uses_ub_else_branches)
{
    TilingCase tc;
    tc.xShape = {{24, 1, 20000}, {24, 1, 20000}};
    tc.yShape = tc.xShape;
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, simd_large_indices_uses_b64_key)
{
    TilingCase tc;
    tc.xShape = {{1, 2, 2048}, {1, 2, 2048}};
    tc.yShape = tc.xShape;
    tc.indicesShape = {{2147483648L}, {2147483648L}};
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, simd_dma_path_on_ascend960)
{
    TilingCase tc;
    tc.is960 = true;
    tc.xShape = {{256, 1, 1024}, {256, 1, 1024}};
    tc.yShape = tc.xShape;
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
    EXPECT_GT(result.workspaceSize, 0U);
}

TEST_F(IndexFillCoverageTiling, simd_dma_large_indices_uses_b64_key)
{
    TilingCase tc;
    tc.is960 = true;
    tc.xShape = {{256, 1, 1024}, {256, 1, 1024}};
    tc.yShape = tc.xShape;
    tc.indicesShape = {{2147483648L}, {2147483648L}};
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, simd_dma_small_pn_falls_through_to_simd)
{
    TilingCase tc;
    tc.is960 = true;
    tc.xShape = {{24, 1, 1024}, {24, 1, 1024}};
    tc.yShape = tc.xShape;
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, simt_small_tensor_uses_indices_mode)
{
    TilingCase tc;
    tc.xShape = {{1, 64, 1}, {1, 64, 1}};
    tc.yShape = tc.xShape;
    tc.indicesShape = {{4}, {4}};
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, simt_uses_n_mode_workspace)
{
    TilingCase tc;
    tc.xShape = {{1, 64, 1}, {1, 64, 1}};
    tc.yShape = tc.xShape;
    tc.indicesShape = {{13}, {13}};
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, simt_empty_tensor_uses_empty_template)
{
    TilingCase tc;
    tc.xShape = {{1, 0, 8}, {1, 0, 8}};
    tc.yShape = tc.xShape;
    tc.indicesShape = {{1}, {1}};
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, simt_large_tensor_uses_ub_else_and_b64_key)
{
    TilingCase tc;
    tc.xShape = {{1, 3000000000L, 1}, {1, 3000000000L, 1}};
    tc.yShape = tc.xShape;
    tc.indicesShape = {{1}, {1}};
    tc.dim = 1;
    auto result = RunIndexFillTiling(tc);
    EXPECT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_GT(result.blockDim, 0U);
}

TEST_F(IndexFillCoverageTiling, common_get_workspace_size_sets_sys_workspace)
{
    auto param = gert::TilingData::CreateCap(TILING_DATA_CAP);
    ASSERT_NE(param, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(WORKSPACE_VEC_CAP);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = static_cast<gert::ContinuousVector*>(static_cast<void*>(workspaceHolder.get()));
    ASSERT_NE(workspace, nullptr);
    gert::StorageShape shape = {{2, 3}, {2, 3}};
    IndexFillCompileInfo compileInfo;
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("IndexFill")
                      .NodeIoNum(1, 1)
                      .InputShapes({&shape})
                      .OutputShapes({&shape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(workspace)
                      .Build();
    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    IndexFillCommonTilingTestAccess tiling(context);
    EXPECT_EQ(tiling.CallGetWorkspaceSize(), ge::GRAPH_SUCCESS);
    size_t* sizes = context->GetWorkspaceSizes(1);
    ASSERT_NE(sizes, nullptr);
    EXPECT_EQ(sizes[0], SYS_WORKSPACE_SIZE);
}

TEST_F(IndexFillCoverageTiling, simt_tiling_data_to_string_covers_fields)
{
    IndexFill::IndexFillSimtTilingData simtData{};
    simtData.tilingKey = 1;
    simtData.p = 2;
    simtData.n = 3;
    simtData.q = 4;
    simtData.indicesNum = 5;
    simtData.coreNum = 6;
    simtData.usedCoreNum = 7;
    simtData.simdUsedCoreNum = 8;
    simtData.simtUsedCoreNum = 9;
    simtData.frontCoreNum = 10;
    simtData.blockSize = 11;
    simtData.tailBlockSize = 12;
    simtData.loopsPerFrontCore = 13;
    simtData.loopsPerTailCore = 14;
    const std::string simtStr = simtData.ToString();
    EXPECT_NE(simtStr.find("tilingKey: 1"), std::string::npos);
    EXPECT_NE(simtStr.find("loopsPerTailCore: 14"), std::string::npos);

    IndexFill::IndexFillSimtDenseIndicesTilingData denseData{};
    denseData.indicesUbFactor = 42;
    const std::string denseStr = denseData.ToString();
    EXPECT_NE(denseStr.find("indicesUbFactor: 42"), std::string::npos);
}
