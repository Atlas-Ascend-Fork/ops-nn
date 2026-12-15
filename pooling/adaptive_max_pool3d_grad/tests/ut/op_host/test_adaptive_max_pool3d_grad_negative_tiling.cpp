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
 * \file test_adaptive_max_pool3d_grad_negative_tiling.cpp
 * \brief AdaptiveMaxPool3DGrad 异常分支覆盖:
 *   - normal 模板: 单输出元素工作缓冲区即超过 UB 时 SetNormalParamsUB 拒绝
 *   - simt 模板: workspace 指针为空时 GetWorkspaceSize 拒绝
 *   - arch35 基类: platformInfo 为空、compileInfo 为空、coreNum 为 0、workspace 指针为空
 * 通过 test-local 子类直接驱动对应方法覆盖正常 tiling 流程难以到达的防御分支。
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "pooling/adaptive_max_pool3d_grad/op_host/adaptive_max_pool3d_grad_tiling.h"
#include "pooling/adaptive_max_pool3d_grad/op_host/adaptive_max_pool3d_grad_tiling_arch35.h"

using namespace std;
using namespace ge;

namespace {
class TestableNormalTiling : public optiling::AdaptiveMaxPool3DGradNormalTiling {
public:
    using optiling::AdaptiveMaxPool3DGradNormalTiling::AdaptiveMaxPool3DGradNormalTiling;
    using optiling::AdaptiveMaxPool3DGradNormalTiling::SetNormalParamsUB;
};

class TestableV35BaseTiling : public optiling::AdaptiveMaxPool3dGradTilingBaseV35 {
public:
    using optiling::AdaptiveMaxPool3dGradTilingBaseV35::AdaptiveMaxPool3dGradTilingBaseV35;
    using optiling::AdaptiveMaxPool3dGradTilingBaseV35::GetPlatformInfo;
    using optiling::AdaptiveMaxPool3dGradTilingBaseV35::GetShapeAttrsInfo;
    using optiling::AdaptiveMaxPool3dGradTilingBaseV35::GetWorkspaceSize;
};

struct FakerBundle {
    gert::KernelRunContextHolder holder;
    gert::TilingContext* context = nullptr;
};

// 将 context 中的 platformInfo 输入槽置空, 以覆盖平台信息缺失分支
static void NullPlatformInfo(gert::TilingContext* context)
{
    auto nodeInfo = context->GetComputeNodeInfo();
    size_t index = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum();
    auto chain = const_cast<gert::Chain*>(context->GetInput(index + 1U));
    ASSERT_NE(chain, nullptr);
    chain->GetValue<fe::PlatFormInfos*>() = nullptr;
}

// 将 context 中的 compileInfo 输入槽置空, 以覆盖编译信息缺失分支
static void NullCompileInfo(gert::TilingContext* context)
{
    auto nodeInfo = context->GetComputeNodeInfo();
    size_t index = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum();
    auto chain = const_cast<gert::Chain*>(context->GetInput(index));
    ASSERT_NE(chain, nullptr);
    chain->GetValue<void*>() = nullptr;
}

// 将 context 中的 workspace 输出槽置空, 以覆盖 workspace 指针缺失分支
static void NullWorkspace(gert::TilingContext* context)
{
    auto chain = context->GetOutput(gert::TilingContext::kOutputWorkspace);
    ASSERT_NE(chain, nullptr);
    chain->GetValue<void*>() = nullptr;
}
} // namespace

class AdaptiveMaxPool3DGradNegativeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AdaptiveMaxPool3DGradNegativeTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "AdaptiveMaxPool3DGradNegativeTiling TearDown" << std::endl; }
};

// 构造最小 TilingContext(必须携带 platform info 才能构建成功), 可在构建后按需清空 platform/workspace
static FakerBundle BuildContext(void* compileInfo, bool withWorkspace)
{
    static gert::StorageShape xShape = {{5, 640, 1, 64, 64}, {5, 640, 1, 64, 64}};
    static gert::StorageShape gradShape = {{5, 640, 1, 1, 1}, {5, 640, 1, 1, 1}};
    static gert::StorageShape argmaxShape = {{5, 640, 1, 1, 1}, {5, 640, 1, 1, 1}};
    static gert::StorageShape dxShape = {{5, 640, 1, 64, 64}, {5, 640, 1, 64, 64}};
    static auto tilingData = gert::TilingData::CreateCap(4096);
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    static fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    static optiling::AdaptiveMaxPool3dGradCompileInfoV35 dummyCompileInfo;
    dummyCompileInfo.coreNum = 1;
    dummyCompileInfo.ubSizePlatForm = 196608;

    (void)withWorkspace;
    FakerBundle bundle;
    bundle.holder = gert::TilingContextFaker()
                        .SetOpType("AdaptiveMaxPool3DGrad")
                        .NodeIoNum(3, 1)
                        .IrInstanceNum({1, 1, 1})
                        .InputShapes({&xShape, &gradShape, &argmaxShape})
                        .OutputShapes({&dxShape})
                        .CompileInfo(compileInfo != nullptr ? compileInfo : &dummyCompileInfo)
                        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                        .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                        .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                        .TilingData(tilingData.get())
                        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                        .Build();
    bundle.context = bundle.holder.GetContext<gert::TilingContext>();
    return bundle;
}

// normal 模板: 单输出元素工作缓冲区超过 UB(maxUbSize 设为 0), SetNormalParamsUB 返回 false
TEST_F(AdaptiveMaxPool3DGradNegativeTiling, normal_params_ub_overflow)
{
    auto bundle = BuildContext(nullptr, true);
    ASSERT_NE(bundle.context, nullptr);

    TestableNormalTiling tiling(bundle.context);
    auto& p = tiling.maxPoolGradParams;
    p.maxUbSize = 0;
    p.xDtypeSize = 4;
    p.vl = 64;
    p.kdMax = 1;
    p.khMax = 1;
    p.kwMax = 1;
    p.isOverLap = false;
    p.baseDo = 1;
    p.baseHo = 1;
    p.singleCoreWo = 1;
    p.doDim = 1;
    p.hoDim = 1;
    p.woDim = 1;
    p.diDim = 1;
    p.hiDim = 1;
    p.wiDim = 1;

    EXPECT_FALSE(tiling.SetNormalParamsUB());
}

// arch35 基类: platformInfo 为空时 GetShapeAttrsInfo 拒绝
TEST_F(AdaptiveMaxPool3DGradNegativeTiling, v35_get_shape_attrs_null_platform)
{
    auto bundle = BuildContext(nullptr, true);
    ASSERT_NE(bundle.context, nullptr);
    NullPlatformInfo(bundle.context);
    ASSERT_EQ(bundle.context->GetPlatformInfo(), nullptr);

    TestableV35BaseTiling tiling(bundle.context);
    EXPECT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

// arch35 基类: platformInfo 与 compileInfo 均为空时 GetPlatformInfo 拒绝
TEST_F(AdaptiveMaxPool3DGradNegativeTiling, v35_get_platform_null_compile_info)
{
    auto bundle = BuildContext(nullptr, true);
    ASSERT_NE(bundle.context, nullptr);
    NullPlatformInfo(bundle.context);
    NullCompileInfo(bundle.context);
    ASSERT_EQ(bundle.context->GetPlatformInfo(), nullptr);
    ASSERT_EQ(bundle.context->GetCompileInfo(), nullptr);

    TestableV35BaseTiling tiling(bundle.context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_FAILED);
}

// arch35 基类: platformInfo 为空, compileInfo 中 coreNum 为 0 时 GetPlatformInfo 拒绝
TEST_F(AdaptiveMaxPool3DGradNegativeTiling, v35_get_platform_zero_core_num)
{
    static optiling::AdaptiveMaxPool3dGradCompileInfoV35 compileInfo;
    compileInfo.coreNum = 0;
    compileInfo.ubSizePlatForm = 0;
    auto bundle = BuildContext(&compileInfo, true);
    ASSERT_NE(bundle.context, nullptr);
    NullPlatformInfo(bundle.context);
    ASSERT_EQ(bundle.context->GetPlatformInfo(), nullptr);

    TestableV35BaseTiling tiling(bundle.context);
    EXPECT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_FAILED);
}

// arch35 基类: workspace 指针为空时 GetWorkspaceSize 拒绝
TEST_F(AdaptiveMaxPool3DGradNegativeTiling, v35_get_workspace_null)
{
    auto bundle = BuildContext(nullptr, true);
    ASSERT_NE(bundle.context, nullptr);
    NullWorkspace(bundle.context);

    TestableV35BaseTiling tiling(bundle.context);
    EXPECT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_FAILED);
}

// simt 模板: 正常 tiling 流程中 workspace 指针为空, GetWorkspaceSize 拒绝
TEST_F(AdaptiveMaxPool3DGradNegativeTiling, simt_get_workspace_null)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4AdaptiveMaxPool3DGradCompileInfo compileInfo;

    std::string opType("AdaptiveMaxPool3DGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    gert::StorageShape xShape = {{5, 640, 1, 64, 64}, {5, 640, 1, 64, 64}};
    gert::StorageShape gradShape = {{5, 640, 1, 1, 1}, {5, 640, 1, 1, 1}};
    gert::StorageShape argmaxShape = {{5, 640, 1, 1, 1}, {5, 640, 1, 1, 1}};
    gert::StorageShape dxShape = {{5, 640, 1, 64, 64}, {5, 640, 1, 64, 64}};
    auto tilingData = gert::TilingData::CreateCap(4096);

    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &gradShape, &argmaxShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .TilingData(tilingData.get())
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_FAILED);
}
