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
 * \file test_max_pool_v3_grad_negative_tiling.cpp
 * \brief MaxPoolV3Grad 异常分支覆盖:
 *   - 基类: ComputeOneDim 计算 numerator / ceil 末尾窗口时溢出; GetPlatformInfo 的 coreNum 为 0、
 *     ubSize 不大于 DCACHE 的拒绝分支
 *   - simt 模板: workspace 大小计算溢出、local memory 超过 uint32 上限、SetLocalMemorySize 失败
 */

#include <iostream>
#include <limits>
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

#include "pooling/max_pool_v3_grad/op_host/arch35/max_pool_v3_grad_tiling.h"
#include "pooling/max_pool_v3_grad/op_host/arch35/max_pool_v3_grad_tiling_simt.h"

using namespace std;
using namespace ge;

namespace {
struct TilingCase {
    std::vector<int64_t> origInput{1, 1, 4, 4};
    std::vector<int64_t> origOutput{1, 1, 2, 2};
    std::vector<int64_t> grad{1, 1, 2, 2};
    std::vector<int64_t> outGrad{1, 1, 4, 4};
    std::vector<int64_t> ksize{1, 1, 2, 2};
    std::vector<int64_t> strides{1, 1, 2, 2};
    std::string paddingMode = "CALCULATED";
    std::vector<int64_t> pads{0, 0, 0, 0};
    std::string dataFormat = "NCHW";
    bool globalPooling = false;
    bool ceilMode = false;
    uint64_t ubSize = 262144;
    uint64_t coreNum = 64;
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

static ge::graphStatus RunTiling(const TilingCase& tc, gert::TilingContext** outContext = nullptr,
                                 gert::KernelRunContextHolder* outHolder = nullptr)
{
    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 262144, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    {
        const string ubKey = "\"UB_SIZE\": 262144";
        auto pos = compileInfoString.find(ubKey);
        if (pos == string::npos) {
            return ge::GRAPH_FAILED;
        }
        compileInfoString.replace(pos, ubKey.size(), "\"UB_SIZE\": " + std::to_string(tc.ubSize));
    }
    if (tc.coreNum != 64) {
        const string coreKey = "\"CORE_NUM\": 64";
        auto pos = compileInfoString.find(coreKey);
        if (pos == string::npos) {
            return ge::GRAPH_FAILED;
        }
        compileInfoString.replace(pos, coreKey.size(),
                                  "\"CORE_NUM\": " + std::to_string(tc.coreNum) +
                                      ", \"vector_core_cnt\": " + std::to_string(tc.coreNum) +
                                      ", \"cube_core_cnt\": " + std::to_string(tc.coreNum));
    }
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    struct MaxPoolV3GradCompileInfo {
    } compileInfo;

    std::string opType("MaxPoolV3Grad");
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(4, 2)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    if (!kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init()) {
        return ge::GRAPH_FAILED;
    }
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    if (tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    static gert::StorageShape origInputShape;
    static gert::StorageShape origOutputShape;
    static gert::StorageShape gradShape;
    static gert::StorageShape outGradShape;
    origInputShape = MakeStorageShape(tc.origInput);
    origOutputShape = MakeStorageShape(tc.origOutput);
    gradShape = MakeStorageShape(tc.grad);
    outGradShape = MakeStorageShape(tc.outGrad);

    static auto param = gert::TilingData::CreateCap(4096);
    static auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&origInputShape, &origOutputShape, &gradShape})
                      .OutputShapes({&outGradShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(tc.ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(tc.strides)},
                                  {"padding_mode", Ops::NN::AnyValue::CreateFrom<std::string>(tc.paddingMode)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(tc.pads)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(tc.dataFormat)},
                                  {"global_pooling", Ops::NN::AnyValue::CreateFrom<bool>(tc.globalPooling)},
                                  {"ceil_mode", Ops::NN::AnyValue::CreateFrom<bool>(tc.ceilMode)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    if (outHolder != nullptr) {
        *outHolder = std::move(holder);
    }
    gert::TilingContext* tilingContext = outHolder != nullptr ? outHolder->GetContext<gert::TilingContext>() :
                                                                holder.GetContext<gert::TilingContext>();
    if (tilingContext == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    if (outContext != nullptr) {
        *outContext = tilingContext;
    }
    return tilingFunc(tilingContext);
}
} // namespace

class MaxPoolV3GradNegativeTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPoolV3GradNegativeTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaxPoolV3GradNegativeTiling TearDown" << std::endl; }
};

// 基类 ComputeOneDim: input - kernel + pads 计算 numerator 溢出
TEST_F(MaxPoolV3GradNegativeTiling, base_compute_numerator_overflow)
{
    TilingCase tc;
    tc.origInput = {1, 1, std::numeric_limits<int64_t>::max(), 1};
    tc.origOutput = {1, 1, 1, 1};
    tc.grad = {1, 1, 1, 1};
    tc.outGrad = {1, 1, std::numeric_limits<int64_t>::max(), 1};
    tc.ksize = {1, 1, 255, 1};
    tc.strides = {1, 1, 1, 1};
    tc.pads = {254, 254, 0, 0};
    tc.paddingMode = "CALCULATED";
    tc.ceilMode = false;
    EXPECT_EQ(RunTiling(tc), ge::GRAPH_FAILED);
}

// 基类 ComputeOneDim: ceil 模式末尾窗口 inputSize + padBefore 溢出
TEST_F(MaxPoolV3GradNegativeTiling, base_ceil_last_window_overflow)
{
    TilingCase tc;
    tc.origInput = {1, 1, std::numeric_limits<int64_t>::max(), 1};
    tc.origOutput = {1, 1, std::numeric_limits<int64_t>::max(), 1};
    tc.grad = {1, 1, std::numeric_limits<int64_t>::max(), 1};
    tc.outGrad = {1, 1, std::numeric_limits<int64_t>::max(), 1};
    tc.ksize = {1, 1, 2, 1};
    tc.strides = {1, 1, 1, 1};
    tc.pads = {1, 0, 0, 0};
    tc.paddingMode = "CALCULATED";
    tc.ceilMode = true;
    EXPECT_EQ(RunTiling(tc), ge::GRAPH_FAILED);
}

// 基类 GetPlatformInfo: AIV coreNum 为 0 时拒绝
TEST_F(MaxPoolV3GradNegativeTiling, base_zero_core_num)
{
    TilingCase tc;
    tc.coreNum = 0;
    EXPECT_EQ(RunTiling(tc), ge::GRAPH_FAILED);
}

// 基类 GetPlatformInfo: ubSize 不大于 DCACHE 时拒绝
TEST_F(MaxPoolV3GradNegativeTiling, base_ub_size_too_small)
{
    TilingCase tc;
    tc.ubSize = 1024;
    EXPECT_EQ(RunTiling(tc), ge::GRAPH_FAILED);
}

// simt 模板 GetWorkspaceSize: argmax workspace 计算溢出
TEST_F(MaxPoolV3GradNegativeTiling, simt_workspace_overflow)
{
    TilingCase tc;
    gert::TilingContext* context = nullptr;
    gert::KernelRunContextHolder holder;
    RunTiling(tc, &context, &holder);
    ASSERT_NE(context, nullptr);

    optiling::MaxPoolV3GradSimtTiling tiling(context);
    tiling.totalOutputElements_ = std::numeric_limits<int64_t>::max();
    tiling.needInt64Indices_ = false;
    EXPECT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_FAILED);
}

// simt 模板 PostTiling: local memory 大小超过 uint32 上限
TEST_F(MaxPoolV3GradNegativeTiling, simt_local_memory_overflow)
{
    TilingCase tc;
    gert::TilingContext* context = nullptr;
    gert::KernelRunContextHolder holder;
    RunTiling(tc, &context, &holder);
    ASSERT_NE(context, nullptr);

    optiling::MaxPoolV3GradSimtTiling tiling(context);
    tiling.needCoreNum_ = 1;
    tiling.ubSize_ = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 2 * 1024 * 1024;
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_FAILED);
}

// simt 模板 PostTiling: SetLocalMemorySize 失败(dyn ubuf 输出槽为空)
TEST_F(MaxPoolV3GradNegativeTiling, simt_set_local_memory_size_fail)
{
    TilingCase tc;
    gert::TilingContext* context = nullptr;
    gert::KernelRunContextHolder holder;
    RunTiling(tc, &context, &holder);
    ASSERT_NE(context, nullptr);
    auto* kernelCtx = static_cast<gert::KernelContext*>(context);
    kernelCtx->context_.values[kernelCtx->context_.input_size + gert::TilingContext::kOutputDynUBufSize] = nullptr;

    optiling::MaxPoolV3GradSimtTiling tiling(context);
    tiling.needCoreNum_ = 1;
    tiling.ubSize_ = 196608;
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_FAILED);
}
