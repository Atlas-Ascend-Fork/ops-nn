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
 * \file test_deformable_conv2d_tiling_cover.cpp
 * \brief DeformableConv2d tiling 补测：deformable_groups * kH * kW > MAX_KERNEL_SIZE 的大核分组分支。
 */

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;

class DeformableConv2dTilingCover : public testing::Test {};

TEST_F(DeformableConv2dTilingCover, LargeDeformableGroupsKernelSplit)
{
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                              "Intrinsic_fix_pipe_l0c2out": false,
                              "Intrinsic_data_move_l12ub": true,
                              "Intrinsic_data_move_l0c2ub": true,
                              "Intrinsic_data_move_out2l1_nd2nz": false,
                              "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                              "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                              "CORE_NUM": 64}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    struct DeformableConv2dCompileInfo {
        int32_t coreNum = 0;
    } compile_info;

    std::string op_type("DeformableConv2d");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    // x(N,H,W,C)={1,11,11,7}; weight(outC,kH,kW,inC/groups)={7,5,5,7};
    // deformable_groups=100, kH=kW=5 → 3*100*5*5=7500 offset 通道；dfg*kH*kW=2500 > MAX_KERNEL_SIZE(2048)
    gert::StorageShape x = {{1, 11, 11, 7}, {1, 11, 11, 7}};
    gert::StorageShape weight = {{7, 5, 5, 7}, {7, 5, 5, 7}};
    gert::StorageShape offsets = {{1, 7, 7, 7500}, {1, 7, 7, 7500}};
    gert::StorageShape bias = {{7}, {7}};
    gert::StorageShape out = {{1, 7, 7, 7}, {1, 7, 7, 7}};
    gert::StorageShape deformable_out = {{1, 7, 7, 7}, {1, 7, 7, 7}};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x, &weight, &offsets, &bias})
                      .OutputShapes({&out, &deformable_out})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeAttrs({{"kernel_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({5, 5})},
                                  {"stride", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"deformable_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(100)},
                                  {"modulated", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling_context->GetTilingKey(), 1);
}

/* ==================== 第三轮：tiling 残余可达分支 ==================== */
namespace {
const char* kDfmCompileInfo = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}})";

struct DfmTilingOpts {
    int32_t coreNum = 64;
    std::vector<int64_t> xDims{1, 8, 8, 4};
    std::vector<int64_t> wDims{4, 3, 3, 4};
    std::vector<int64_t> offsetsDims{1, 6, 6, 27};
    std::vector<int64_t> biasDims{4};
    std::vector<int64_t> outDims{1, 6, 6, 4};
    std::vector<int64_t> deformOutDims{1, 6, 6, 4};
    std::vector<int64_t> kernelSize{3, 3};
    std::vector<int64_t> stride{1, 1, 1, 1};
    std::vector<int64_t> padding{0, 0, 0, 0};
    std::vector<int64_t> dilation{1, 1, 1, 1};
    int64_t deformableGroups = 1;
    ge::DataType xDtype = ge::DT_FLOAT;
    ge::DataType wDtype = ge::DT_FLOAT;
};

gert::StorageShape ToDfmShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t d : dims) {
        shape.MutableOriginShape().AppendDim(d);
        shape.MutableStorageShape().AppendDim(d);
    }
    return shape;
}

struct DfmCompileInfoStub {
    int32_t coreNum = 0;
};

ge::graphStatus RunDfmTiling(const DfmTilingOpts& o)
{
    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(kDfmCompileInfo, soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    DfmCompileInfoStub compile_info;
    compile_info.coreNum = o.coreNum;

    gert::StorageShape x = ToDfmShape(o.xDims);
    gert::StorageShape weight = ToDfmShape(o.wDims);
    gert::StorageShape offsets = ToDfmShape(o.offsetsDims);
    gert::StorageShape bias = ToDfmShape(o.biasDims);
    gert::StorageShape out = ToDfmShape(o.outDims);
    gert::StorageShape deformable_out = ToDfmShape(o.deformOutDims);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_holder.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&x, &weight, &offsets, &bias})
                      .OutputShapes({&out, &deformable_out})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, o.xDtype, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(1, o.wDtype, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(2, o.xDtype, ge::FORMAT_NHWC, ge::FORMAT_NHWC)
                      .NodeInputTd(3, o.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, o.xDtype, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeOutputTd(1, o.xDtype, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeAttrs({{"kernel_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.kernelSize)},
                                  {"stride", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.stride)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.padding)},
                                  {"dilation", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.dilation)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"deformable_groups", Ops::NN::AnyValue::CreateFrom<int64_t>(o.deformableGroups)},
                                  {"modulated", Ops::NN::AnyValue::CreateFrom<bool>(true)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl("DeformableConv2d")->tiling;
    return tiling_func(tiling_context);
}

ge::graphStatus RunDfmTilingParse(bool nullCompileInfo, bool zeroCoreNum, int32_t* coreOut = nullptr)
{
    std::map<std::string, std::string> soc_infos;
    std::map<std::string, std::string> aicore_spec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(kDfmCompileInfo, soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    DfmCompileInfoStub compile_info;
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("DeformableConv2d")
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(kDfmCompileInfo), &platform_info})
                      .Outputs({nullCompileInfo ? nullptr : static_cast<void*>(&compile_info)})
                      .Build();
    auto* ctx = holder.GetContext<gert::TilingParseContext>();
    if (ctx == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (!zeroCoreNum) {
        ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
        ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    }
    using DfmParseFn = ge::graphStatus (*)(gert::TilingParseContext*);
    auto fn = reinterpret_cast<DfmParseFn>(
        gert::OpImplRegistry::GetInstance().GetOpImpl("DeformableConv2d")->tiling_parse);
    if (fn == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::graphStatus ret = fn(ctx);
    if (coreOut != nullptr) {
        *coreOut = compile_info.coreNum;
    }
    return ret;
}
} // namespace

TEST_F(DeformableConv2dTilingCover, MixedInputDtypeRejected)
{
    DfmTilingOpts o;
    o.wDtype = ge::DT_FLOAT16;
    EXPECT_EQ(RunDfmTiling(o), ge::GRAPH_FAILED);
}

TEST_F(DeformableConv2dTilingCover, InvalidKernelSizeAttrRejected)
{
    DfmTilingOpts o;
    o.kernelSize = {3};
    EXPECT_EQ(RunDfmTiling(o), ge::GRAPH_FAILED);
}

TEST_F(DeformableConv2dTilingCover, XRank3Rejected)
{
    DfmTilingOpts o;
    o.xDims = {8, 8, 4};
    o.offsetsDims = {6, 6, 27};
    EXPECT_EQ(RunDfmTiling(o), ge::GRAPH_FAILED);
}

TEST_F(DeformableConv2dTilingCover, SplitCoreTailVecNumComputed)
{
    DfmTilingOpts o;
    o.coreNum = 64; // vecNum = 128；n*outH = 1*6 = 6 → singleVecNum=0, tailVecNum=6
    EXPECT_EQ(RunDfmTiling(o), ge::GRAPH_SUCCESS);
}

TEST_F(DeformableConv2dTilingCover, TilingParseSuccess)
{
    int32_t coreNum = 0;
    ASSERT_EQ(RunDfmTilingParse(false, false, &coreNum), ge::GRAPH_SUCCESS);
    EXPECT_GT(coreNum, 0);
}

TEST_F(DeformableConv2dTilingCover, TilingParseNullCompileInfoRejected)
{
    EXPECT_EQ(RunDfmTilingParse(true, false), ge::GRAPH_FAILED);
}

TEST_F(DeformableConv2dTilingCover, TilingParseZeroCoreNumRejected)
{
    EXPECT_EQ(RunDfmTilingParse(false, true), ge::GRAPH_FAILED);
}
