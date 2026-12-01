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
 * \file test_foreach_exp_tiling.cpp
 * \brief arch35 SIMT tiling UT for foreach_exp (Ascend950)
 */

#include <algorithm>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "ut_op_util.h"
#include "../../../../op_kernel/arch35/foreach_exp_tiling_data.h"
#include "../../../../op_kernel/arch35/foreach_exp_tiling_key.h"
using namespace ut_util;

static void DoCase(std::initializer_list<int64_t> xShape, ge::DataType dt, uint64_t dtypeKey)
{
    fe::PlatFormInfos pf;
    std::map<std::string, std::string> soc, ai, intr;
    GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":253952,"CORE_NUM":64}})", soc, ai, intr);
    pf.Init();
    struct CompileInfo {
    } ci;
    auto opType = std::string("ForeachExp");
    auto tilingFn = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFn = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    std::string ciStr = R"({"device_id":null})";
    auto kh = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char*>(ciStr.c_str()), reinterpret_cast<void*>(&pf)})
                  .Outputs({&ci})
                  .Build();
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init();
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kh.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    ASSERT_EQ(tilingParseFn(kh.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    gert::StorageShape xS = {xShape, xShape}, yS = {xShape, xShape};
    auto param = gert::TilingData::CreateCap(4096);
    auto wsh = gert::ContinuousVector::Create<size_t>(4096);
    auto th = gert::TilingContextFaker()
                  .NodeIoNum(1, 1)
                  .IrInstanceNum({1})
                  .InputShapes({&xS})
                  .OutputShapes({&yS})
                  .CompileInfo(&ci)
                  .PlatformInfo(reinterpret_cast<char*>(&pf))
                  .NodeInputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                  .NodeOutputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                  .TilingData(param.get())
                  .Workspace(reinterpret_cast<gert::ContinuousVector*>(wsh.get()))
                  .Build();
    auto* ctx = th.GetContext<gert::TilingContext>();
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", ai);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intr);
    EXPECT_EQ(tilingFn(ctx), ge::GRAPH_SUCCESS);
    // A single small tensor is tensor-dense (tensorCount >= needCoreNum), so the route bit is set.
    EXPECT_EQ(ctx->GetTilingKey(), GET_TPL_TILING_KEY(dtypeKey, FOREACH_EXP_TPL_ROUTE_TENSOR_OWNED));
}

class ForeachExpTiling35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ForeachExpTiling35 SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ForeachExpTiling35 TearDown" << std::endl; }
};

using ShapeInit = std::initializer_list<int64_t>;

static void DoTilingCase(const std::vector<gert::StorageShape>& xShapes, ge::DataType dt, ge::DataType yDtype,
                         uint64_t dtypeKey, uint32_t expectBlockDim)
{
    struct ForeachExpCompileInfo {
    } ci;
    std::vector<gert::TilingContextPara::TensorDescription> ins;
    std::vector<gert::TilingContextPara::TensorDescription> outs;
    int64_t totalElements = 0;
    int64_t maxTensorElements = 0;
    for (const auto& shape : xShapes) {
        ins.emplace_back(shape, dt, ge::FORMAT_ND);
        outs.emplace_back(shape, yDtype, ge::FORMAT_ND);
        const int64_t shapeSize = shape.GetStorageShape().GetShapeSize();
        totalElements += shapeSize;
        maxTensorElements = std::max(maxTensorElements, shapeSize);
    }
    const uint32_t instanceNum = static_cast<uint32_t>(xShapes.size());
    gert::TilingContextPara tilingContextPara("ForeachExp", ins, outs, {instanceNum}, {instanceNum}, &ci, 64, 262144,
                                              4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.blockNum, expectBlockDim);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0U);
    ASSERT_GE(info.tilingDataSize, sizeof(ForeachExpTilingData));
    const auto* tilingData = reinterpret_cast<const ForeachExpTilingData*>(info.tilingData.get());
    EXPECT_EQ(tilingData->header.tensorCount, static_cast<int32_t>(xShapes.size()));
    EXPECT_EQ(tilingData->header.totalElements, totalElements);
    const int32_t expectUseLegacy = (totalElements > 4 * 1024 * 1024 || maxTensorElements >= 64 * 1024) ? 1 : 0;
    EXPECT_EQ(tilingData->header.useLegacy, expectUseLegacy);
    const int64_t blockDim = static_cast<int64_t>(expectBlockDim);
    const int64_t tensorsPerBlock = (static_cast<int64_t>(xShapes.size()) + blockDim - 1) / blockDim;
    const int64_t threadsPerTensor = FOREACH_EXP_SIMT_THREAD_NUM / tensorsPerBlock;
    const int64_t sliceElemsPerCore = (totalElements + blockDim - 1) / blockDim;
    const int64_t flatElemsPerThread = (sliceElemsPerCore + FOREACH_EXP_SIMT_THREAD_NUM - 1) /
                                       FOREACH_EXP_SIMT_THREAD_NUM;
    const bool busiestThreadNotSlowerThanFlat = (maxTensorElements + threadsPerTensor - 1) / threadsPerTensor <=
                                                flatElemsPerThread + 1;
    const int32_t expectUseTensorOwned = (expectUseLegacy == 0 && static_cast<int64_t>(xShapes.size()) >= blockDim &&
                                          busiestThreadNotSlowerThanFlat) ?
                                             1 :
                                             0;
    EXPECT_EQ(tilingData->header.useTensorOwned, expectUseTensorOwned);
    EXPECT_EQ(info.tilingKey,
              GET_TPL_TILING_KEY(dtypeKey, expectUseTensorOwned != 0 ? FOREACH_EXP_TPL_ROUTE_TENSOR_OWNED :
                                                                       FOREACH_EXP_TPL_ROUTE_FULL));
    EXPECT_EQ(tilingData->header.needCoreNum, static_cast<int32_t>(expectBlockDim));
    EXPECT_EQ(tilingData->prefix[0], 0);
    for (size_t i = 0; i < xShapes.size(); ++i) {
        EXPECT_EQ(tilingData->prefix[i + 1] - tilingData->prefix[i], xShapes[i].GetStorageShape().GetShapeSize());
        EXPECT_GE(tilingData->prefix[i + 1], tilingData->prefix[i]);
    }
    EXPECT_EQ(tilingData->prefix[xShapes.size()], totalElements);
}

static void DoPrefixCase(std::initializer_list<ShapeInit> xShapes, ge::DataType dt, uint64_t expectKey,
                         uint32_t expectBlockDim)
{
    std::vector<gert::StorageShape> storageShapes;
    for (const auto& dims : xShapes) {
        storageShapes.emplace_back(gert::StorageShape{dims, dims});
    }
    DoTilingCase(storageShapes, dt, dt, expectKey, expectBlockDim);
}

TEST_F(ForeachExpTiling35, foreach_exp_float32) { DoCase({4, 4}, ge::DT_FLOAT, 0); }

TEST_F(ForeachExpTiling35, foreach_exp_float16) { DoCase({4, 4}, ge::DT_FLOAT16, 1); }

TEST_F(ForeachExpTiling35, foreach_exp_bfloat16) { DoCase({4, 4}, ge::DT_BF16, 2); }

TEST_F(ForeachExpTiling35, foreach_exp_multi_tensor_prefix) { DoPrefixCase({{10}, {20}, {30}}, ge::DT_FLOAT, 0, 1); }

TEST_F(ForeachExpTiling35, foreach_exp_legacy_single_tensor_200k) { DoPrefixCase({{200000}}, ge::DT_FLOAT, 0, 64); }

TEST_F(ForeachExpTiling35, foreach_exp_legacy_large_total) { DoPrefixCase({{5000000}}, ge::DT_FLOAT, 0, 64); }

TEST_F(ForeachExpTiling35, foreach_exp_bf16_multi_tensor) { DoPrefixCase({{7}, {9}}, ge::DT_BF16, 2, 1); }

TEST_F(ForeachExpTiling35, foreach_exp_legacy_over_4m_small_tensors)
{
    std::vector<gert::StorageShape> shapes;
    for (int32_t i = 0; i < 100; ++i) {
        shapes.emplace_back(gert::StorageShape{{50000}, {50000}});
    }
    DoTilingCase(shapes, ge::DT_FLOAT, ge::DT_FLOAT, 0, 64);
}

TEST_F(ForeachExpTiling35, foreach_exp_tensor_owned_256x28)
{
    std::vector<gert::StorageShape> shapes;
    for (int32_t i = 0; i < 256; ++i) {
        shapes.emplace_back(gert::StorageShape{{28}, {28}});
    }
    DoTilingCase(shapes, ge::DT_FLOAT16, ge::DT_FLOAT16, 1, 7);
}

TEST_F(ForeachExpTiling35, foreach_exp_tensor_owned_177x2)
{
    std::vector<gert::StorageShape> shapes;
    for (int32_t i = 0; i < 177; ++i) {
        shapes.emplace_back(gert::StorageShape{{2}, {2}});
    }
    DoTilingCase(shapes, ge::DT_BF16, ge::DT_BF16, 2, 1);
}

TEST_F(ForeachExpTiling35, foreach_exp_flat_when_one_large_tensor_skews_the_list)
{
    std::vector<gert::StorageShape> shapes;
    for (int32_t i = 0; i < 135; ++i) {
        shapes.emplace_back(gert::StorageShape{{2720}, {2720}});
    }
    DoTilingCase(shapes, ge::DT_BF16, ge::DT_BF16, 2, 64);
}

TEST_F(ForeachExpTiling35, foreach_exp_flat_when_tensors_fewer_than_cores)
{
    std::vector<gert::StorageShape> shapes;
    for (int32_t i = 0; i < 4; ++i) {
        shapes.emplace_back(gert::StorageShape{{2000}, {2000}});
    }
    DoTilingCase(shapes, ge::DT_FLOAT, ge::DT_FLOAT, 0, 8);
}

TEST_F(ForeachExpTiling35, foreach_exp_empty_list)
{
    struct ForeachExpCompileInfo {
    } ci;
    std::vector<gert::TilingContextPara::TensorDescription> empty;
    gert::TilingContextPara tilingContextPara("ForeachExp", empty, empty, {0}, {0}, &ci, 64, 262144, 4096);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(FOREACH_EXP_TPL_SCH_MODE_FLOAT, FOREACH_EXP_TPL_ROUTE_FULL));
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0U);
    ASSERT_GE(info.tilingDataSize, sizeof(ForeachExpTilingData));
    const auto* tilingData = reinterpret_cast<const ForeachExpTilingData*>(info.tilingData.get());
    EXPECT_EQ(tilingData->header.tensorCount, 0);
    EXPECT_EQ(tilingData->header.totalElements, 0);
    EXPECT_EQ(tilingData->header.useLegacy, 0);
    EXPECT_EQ(tilingData->header.useTensorOwned, 0);
    EXPECT_EQ(tilingData->header.needCoreNum, 1);
}

TEST_F(ForeachExpTiling35, foreach_exp_all_empty_tensors)
{
    std::vector<gert::StorageShape> shapes = {gert::StorageShape{{0}, {0}}, gert::StorageShape{{0}, {0}}};
    DoTilingCase(shapes, ge::DT_FLOAT, ge::DT_FLOAT, 0, 1);
}
