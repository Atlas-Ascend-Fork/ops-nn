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
#include <map>
#include <string>
#include <vector>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/scatter_add_tiling.h"
#include "../../../../op_host/arch35/scatter_add_tiling_base.h"

using namespace ge;

namespace optiling {
struct CalParams {
    int64_t indicesNum;
    int64_t updatesNum;
    int64_t updatesDataNum;
    int64_t ubSize;
    int64_t varSize;
    int64_t indicesSize;
    int64_t varDataEachBlock;
    int64_t varNum;
    int64_t coreNum;
    int64_t maxIndice;
    int64_t addDataNum;
    int64_t varDimNum;
    int64_t supportAtomic;
};

void CalAtomicBranchRunningParams(gert::TilingContext* context, ScatterAddTilingParams* tilingDataPtr,
                                  CalParams& calParams);
void CalNotAtomicBranchRunningParams(gert::TilingContext* context, ScatterAddTilingParams* tilingDataPtr,
                                     CalParams& calParams);
void CalScatterAddHighPerfBranchParams(gert::TilingContext* context, ScatterAddTilingParams* tilingDataPtr,
                                       CalParams& calParams);
bool CheckScatterAddShape(const gert::TilingContext* context, const ScatterAddCalcShapeInfo& calcShapeInfo);
bool GetScatterAddCompileParams(const gert::TilingContext* context, const ScatterAddCompileInfo* compileInfo,
                                CalParams& calParams);
} // namespace optiling

namespace {
constexpr size_t kTilingDataCapacity = 4096;
constexpr size_t kWorkspaceCapacity = 4096;
constexpr int64_t kDefaultCoreNum = 64;
constexpr int64_t kDefaultUbSize = 8192;
constexpr int64_t kFloat32Size = 4;
constexpr int64_t kInt32Size = 4;
constexpr int64_t kSupportAtomicEnabled = 1;
constexpr int64_t kDefaultMinValue = 1;
struct ScatterAddExtraTest : public testing::Test {
    gert::StorageShape varShape_{{4, 8}, {4, 8}};
    gert::StorageShape idxShape_{{2, 1}, {2, 1}};
    gert::StorageShape updShape_{{2, 8}, {2, 8}};
    fe::PlatFormInfos platform_;
    optiling::ScatterAddCompileInfo compileInfo_{};
    std::unique_ptr<uint8_t[]> tilingData_;
    std::unique_ptr<uint8_t[]> ws_;
    std::unique_ptr<gert::KernelRunContextHolder> holder_;
    gert::TilingContext* context_ = nullptr;

    void SetUp() override
    {
        platform_.Init();
        tilingData_ = gert::TilingData::CreateCap(kTilingDataCapacity);
        ws_ = gert::ContinuousVector::Create<size_t>(kWorkspaceCapacity);
        compileInfo_.core_num = kDefaultCoreNum;
        compileInfo_.ub_size = kDefaultUbSize;
        compileInfo_.var_size = kFloat32Size;
        compileInfo_.indices_size = kInt32Size;
        compileInfo_.support_atomic = kSupportAtomicEnabled;
        auto holder = gert::TilingContextFaker()
                          .SetOpType("ScatterAdd")
                          .NodeIoNum(3, 1)
                          .IrInstanceNum({1, 1, 1})
                          .InputShapes({&varShape_, &idxShape_, &updShape_})
                          .OutputShapes({&varShape_})
                          .CompileInfo(&compileInfo_)
                          .PlatformInfo(reinterpret_cast<char*>(&platform_))
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .TilingData(reinterpret_cast<gert::TilingData*>(tilingData_.get()))
                          .Workspace(reinterpret_cast<gert::ContinuousVector*>(ws_.get()))
                          .Build();
        holder_ = std::make_unique<gert::KernelRunContextHolder>(std::move(holder));
        context_ = holder_->GetContext<gert::TilingContext>();
        ASSERT_NE(context_, nullptr);
    }
};
} // namespace

TEST_F(ScatterAddExtraTest, cal_atomic_branch_modes)
{
    optiling::ScatterAddTilingParams tiling{};
    tiling.Init();
    optiling::CalParams params{};
    params.indicesNum = 32;
    params.updatesNum = 8;
    params.updatesDataNum = 16;
    params.ubSize = 2048;
    params.varSize = kFloat32Size;
    params.indicesSize = kInt32Size;
    params.varDataEachBlock = 8;
    params.varNum = 32;
    params.coreNum = 4;
    params.supportAtomic = kSupportAtomicEnabled;

    optiling::CalAtomicBranchRunningParams(context_, &tiling, params);

    params.updatesDataNum = 24;
    params.varDataEachBlock = 4;
    params.ubSize = 32;
    optiling::CalAtomicBranchRunningParams(context_, &tiling, params);

    params.updatesDataNum = 3;
    params.varDataEachBlock = 4;
    params.updatesNum = 3;
    params.ubSize = 64;
    optiling::CalAtomicBranchRunningParams(context_, &tiling, params);

    params.varSize = 0;
    optiling::CalAtomicBranchRunningParams(context_, &tiling, params);
}

TEST_F(ScatterAddExtraTest, cal_not_atomic_branch_modes)
{
    optiling::ScatterAddTilingParams tiling{};
    tiling.Init();
    optiling::CalParams params{};
    params.indicesNum = 64;
    params.updatesNum = 8;
    params.updatesDataNum = 16;
    params.ubSize = kDefaultUbSize;
    params.varSize = kFloat32Size;
    params.indicesSize = kInt32Size;
    params.varDataEachBlock = 4;
    params.varNum = 128;
    params.coreNum = 4;
    tiling.indice_step = 1;

    optiling::CalNotAtomicBranchRunningParams(context_, &tiling, params);

    params.varNum = 4096;
    optiling::CalNotAtomicBranchRunningParams(context_, &tiling, params);

    params.updatesDataNum = 32;
    params.varSize = kFloat32Size;
    params.ubSize = 4096;
    params.varNum = 4096;
    optiling::CalNotAtomicBranchRunningParams(context_, &tiling, params);

    params.updatesDataNum = 3;
    params.varDataEachBlock = 4;
    params.varNum = 16;
    params.ubSize = kDefaultUbSize;
    optiling::CalNotAtomicBranchRunningParams(context_, &tiling, params);

    params.varNum = 4096;
    optiling::CalNotAtomicBranchRunningParams(context_, &tiling, params);
}

TEST_F(ScatterAddExtraTest, cal_high_perf_and_shape_and_compile_params)
{
    optiling::ScatterAddTilingParams tiling{};
    tiling.Init();
    optiling::CalParams params{};
    params.indicesNum = 64;
    params.updatesNum = 8;
    params.updatesDataNum = 16;
    params.ubSize = kDefaultUbSize;
    params.varSize = kFloat32Size;
    params.indicesSize = kInt32Size;
    params.varDataEachBlock = 8;
    params.varNum = 32;
    params.coreNum = 4;
    params.supportAtomic = kSupportAtomicEnabled;
    optiling::CalScatterAddHighPerfBranchParams(context_, &tiling, params);

    params.updatesDataNum = 8;
    optiling::CalScatterAddHighPerfBranchParams(context_, &tiling, params);

    optiling::ScatterAddCalcShapeInfo shapeInfo{};
    shapeInfo.var_shape = {4, 8, 2};
    shapeInfo.indices_shape = {2, 1};
    shapeInfo.updates_shape = {2, 1, 8, 2};
    shapeInfo.out_shape = {4, 8, 2};
    EXPECT_TRUE(optiling::CheckScatterAddShape(context_, shapeInfo));

    shapeInfo.out_shape = {4, 8};
    EXPECT_FALSE(optiling::CheckScatterAddShape(context_, shapeInfo));
    shapeInfo.out_shape = {4, 8, 2};
    shapeInfo.updates_shape = {2, 8, 2, 1};
    EXPECT_FALSE(optiling::CheckScatterAddShape(context_, shapeInfo));
    shapeInfo.updates_shape = {3, 8, 2};
    EXPECT_FALSE(optiling::CheckScatterAddShape(context_, shapeInfo));
    shapeInfo.updates_shape = {2, 1, 7, 2};
    EXPECT_FALSE(optiling::CheckScatterAddShape(context_, shapeInfo));
    shapeInfo.indices_shape = {1};
    shapeInfo.updates_shape = {8, 2};
    EXPECT_TRUE(optiling::CheckScatterAddShape(context_, shapeInfo));

    optiling::ScatterAddCompileInfo compileInfo{};
    compileInfo.core_num = kDefaultCoreNum;
    compileInfo.ub_size = kDefaultUbSize;
    compileInfo.var_size = kFloat32Size;
    compileInfo.indices_size = kInt32Size;
    compileInfo.support_atomic = kSupportAtomicEnabled;
    optiling::CalParams out{};
    EXPECT_TRUE(optiling::GetScatterAddCompileParams(context_, &compileInfo, out));
    EXPECT_EQ(out.coreNum, kDefaultCoreNum);
    EXPECT_EQ(out.ubSize, kDefaultUbSize);
    EXPECT_EQ(out.varSize, kFloat32Size);
    EXPECT_EQ(out.indicesSize, kInt32Size);
    EXPECT_EQ(out.supportAtomic, kSupportAtomicEnabled);
    compileInfo.core_num = 0;
    EXPECT_FALSE(optiling::GetScatterAddCompileParams(context_, &compileInfo, out));

    optiling::ScatterAddCompileInfo compileInfo2{};
    optiling::CalParams out2{};
    EXPECT_TRUE(optiling::GetScatterAddCompileParams(context_, &compileInfo2, out2));
    EXPECT_EQ(out2.coreNum, kDefaultMinValue);
    EXPECT_EQ(out2.ubSize, kDefaultMinValue);
    EXPECT_EQ(out2.varSize, kDefaultMinValue);
    EXPECT_EQ(out2.indicesSize, kDefaultMinValue);
    EXPECT_EQ(out2.supportAtomic, kDefaultMinValue);
    compileInfo2.ub_size = 0;
    EXPECT_FALSE(optiling::GetScatterAddCompileParams(context_, &compileInfo2, out2));
}

TEST_F(ScatterAddExtraTest, create_compile_info)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("ScatterAdd");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->compile_info_creator, nullptr);
    void* info = impl->compile_info_creator();
    ASSERT_NE(info, nullptr);
    impl->compile_info_deleter(info);
}

TEST_F(ScatterAddExtraTest, direct_base_helper_paths)
{
    optiling::ScatterAddTiling tiling(context_);
    tiling.varTypeSize_ = kFloat32Size;
    tiling.varDtype_ = ge::DT_FLOAT;
    tiling.indicesDtype_ = ge::DT_INT32;
    tiling.indicesDtypeSize_ = kInt32Size;
    tiling.updatesDtypeSize_ = kFloat32Size;
    tiling.varShape_[0] = 4;
    tiling.varShape_[1] = 64;
    tiling.indicesNum_ = 8;
    tiling.totalCoreNum_ = 48;
    tiling.ubSize_ = 196608;

    tiling.varShape_[0] = 40000;
    tiling.TilingSimtSort();
    tiling.varShape_[0] = 500;
    tiling.TilingSimtSort();

    tiling.indicesNum_ = 64;
    tiling.varShape_[1] = 128;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.updatesSize_ = 1;
    tiling.TilingSimdNotSupportAtomicAddCompute(false);

    tiling.isSimt_ = false;
    tiling.varShape_[0] = 100;
    tiling.varShape_[1] = 10000000;
    tiling.indicesNum_ = 4096;
    tiling.totalCoreNum_ = kDefaultCoreNum;
    tiling.ubSize_ = 196608;
    tiling.indicesDtypeSize_ = kInt32Size;
    tiling.updatesDtypeSize_ = kFloat32Size;
    tiling.indicesDtype_ = ge::DT_INT32;
    tiling.ScatterAddDeterministicTiling();

    tiling.varShape_[2 - 1] = 16;
    tiling.varShape_[0] = 100;
    tiling.varShape_[1] = 16;
    tiling.varTypeSize_ = kFloat32Size;
    tiling.indicesNum_ = 4096;
    tiling.ubSize_ = kDefaultUbSize;
    tiling.ScatterAddDeterministicTiling();

    tiling.indicesDtype_ = ge::DT_INT32;
    tiling.varShape_[0] = 300;
    tiling.GetCastType();
    tiling.indicesDtype_ = ge::DT_INT64;
    tiling.varShape_[0] = 300;
    tiling.GetCastType();
    tiling.indicesDtype_ = ge::DT_INT64;
    tiling.varShape_[0] = 40000;
    tiling.GetCastType();

    tiling.isAscend96_ = true;
    tiling.varSize_ = 100;
    tiling.varTypeSize_ = kFloat32Size;
    tiling.indicesDtype_ = ge::DT_INT32;
    tiling.indicesDtypeSize_ = kInt32Size;
    tiling.updatesDtypeSize_ = kFloat32Size;
    tiling.varShape_[0] = 4;
    tiling.varShape_[1] = 100;
    tiling.indicesNum_ = 1;
    tiling.totalCoreNum_ = kDefaultCoreNum;
    tiling.ubSize_ = 196608;
    (void)tiling.IsSimdDma();
    tiling.varSize_ = 600000000;
    (void)tiling.IsSimdDma();

    tiling.isCastIndices_ = 0;
    tiling.varShape_[1] = 640;
    tiling.normBlockRow_ = 10;
    tiling.normBlockCol_ = 64;
    tiling.indicesNum_ = 100;
    tiling.ubSize_ = 196608;
    tiling.updatesDtypeSize_ = kFloat32Size;
    tiling.indicesDtypeSize_ = kInt32Size;
    EXPECT_EQ(tiling.SimdDmaTiling(), ge::GRAPH_SUCCESS);

    tiling.isCastIndices_ = 1;
    tiling.normBlockCol_ = 1;
    tiling.normBlockRow_ = 20000;
    EXPECT_EQ(tiling.SimdDmaTiling(), ge::GRAPH_SUCCESS);

    tiling.isCastIndices_ = 0;
    tiling.normBlockCol_ = 1;
    tiling.normBlockRow_ = 20000;
    EXPECT_EQ(tiling.SimdDmaTiling(), ge::GRAPH_SUCCESS);

    tiling.indicesNum_ = 5;
    tiling.varShape_[1] = 100;
    tiling.updatesDtypeSize_ = kFloat32Size;
    tiling.SimdTiling(4, 5, 100, false);
    tiling.indicesNum_ = 1;
    tiling.SimdTiling(4, 5, 100, false);
    tiling.indicesNum_ = 4;
    tiling.SimdTiling(2, 8, 500, true);

    tiling.ubSize_ = 196608;
    tiling.ubFactorCol_ = 16;
    tiling.updatesDtypeSize_ = kFloat32Size;
    tiling.indicesDtypeSize_ = kInt32Size;
    tiling.indicesDtype_ = ge::DT_INT32;
    tiling.indicesCastMode_ = 0;
    tiling.CalBestBaseSize(1, 100);

    tiling.varTypeSize_ = kFloat32Size;
    tiling.varShape_[0] = 40000;
    tiling.varShape_[1] = 64;
    tiling.indicesNum_ = 64;
    tiling.totalCoreNum_ = 48;
    tiling.indicesDtype_ = ge::DT_INT32;
    tiling.indicesCastMode_ = 0;
    tiling.TilingSimdSupportAtomicAddSortCompute();
}
