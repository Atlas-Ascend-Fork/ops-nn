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
#include <map>
#include <string>
#include <vector>
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_host/arch35/gather_v2_tiling_arch35.h"
#include "../../../../op_host/arch35/gather_v2_tiling.h"

using namespace ge;

namespace optiling {
bool CheckAndUpdateAxisAndBatchdims(const gert::TilingContext* context, int64_t& axis, int64_t& batchDims,
                                    int64_t paramsDims, int64_t indicesDims);
bool ProcessDirectGatherTmpl(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo,
                             int64_t availableUbSize);
bool DoCacheModeAlignCheck(int64_t axis, const GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo);
bool DoCacheModeTilingAlign(int64_t axis, GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo);
bool DoCacheModeNotAlignCheck(int64_t axis, int64_t oneParamRowSize, const GatherV2TilingParams* params,
                              const GatherV2CompileInfo* compileInfo);
bool DoCacheModeTilingNotAlian(int64_t axis, GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo);
bool DoCpuPreprocessCheck(int64_t axis, int64_t oneParamRowSize, int64_t partUbSize, const GatherV2TilingParams* params,
                          const GatherV2CompileInfo* compileInfo);
bool DoCacheModeTilingwithCpuPreprocess(int64_t axis, GatherV2TilingParams* params,
                                        const GatherV2CompileInfo* compileInfo);
bool BlockAlignForParamsTiling(GatherV2TilingParams* params, int64_t indicesNumPerLoop, int64_t resUbSize,
                               int64_t paramsDataSize);
bool BlockLessForIndicesTiling(GatherV2TilingParams* params, int64_t indicesNumPerLoop, int64_t resUbSize,
                               int64_t paramsDataSize, int64_t blockNum);
bool BlockLessForParamsTiling(GatherV2TilingParams* params, int64_t indicesNumPerLoop, int64_t resUbSize,
                              int64_t paramsDataSize, int64_t blockNum);
bool BlockAlignForIndicesTiling(GatherV2TilingParams* params, int64_t indicesNumPerLoop, int64_t resUbSize,
                                int64_t paramsDataSize);
bool ParamsPreTiling(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t halfUbSize,
                     int64_t halfRemainUbSize, int64_t paramsTotalCeil, int64_t paramsRowCeil);
bool ParamsSmall32B(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t paramsTotalCeil,
                    int64_t indicesNumPerLoop, int64_t halfRemainUbSize, int64_t resUbSize, int64_t blockNum);
bool ParamsGreater32B(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t halfUbParamsElem,
                      int64_t halfRemainUbSize, int64_t halfUbSize, int64_t paramsTotalCeil, int64_t paramsRowCeil);
bool ParamsIndicesTiling(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t halfUbSize,
                         int64_t halfRemainUbSize, int64_t halfUbParamsElem, int64_t paramsTotalCeil,
                         int64_t paramsRowCeil);
int64_t GetPartShapeSize(const gert::Shape& shape, size_t begin, size_t end);
void CalcTilingWithoutBatchDims(const gert::TilingContext* context, GatherV2TilingParams* params, int64_t axis,
                                int64_t paramsDims);
bool TilingForNano(const gert::TilingContext* context, const GatherV2CompileInfo* compileInfo,
                   GatherV2TilingParams* params, int64_t axis, int64_t paramsDims);
bool TilingWithoutBatchDims(const gert::TilingContext* context, const GatherV2CompileInfo* compileInfo,
                            GatherV2TilingParams* params, int64_t axis, int64_t paramsDims);
bool LargeRowProcess(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t halfUbParamsElem,
                     int64_t halfSizeUb);
bool CalcCacheIndices(GatherV2TilingParams* params, int64_t indicesNumPerLoop, int64_t resUbSize,
                      int64_t paramsDataSize, int64_t tilingMode);
bool CalcWithBatchDims(GatherV2TilingParams* params, int64_t indicesNumPerLoop, int64_t resUbSize,
                       int64_t paramsDataSize);
bool IndicesCachedProcess(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t availUbSize,
                          int64_t modeWithCache, int64_t modeWithoutCache, int64_t modeWithoutCacheCeil);
bool SmallRowProcess(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t modeWithCache,
                     int64_t modeWithoutCache, int64_t availUbSize, int64_t halfSizeUb);
void ParasPreProcess(GatherV2TilingParams* params, const gert::TilingContext* context, int64_t axis, int64_t batchDims,
                     int64_t& indicesBatch);
bool WithBatchDimsSmall(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo,
                        int64_t halfRemainParamsElem, int64_t halfSizeUb, int64_t paramsTotalCeil,
                        int64_t paramsRowCeil);
bool WithBatchDimsSmallCeil(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t halfSizeUb,
                            int64_t halfRemainSizeUb, int64_t halfRemainParamsElem, int64_t paramsTotalCeil,
                            int64_t paramsRowCeil);
bool WithBatchDimsBig(GatherV2TilingParams* params, const GatherV2CompileInfo* compileInfo, int64_t paramsRowCeil,
                      int64_t halfSizeUb, int64_t halfUbParamsElem, int64_t paramsTotalCeil,
                      int64_t halfRemainParamsElem);
bool TilingWithBatchDims(gert::TilingContext* context, GatherV2TilingParams* params,
                         const GatherV2CompileInfo* compileInfo, int64_t axis, int64_t batchDims);
} // namespace optiling

namespace {
gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (auto d : dims) {
        shape.MutableOriginShape().AppendDim(d);
        shape.MutableStorageShape().AppendDim(d);
    }
    return shape;
}

struct GatherContext {
    std::vector<gert::StorageShape> shapes;
    fe::PlatFormInfos platform;
    std::unique_ptr<gert::KernelRunContextHolder> holder;
    gert::TilingContext* context = nullptr;
};

GatherContext MakeContext(const std::vector<int64_t>& xDims, const std::vector<int64_t>& idxDims,
                          optiling::GatherV2CompileInfo& compileInfo)
{
    GatherContext out;
    out.platform.Init();
    out.shapes = {MakeShape(xDims), MakeShape(idxDims), MakeShape({1}), MakeShape({1})};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("GatherV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&out.shapes[0], &out.shapes[1], &out.shapes[2]})
                      .OutputShapes({&out.shapes[3]})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&out.platform))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    out.holder = std::make_unique<gert::KernelRunContextHolder>(std::move(holder));
    out.context = out.holder->GetContext<gert::TilingContext>();
    return out;
}
} // namespace

TEST(GatherV2Arch35ExtraTiling, sweep_without_batch_dims)
{
    for (int64_t dataSize : {1, 2, 4, 8}) {
        for (int64_t ubSize : {196608, 131072, 32768, 8192, 4096, 2048}) {
            for (int64_t coreNum : {64, 8, 1}) {
                for (int64_t socVersion : {0, 1}) {
                    optiling::GatherV2CompileInfo compileInfo{};
                    compileInfo.ub_size = ubSize;
                    compileInfo.block_size = 32;
                    compileInfo.core_num = coreNum;
                    compileInfo.params_dsize = dataSize;
                    compileInfo.indices_dsize = (dataSize == 1) ? 4 : 8;
                    compileInfo.socVersion = socVersion;
                    compileInfo.impl_mode = 0;
                    for (int64_t xdim : {1, 2}) {
                        auto gatherContext = MakeContext({4, 8, 2}, {3, 2}, compileInfo);
                        for (int64_t axis = 0; axis < xdim; ++axis) {
                            optiling::GatherV2TilingParams params{};
                            optiling::TilingWithoutBatchDims(gatherContext.context, &compileInfo, &params, axis, xdim);
                            optiling::GatherV2TilingParams nano{};
                            optiling::TilingForNano(gatherContext.context, &compileInfo, &nano, axis, xdim);
                        }
                    }
                }
            }
        }
    }
}

TEST(GatherV2Arch35ExtraTiling, sweep_with_batch_dims)
{
    for (int64_t dataSize : {1, 2, 4}) {
        for (int64_t ubSize : {196608, 65536, 16384, 4096}) {
            for (int64_t coreNum : {64, 8, 1}) {
                optiling::GatherV2CompileInfo compileInfo{};
                compileInfo.ub_size = ubSize;
                compileInfo.block_size = 32;
                compileInfo.core_num = coreNum;
                compileInfo.params_dsize = dataSize;
                compileInfo.indices_dsize = 4;
                compileInfo.socVersion = 0;
                compileInfo.impl_mode = 0;
                for (int64_t axis = 1; axis <= 2; ++axis) {
                    for (int64_t batch = 1; batch <= axis; ++batch) {
                        auto gatherContext = MakeContext({4, 8, 2, 4}, {4, 3, 2}, compileInfo);
                        optiling::GatherV2TilingParams params{};
                        optiling::TilingWithBatchDims(gatherContext.context, &params, &compileInfo, axis, batch);
                    }
                }
            }
        }
    }
}

TEST(GatherV2Arch35ExtraTiling, direct_helper_paths)
{
    optiling::GatherV2CompileInfo compileInfo{};
    compileInfo.ub_size = 196608;
    compileInfo.block_size = 32;
    compileInfo.core_num = 64;
    compileInfo.params_dsize = 4;
    compileInfo.indices_dsize = 4;
    compileInfo.socVersion = 1;
    compileInfo.impl_mode = 1;

    auto gatherContext = MakeContext({4, 8, 2, 4}, {4, 3, 2}, compileInfo);
    int64_t axis = -2;
    int64_t batch = -1;
    optiling::CheckAndUpdateAxisAndBatchdims(gatherContext.context, axis, batch, 4, 3);
    axis = 0;
    batch = 2;
    optiling::CheckAndUpdateAxisAndBatchdims(gatherContext.context, axis, batch, 4, 3);
    batch = 5;
    optiling::CheckAndUpdateAxisAndBatchdims(gatherContext.context, axis, batch, 2, 2);
    axis = 5;
    optiling::CheckAndUpdateAxisAndBatchdims(gatherContext.context, axis, batch, 2, 2);

    gert::Shape shape = {4, 8, 2, 4};
    EXPECT_EQ(optiling::GetPartShapeSize(shape, 0, 2), 32);
    EXPECT_EQ(optiling::GetPartShapeSize(shape, 2, 4), 8);

    optiling::GatherV2TilingParams params{};
    params.params_total = 1024;
    params.params_row = 8;
    params.params_pre = 4;
    params.params_axis = 8;
    params.indices_num = 20000;
    params.indices_row = 8;
    params.params_batch = 4;
    params.indices_num_each_core = 16;
    optiling::CalcTilingWithoutBatchDims(gatherContext.context, &params, 0, 4);
    optiling::ParasPreProcess(&params, gatherContext.context, 1, 1, batch);
    (void)(optiling::ProcessDirectGatherTmpl(&params, &compileInfo, 65536));
    (void)(optiling::DoCacheModeAlignCheck(0, &params, &compileInfo));
    (void)(optiling::DoCacheModeTilingAlign(0, &params, &compileInfo));
    (void)(optiling::DoCacheModeNotAlignCheck(0, params.params_row * compileInfo.params_dsize, &params, &compileInfo));
    (void)(optiling::DoCacheModeTilingNotAlian(0, &params, &compileInfo));
    (void)(optiling::DoCpuPreprocessCheck(0, params.params_row * compileInfo.params_dsize, 6, &params, &compileInfo));
    (void)(optiling::DoCacheModeTilingwithCpuPreprocess(0, &params, &compileInfo));

    optiling::GatherV2TilingParams local{};
    local.params_total = 4096;
    local.params_row = 8;
    local.params_pre = 2;
    local.params_axis = 8;
    local.indices_num = 4096;
    local.indices_row = 8;
    local.params_batch = 2;
    local.indices_num_each_core = 8;
    optiling::BlockAlignForParamsTiling(&local, 8, 32768, static_cast<int64_t>(compileInfo.params_dsize));
    optiling::BlockLessForIndicesTiling(&local, 8, 32768, static_cast<int64_t>(compileInfo.params_dsize), 8);
    optiling::BlockLessForParamsTiling(&local, 8, 32768, static_cast<int64_t>(compileInfo.params_dsize), 8);
    optiling::BlockAlignForIndicesTiling(&local, 8, 32768, static_cast<int64_t>(compileInfo.params_dsize));
    optiling::ParamsPreTiling(&local, &compileInfo, 65536, 32768, 4096, 8);
    optiling::ParamsSmall32B(&local, &compileInfo, 4096, 8, 32768, 32768, 8);
    optiling::ParamsGreater32B(&local, &compileInfo, 16, 32768, 65536, 4096, 8);
    optiling::ParamsIndicesTiling(&local, &compileInfo, 65536, 32768, 16384, 4096, 8);
    optiling::LargeRowProcess(&local, &compileInfo, 16, 65536);
    optiling::CalcCacheIndices(&local, 8, 32768, static_cast<int64_t>(compileInfo.params_dsize), 40);
    optiling::CalcWithBatchDims(&local, 8, 32768, static_cast<int64_t>(compileInfo.params_dsize));
    optiling::IndicesCachedProcess(&local, &compileInfo, 32768, 20, 21, 22);
    optiling::SmallRowProcess(&local, &compileInfo, 40, 41, 32768, 65536);
    optiling::WithBatchDimsSmall(&local, &compileInfo, 4, 32768, 4096, 8);
    optiling::WithBatchDimsSmallCeil(&local, &compileInfo, 32768, 16384, 4, 4096, 8);
    optiling::WithBatchDimsBig(&local, &compileInfo, 8, 32768, 16, 4096, 4);
}

TEST(GatherV2Arch35ExtraTiling, targeted_helper_branches)
{
    optiling::GatherV2CompileInfo compileInfo{};
    compileInfo.ub_size = 196608;
    compileInfo.block_size = 32;
    compileInfo.l1_size = 0;
    compileInfo.core_num = 64;
    compileInfo.params_dsize = 4;
    compileInfo.indices_dsize = 4;
    compileInfo.socVersion = 0;
    compileInfo.impl_mode = 1;
    compileInfo.is_preprocessed = false;

    auto gatherContext = MakeContext({16384, 8}, {20000}, compileInfo);

    optiling::GatherV2TilingParams paramsForAlign{};
    paramsForAlign.params_total = 8192;
    paramsForAlign.params_row = 8;
    paramsForAlign.params_pre = 4;
    paramsForAlign.params_axis = 8;
    paramsForAlign.indices_num = 20000;
    paramsForAlign.indices_row = 8;
    paramsForAlign.params_batch = 1;
    paramsForAlign.indices_row_num_last = 0;
    paramsForAlign.indices_num_each_core = 16;
    paramsForAlign.need_core_num = 64;
    optiling::DoCacheModeAlignCheck(0, &paramsForAlign, &compileInfo);
    optiling::DoCacheModeTilingAlign(0, &paramsForAlign, &compileInfo);

    optiling::GatherV2TilingParams paramsNotAlign{};
    paramsNotAlign.params_row = 3;
    paramsNotAlign.params_pre = 4;
    paramsNotAlign.params_axis = 8;
    paramsNotAlign.params_total = 4096;
    paramsNotAlign.indices_num = 20000;
    paramsNotAlign.indices_row = 8;
    paramsNotAlign.params_batch = 1;
    optiling::DoCacheModeNotAlignCheck(0, paramsNotAlign.params_row * compileInfo.params_dsize, &paramsNotAlign,
                                       &compileInfo);
    optiling::DoCacheModeTilingNotAlian(0, &paramsNotAlign, &compileInfo);

    optiling::GatherV2TilingParams paramsCpuPreprocess{};
    paramsCpuPreprocess.params_row = 12;
    paramsCpuPreprocess.indices_num = 20000;
    paramsCpuPreprocess.params_total = 4096;
    compileInfo.socVersion = 1;
    optiling::DoCacheModeTilingwithCpuPreprocess(0, &paramsCpuPreprocess, &compileInfo);
    compileInfo.socVersion = 0;
    optiling::DoCacheModeTilingwithCpuPreprocess(0, &paramsCpuPreprocess, &compileInfo);

    optiling::GatherV2TilingParams paramsWithoutBatchDims{};
    paramsWithoutBatchDims.params_row = 8;
    paramsWithoutBatchDims.params_pre = 4;
    paramsWithoutBatchDims.params_axis = 8;
    paramsWithoutBatchDims.params_total = 131072;
    paramsWithoutBatchDims.indices_num = 1000;
    paramsWithoutBatchDims.indices_row = 8;
    paramsWithoutBatchDims.params_batch = 4;
    compileInfo.socVersion = 1;
    optiling::TilingWithoutBatchDims(gatherContext.context, &compileInfo, &paramsWithoutBatchDims, 0, 2);
    compileInfo.socVersion = 0;
    compileInfo.impl_mode = 0;
    optiling::TilingWithoutBatchDims(gatherContext.context, &compileInfo, &paramsWithoutBatchDims, 0, 2);

    optiling::GatherV2TilingParams paramsDirectGather{};
    paramsDirectGather.params_row = 1;
    paramsDirectGather.params_pre = 2;
    paramsDirectGather.params_axis = 4;
    paramsDirectGather.indices_num = 100;
    paramsDirectGather.indices_row = 4;
    paramsDirectGather.params_batch = 2;
    paramsDirectGather.indices_num_each_core = 1;
    optiling::ProcessDirectGatherTmpl(&paramsDirectGather, &compileInfo, 194560);

    optiling::GatherV2TilingParams paramsBlockLess{};
    paramsBlockLess.params_row = 1;
    paramsBlockLess.params_pre = 2;
    paramsBlockLess.params_axis = 8;
    paramsBlockLess.params_total = 16;
    paramsBlockLess.indices_num = 100;
    paramsBlockLess.indices_row = 8;
    paramsBlockLess.params_batch = 1;
    paramsBlockLess.indices_num_each_core = 100;
    paramsBlockLess.indices_row_num_last = 9;
    optiling::BlockLessForIndicesTiling(&paramsBlockLess, 91, 36, 4, 8);
    optiling::BlockLessForParamsTiling(&paramsBlockLess, 91, 36, 4, 8);
    optiling::BlockAlignForParamsTiling(&paramsBlockLess, 3, 144, 4);
    optiling::BlockAlignForIndicesTiling(&paramsBlockLess, 3, 144, 4);
    optiling::ParamsPreTiling(&paramsBlockLess, &compileInfo, 65536, 32768, 4096, 8);
    optiling::ParamsSmall32B(&paramsBlockLess, &compileInfo, 4096, 8, 32768, 32768, 8);
    optiling::ParamsGreater32B(&paramsBlockLess, &compileInfo, 16, 32768, 65536, 4096, 8);
    optiling::ParamsIndicesTiling(&paramsBlockLess, &compileInfo, 65536, 32768, 16384, 4096, 8);

    optiling::GatherV2TilingParams paramsGreater32B{};
    paramsGreater32B.params_row = 8;
    paramsGreater32B.params_pre = 4;
    paramsGreater32B.params_axis = 8;
    paramsGreater32B.params_total = 4096;
    paramsGreater32B.indices_num = 4096;
    paramsGreater32B.indices_row = 8;
    paramsGreater32B.params_batch = 4;
    paramsGreater32B.indices_num_each_core = 10;
    paramsGreater32B.indices_row_num_last = 9;
    compileInfo.l1_size = 1024;
    optiling::ParamsGreater32B(&paramsGreater32B, &compileInfo, 16, 32768, 65536, 4096, 8);
    optiling::ParamsPreTiling(&paramsGreater32B, &compileInfo, 65536, 32768, 4096, 8);
    compileInfo.l1_size = 0;
    optiling::ParamsPreTiling(&paramsGreater32B, &compileInfo, 65536, 32768, 1048576, 8);
    optiling::CalcCacheIndices(&paramsGreater32B, 8, 32768, 4, 38);
    optiling::CalcCacheIndices(&paramsGreater32B, 8, 32768, 4, 40);
    optiling::CalcWithBatchDims(&paramsGreater32B, 8, 32768, 4);
    optiling::IndicesCachedProcess(&paramsGreater32B, &compileInfo, 32768, 26, 27, 28);
    optiling::IndicesCachedProcess(&paramsGreater32B, &compileInfo, 32768, 20, 21, 22);
    optiling::SmallRowProcess(&paramsGreater32B, &compileInfo, 38, 39, 32768, 65536);
    optiling::WithBatchDimsSmall(&paramsGreater32B, &compileInfo, 16, 65536, 4096, 8);
    optiling::WithBatchDimsSmallCeil(&paramsGreater32B, &compileInfo, 65536, 32768, 16, 4096, 8);
    optiling::WithBatchDimsBig(&paramsGreater32B, &compileInfo, 128, 65536, 16, 4096, 16);
    optiling::LargeRowProcess(&paramsGreater32B, &compileInfo, 0, 65536);
}

TEST(GatherV2Arch35ExtraTiling, tiling_parse_paths)
{
    auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> socInfos = {
        {"core_type_list", "AICore"}, {"ai_core_cnt", "64"}, {"vector_core_cnt", "64"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "196608"}};
    platform.SetPlatformRes("SoCInfo", socInfos);
    platform.SetPlatformRes("AICoreSpec", aicoreSpec);
    platform.SetCoreNumByCoreType("AICore");
    optiling::GatherV2CompileInfo compileInfo{};
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("GatherV2")
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>("{}"), &platform})
                      .Outputs({&compileInfo})
                      .Build();
    auto* context = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(impl->tiling_parse(context), ge::GRAPH_SUCCESS);
}

TEST(GatherV2Arch35ExtraTiling, targeted_branches_2)
{
    optiling::GatherV2CompileInfo compileInfo{};
    compileInfo.ub_size = 196608;
    compileInfo.block_size = 32;
    compileInfo.l1_size = 1048576;
    compileInfo.core_num = 64;
    compileInfo.params_dsize = 4;
    compileInfo.indices_dsize = 4;
    compileInfo.socVersion = 0;
    compileInfo.impl_mode = 1;
    compileInfo.is_preprocessed = false;

    optiling::GatherV2TilingParams paramsAlign{};
    paramsAlign.params_total = 8192;
    paramsAlign.params_row = 8;
    paramsAlign.params_pre = 4;
    paramsAlign.params_axis = 8;
    paramsAlign.indices_num = 16384;
    paramsAlign.indices_row = 8;
    paramsAlign.params_batch = 1;
    paramsAlign.indices_row_num_last = 0;
    paramsAlign.indices_num_each_core = 16;
    paramsAlign.need_core_num = 64;
    optiling::DoCacheModeTilingAlign(0, &paramsAlign, &compileInfo);
    optiling::DoCacheModeNotAlignCheck(0, paramsAlign.params_row * 4, &paramsAlign, &compileInfo);

    optiling::GatherV2TilingParams paramsNotAlign{};
    paramsNotAlign.params_row = 3;
    paramsNotAlign.params_pre = 4;
    paramsNotAlign.params_axis = 8;
    paramsNotAlign.params_total = 4096;
    paramsNotAlign.indices_num = 16384;
    paramsNotAlign.indices_row = 8;
    paramsNotAlign.params_batch = 1;
    optiling::DoCacheModeTilingNotAlian(0, &paramsNotAlign, &compileInfo);

    for (int64_t idx : {100, 1000, 20000}) {
        optiling::GatherV2TilingParams paramsCpuPreprocess{};
        paramsCpuPreprocess.params_row = 8;
        paramsCpuPreprocess.params_pre = 4;
        paramsCpuPreprocess.params_axis = 8;
        paramsCpuPreprocess.params_total = 4096;
        paramsCpuPreprocess.indices_num = idx;
        paramsCpuPreprocess.indices_row = 8;
        paramsCpuPreprocess.params_batch = 1;
        compileInfo.socVersion = 1;
        optiling::DoCacheModeTilingwithCpuPreprocess(0, &paramsCpuPreprocess, &compileInfo);
        compileInfo.socVersion = 0;
    }
    {
        optiling::GatherV2TilingParams paramsCpuPreprocess{};
        paramsCpuPreprocess.params_row = 3;
        paramsCpuPreprocess.params_pre = 4;
        paramsCpuPreprocess.params_axis = 8;
        paramsCpuPreprocess.params_total = 4096;
        paramsCpuPreprocess.indices_num = 16384;
        paramsCpuPreprocess.indices_row = 8;
        paramsCpuPreprocess.params_batch = 1;
        compileInfo.socVersion = 1;
        optiling::DoCacheModeTilingwithCpuPreprocess(0, &paramsCpuPreprocess, &compileInfo);
        compileInfo.socVersion = 0;
    }

    optiling::GatherV2TilingParams paramsPreTiling{};
    paramsPreTiling.params_row = 3;
    paramsPreTiling.params_total = 2048;
    paramsPreTiling.indices_num = 20000;
    paramsPreTiling.indices_row = 8;
    paramsPreTiling.params_pre = 4;
    paramsPreTiling.params_axis = 8;
    paramsPreTiling.params_batch = 1;
    paramsPreTiling.indices_num_each_core = 16;
    paramsPreTiling.indices_row_num_last = 4;
    optiling::ParamsPreTiling(&paramsPreTiling, &compileInfo, 65536, 32768, 102400, 8);
    compileInfo.l1_size = 64;
    optiling::ParamsPreTiling(&paramsPreTiling, &compileInfo, 65536, 32768, 1048576, 8);
    optiling::ParamsSmall32B(&paramsPreTiling, &compileInfo, 1048576, 8, 32768, 32768, 8);
    compileInfo.l1_size = 1048576;
    optiling::ParamsSmall32B(&paramsPreTiling, &compileInfo, 2048, 8, 32768, 32768, 8);

    optiling::GatherV2TilingParams paramsGreater32B{};
    paramsGreater32B.params_row = 8;
    paramsGreater32B.params_total = 4096;
    paramsGreater32B.indices_num = 20000;
    paramsGreater32B.indices_row = 1;
    paramsGreater32B.params_pre = 4;
    paramsGreater32B.params_axis = 8;
    paramsGreater32B.params_batch = 1;
    paramsGreater32B.indices_num_each_core = 16;
    paramsGreater32B.indices_row_num_last = 4;
    optiling::ParamsGreater32B(&paramsGreater32B, &compileInfo, 16, 32768, 65536, 4096, 8);
    optiling::BlockAlignForParamsTiling(&paramsGreater32B, 0, 32768, 4);
}

TEST(GatherV2Arch35ExtraTiling, targeted_branches_3)
{
    optiling::GatherV2CompileInfo compileInfo{};
    compileInfo.ub_size = 196608;
    compileInfo.block_size = 32;
    compileInfo.l1_size = 1048576;
    compileInfo.core_num = 64;
    compileInfo.params_dsize = 4;
    compileInfo.indices_dsize = 4;
    compileInfo.socVersion = 0;
    compileInfo.impl_mode = 1;
    compileInfo.is_preprocessed = false;

    optiling::GatherV2TilingParams paramsCacheIndices{};
    paramsCacheIndices.params_row = 1;
    paramsCacheIndices.params_pre = 4;
    paramsCacheIndices.params_axis = 8;
    paramsCacheIndices.params_total = 4096;
    paramsCacheIndices.indices_num = 20000;
    paramsCacheIndices.indices_row = 9;
    paramsCacheIndices.params_batch = 4;
    paramsCacheIndices.indices_num_each_core = 100;
    paramsCacheIndices.indices_row_num_last = 19;
    paramsCacheIndices.need_core_num = 8;
    optiling::CalcCacheIndices(&paramsCacheIndices, 9, 36, 4, 0);
    paramsCacheIndices.indices_row_num_last = 19;
    optiling::CalcWithBatchDims(&paramsCacheIndices, 9, 36, 4);

    optiling::GatherV2TilingParams paramsIndicesCached{};
    paramsIndicesCached.params_row = 1;
    paramsIndicesCached.params_pre = 4;
    paramsIndicesCached.params_axis = 8;
    paramsIndicesCached.params_total = 64;
    paramsIndicesCached.indices_num = 100;
    paramsIndicesCached.indices_row = 4;
    paramsIndicesCached.params_batch = 4;
    paramsIndicesCached.indices_num_each_core = 4;
    paramsIndicesCached.indices_row_num_last = 2;
    paramsIndicesCached.need_core_num = 16;
    optiling::IndicesCachedProcess(&paramsIndicesCached, &compileInfo, 32768, 20, 21, 22);
    optiling::WithBatchDimsSmall(&paramsIndicesCached, &compileInfo, 16, 65536, 4096, 8);
    optiling::WithBatchDimsSmallCeil(&paramsIndicesCached, &compileInfo, 65536, 32768, 16, 4096, 8);
    optiling::WithBatchDimsBig(&paramsIndicesCached, &compileInfo, 8, 65536, 16, 4096, 16);

    auto gatherContext = MakeContext({4, 1}, {100}, compileInfo);
    optiling::GatherV2TilingParams paramsNoBatchDims{};
    optiling::TilingWithoutBatchDims(gatherContext.context, &compileInfo, &paramsNoBatchDims, 0, 2);
    compileInfo.socVersion = 1;
    optiling::TilingWithoutBatchDims(gatherContext.context, &compileInfo, &paramsNoBatchDims, 0, 2);
    compileInfo.socVersion = 0;
    compileInfo.is_preprocessed = true;
    auto gatherContext2 = MakeContext({8192, 8}, {16384}, compileInfo);
    optiling::TilingWithoutBatchDims(gatherContext2.context, &compileInfo, &paramsNoBatchDims, 0, 2);
    auto gatherContext3 = MakeContext({8192, 3}, {16384}, compileInfo);
    optiling::TilingWithoutBatchDims(gatherContext3.context, &compileInfo, &paramsNoBatchDims, 0, 2);
    auto gatherContext4 = MakeContext({16384, 8}, {1000}, compileInfo);
    optiling::TilingWithoutBatchDims(gatherContext4.context, &compileInfo, &paramsNoBatchDims, 1, 2);
    compileInfo.impl_mode = 0;
    optiling::TilingWithoutBatchDims(gatherContext4.context, &compileInfo, &paramsNoBatchDims, 0, 2);
}

TEST(GatherV2Arch35ExtraTiling, create_compile_info)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("GatherV2");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->compile_info_creator, nullptr);
    void* compileInfoRaw = impl->compile_info_creator();
    ASSERT_NE(compileInfoRaw, nullptr);
    impl->compile_info_deleter(compileInfoRaw);
}

TEST(GatherV2Arch35ExtraTiling, targeted_branches_4)
{
    optiling::GatherV2CompileInfo compileInfo{};
    compileInfo.ub_size = 196608;
    compileInfo.block_size = 32;
    compileInfo.l1_size = 1048576;
    compileInfo.core_num = 64;
    compileInfo.params_dsize = 4;
    compileInfo.indices_dsize = 4;
    compileInfo.socVersion = 0;
    compileInfo.impl_mode = 1;
    compileInfo.is_preprocessed = false;

    optiling::GatherV2TilingParams paramsForAlign{};
    paramsForAlign.params_row = 1;
    paramsForAlign.indices_num_each_core = 1;
    EXPECT_FALSE(optiling::BlockAlignForIndicesTiling(&paramsForAlign, 0, 36, 4));

    optiling::GatherV2TilingParams paramsLargeTotal{};
    paramsLargeTotal.params_row = 8;
    paramsLargeTotal.params_total = 1000000;
    paramsLargeTotal.params_pre = 1000;
    paramsLargeTotal.indices_num = 1000;
    paramsLargeTotal.indices_num_each_core = 1000;
    optiling::ParamsPreTiling(&paramsLargeTotal, &compileInfo, 65536, 32768, 100000, 8);

    optiling::GatherV2TilingParams paramsSmallTotal{};
    paramsSmallTotal.params_row = 1;
    paramsSmallTotal.params_total = 1000000;
    paramsSmallTotal.indices_num = 100;
    paramsSmallTotal.indices_num_each_core = 100;
    EXPECT_TRUE(optiling::ParamsSmall32B(&paramsSmallTotal, &compileInfo, 100000, 0, 32768, 32768, 8) == false);

    optiling::GatherV2TilingParams paramsGreater32B{};
    paramsGreater32B.params_row = 10;
    paramsGreater32B.params_total = 10000;
    paramsGreater32B.indices_num = 10;
    paramsGreater32B.indices_num_each_core = 10;
    optiling::ParamsGreater32B(&paramsGreater32B, &compileInfo, 4, 32768, 12, 10000, 10);
    EXPECT_TRUE(paramsGreater32B.tiling_mode == 5);

    optiling::GatherV2TilingParams paramsIndicesCheck{};
    paramsIndicesCheck.params_row = 1;
    paramsIndicesCheck.indices_num = 100;
    paramsIndicesCheck.params_pre = 1000;
    EXPECT_FALSE(optiling::ParamsIndicesTiling(&paramsIndicesCheck, &compileInfo, 0, 0, 4, 100, 8));

    optiling::GatherV2TilingParams paramsLargeRow{};
    paramsLargeRow.params_row = 10;
    paramsLargeRow.indices_row = 21;
    paramsLargeRow.indices_num_each_core = 21;
    paramsLargeRow.params_batch_each_core = 100;
    optiling::LargeRowProcess(&paramsLargeRow, &compileInfo, 4, 16);
    EXPECT_TRUE(paramsLargeRow.tiling_mode == 37);
    paramsLargeRow.params_batch_each_core = 2;
    optiling::LargeRowProcess(&paramsLargeRow, &compileInfo, 4, 100);
    EXPECT_TRUE(paramsLargeRow.tiling_mode == 36);

    optiling::GatherV2TilingParams paramsWithBatchDims{};
    paramsWithBatchDims.params_row = 1;
    paramsWithBatchDims.indices_row = 10;
    paramsWithBatchDims.indices_num_each_core = 10;
    paramsWithBatchDims.params_batch_each_core = 100;
    EXPECT_FALSE(optiling::CalcWithBatchDims(&paramsWithBatchDims, 0, 36, 4));
    optiling::GatherV2TilingParams paramsWithBatchDimsSmall{};
    paramsWithBatchDimsSmall.params_row = 1;
    paramsWithBatchDimsSmall.indices_row = 4;
    paramsWithBatchDimsSmall.indices_num_each_core = 4;
    optiling::CalcWithBatchDims(&paramsWithBatchDimsSmall, 3, 32, 4);
    optiling::GatherV2TilingParams paramsWithBatchDimsLarge{};
    paramsWithBatchDimsLarge.params_row = 1;
    paramsWithBatchDimsLarge.indices_row = 19;
    paramsWithBatchDimsLarge.indices_num_each_core = 19;
    optiling::CalcWithBatchDims(&paramsWithBatchDimsLarge, 10, 32, 4);

    optiling::GatherV2TilingParams paramsCachedOne{};
    paramsCachedOne.params_row = 1;
    paramsCachedOne.indices_row = 8;
    paramsCachedOne.indices_num_each_core = 8;
    paramsCachedOne.params_batch_each_core = 100;
    optiling::IndicesCachedProcess(&paramsCachedOne, &compileInfo, 64, 20, 21, 22);
    optiling::GatherV2TilingParams paramsCachedTwo{};
    paramsCachedTwo.params_row = 1;
    paramsCachedTwo.indices_row = 20;
    paramsCachedTwo.indices_num_each_core = 20;
    paramsCachedTwo.params_batch_each_core = 100;
    optiling::IndicesCachedProcess(&paramsCachedTwo, &compileInfo, 64, 20, 21, 22);

    optiling::GatherV2TilingParams paramsWithBatchDimsSingle{};
    paramsWithBatchDimsSingle.params_row = 1;
    paramsWithBatchDimsSingle.indices_row = 1;
    paramsWithBatchDimsSingle.indices_num_each_core = 100;
    paramsWithBatchDimsSingle.params_pre = 1000;
    paramsWithBatchDimsSingle.params_batch = 1;
    paramsWithBatchDimsSingle.params_axis = 1;
    paramsWithBatchDimsSingle.params_batch_each_core = 1;
    optiling::WithBatchDimsSmall(&paramsWithBatchDimsSingle, &compileInfo, 16, 65536, 4096, 8);

    auto scalarContext = MakeContext({}, {2}, compileInfo);
    int64_t axis = 0;
    int64_t batch = 0;
    optiling::CheckAndUpdateAxisAndBatchdims(scalarContext.context, axis, batch, 1, 1);

    auto preContext = MakeContext({4, 8}, {2}, compileInfo);
    optiling::GatherV2TilingParams pre{};
    int64_t indicesBatch = 1;
    optiling::ParasPreProcess(&pre, preContext.context, 1, 0, indicesBatch);

    compileInfo.ub_size = 1048576;
    compileInfo.is_preprocessed = true;
    auto bigContext = MakeContext({8192, 3}, {16384}, compileInfo);
    optiling::GatherV2TilingParams paramsTiling{};
    EXPECT_TRUE(optiling::TilingWithoutBatchDims(bigContext.context, &compileInfo, &paramsTiling, 0, 2));

    compileInfo.ub_size = 8192;
    auto nanoContext = MakeContext({1, 1540}, {10}, compileInfo);
    optiling::GatherV2TilingParams nano{};
    EXPECT_TRUE(optiling::TilingForNano(nanoContext.context, &compileInfo, &nano, 0, 2));

    compileInfo.ub_size = 104448;
    compileInfo.params_dsize = 1;
    compileInfo.is_preprocessed = false;
    auto tinyContext = MakeContext({1, 1}, {10}, compileInfo);
    optiling::GatherV2TilingParams paramsTinyTiling{};
    EXPECT_FALSE(optiling::TilingWithoutBatchDims(tinyContext.context, &compileInfo, &paramsTinyTiling, 0, 2));
}

TEST(GatherV2Arch35ExtraTiling, old_tiling_helper_paths)
{
    optiling::GatherV2CompileInfo compileInfo{};
    compileInfo.ub_size = 196608;
    compileInfo.block_size = 32;
    compileInfo.l1_size = 1048576;
    compileInfo.core_num = 48;
    compileInfo.params_dsize = 4;
    compileInfo.indices_dsize = 4;
    compileInfo.socVersion = 0;
    compileInfo.impl_mode = 0;
    auto gatherContext = MakeContext({4, 8, 2}, {3, 2}, compileInfo);
    optiling::Gatherv2TilingBase tilingBase(gatherContext.context);

    tilingBase.aivNum_ = 48;
    tilingBase.ubSize_ = 196608;
    tilingBase.ubBlockSize_ = 32;
    tilingBase.vRegSize_ = 256;
    tilingBase.xDtype_ = ge::DT_INT8;
    tilingBase.indicesDtype_ = ge::DT_INT32;
    tilingBase.indicesDtypeSize_ = 4;
    tilingBase.innerSize_ = 4;
    tilingBase.axis_ = 0;
    tilingBase.batchSize_ = 1;
    tilingBase.outerSize_ = 4;
    tilingBase.gatherSize_ = 16;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.isAscend96_ = false;
    tilingBase.batchDims_ = 0;
    tilingBase.supportOutOfBoundIndex_ = false;
    tilingBase.negativeIndexSupport_ = false;
    tilingBase.tilingMode_ = 0;

    tilingBase.XDtypeImprove();

    tilingBase.xShape_ = gert::Shape();
    tilingBase.xShape_.AppendDim(4);
    tilingBase.xShape_.AppendDim(8);
    tilingBase.xShape_.AppendDim(2);
    tilingBase.outerSize_ = 1000000;
    tilingBase.gatherSize_ = 1000000;
    tilingBase.CalcEmptyCoreElement();

    tilingBase.isAscend96_ = true;
    tilingBase.improveDtypeSizeB16_ = 16;
    tilingBase.innerSizeB16_ = 8;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.innerSize_ = 32;
    tilingBase.batchSize_ = 1;
    tilingBase.outerSize_ = 4;
    tilingBase.gatherSize_ = 16;
    tilingBase.ySize_ = 100000;
    tilingBase.threadNum_ = 128;
    tilingBase.CalcCoreElement();
    tilingBase.isAscend96_ = false;
    tilingBase.ySize_ = 1000;
    tilingBase.threadNum_ = 2048;
    tilingBase.CalcCoreElement();
    tilingBase.ySize_ = 100;
    tilingBase.threadNum_ = 2048;
    tilingBase.CalcCoreElement();

    tilingBase.improveDtypeSize_ = 4;
    tilingBase.innerSize_ = 32;
    tilingBase.outerSize_ = 4;
    tilingBase.gatherSize_ = 64;
    tilingBase.CalFullLoadTiling();
    tilingBase.gatherSize_ = 4096;
    tilingBase.CalFullLoadTiling();

    tilingBase.batchSize_ = 1;
    tilingBase.outerSize_ = 4;
    tilingBase.gatherSize_ = 64;
    tilingBase.CalcSimdTiling();
    tilingBase.gatherSize_ = 8;
    tilingBase.CalcSimdTiling();

    tilingBase.improveDtypeSize_ = 4;
    tilingBase.indicesDtypeSize_ = 4;
    tilingBase.innerSize_ = 64;
    tilingBase.gatherSize_ = 64;
    tilingBase.aivNum_ = 48;
    tilingBase.ubSize_ = 196608;
    tilingBase.SimdTwoDimTiling();
    tilingBase.gatherSize_ = 8;
    tilingBase.SimdTwoDimTiling();

    tilingBase.innerSize_ = 64;
    tilingBase.gatherSize_ = 64;
    tilingBase.indicesDtypeSize_ = 4;
    tilingBase.isCastIndices_ = 0;
    tilingBase.ubSize_ = 196608;
    tilingBase.SimdTwoDimDmaTiling();
    tilingBase.ubSize_ = 10000;
    tilingBase.gatherSize_ = 200;
    tilingBase.SimdTwoDimDmaTiling();
    tilingBase.ubSize_ = 196608;
    tilingBase.gatherSize_ = 32;
    tilingBase.isCastIndices_ = 1;
    tilingBase.SimdTwoDimDmaTiling();

    tilingBase.isAscend96_ = true;
    tilingBase.improveDtypeSizeB16_ = 16;
    tilingBase.innerSizeB16_ = 8;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.innerSize_ = 32;
    tilingBase.batchSize_ = 1;
    tilingBase.outerSize_ = 4;
    tilingBase.gatherSize_ = 16;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.aivNum_ = 48;
    tilingBase.ySize_ = 100000;
    tilingBase.SimtTwoDimTiling();
    tilingBase.isAscend96_ = false;
    tilingBase.ySize_ = 100;
    tilingBase.SimtTwoDimTiling();

    tilingBase.aivNum_ = 48;
    tilingBase.ubSize_ = 196608;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.indicesDtypeSize_ = 4;
    tilingBase.indicesDtype_ = ge::DT_INT32;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.gatherSize_ = 128;
    tilingBase.outerSize_ = 4;
    tilingBase.LastGatherTiling();
    tilingBase.outerSize_ = 100;
    tilingBase.gatherSize_ = 64;
    tilingBase.LastGatherTiling();
    tilingBase.outerSize_ = 4;
    tilingBase.gatherSize_ = 64;
    tilingBase.LastGatherTiling();
    tilingBase.outerSize_ = 4;
    tilingBase.gatherSize_ = 128;
    tilingBase.LastGatherTiling();

    tilingBase.innerSize_ = 32;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.outerSize_ = 4;
    tilingBase.gatherSize_ = 128;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.indicesDtype_ = ge::DT_INT32;
    tilingBase.aivNum_ = 48;
    tilingBase.ubSize_ = 196608;
    tilingBase.GaAllLoadTiling();
    tilingBase.outerSize_ = 1000;
    tilingBase.GaAllLoadTiling();

    tilingBase.outerSize_ = 100000;
    tilingBase.ubSize_ = 196608;
    tilingBase.innerSize_ = 32;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.gatherSize_ = 128;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.indicesDtype_ = ge::DT_INT32;
    tilingBase.aivNum_ = 48;
    tilingBase.GaAllLoadTiling();

    tilingBase.ubSize_ = 35000;
    tilingBase.vRegSize_ = 256;
    tilingBase.ubBlockSize_ = 32;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.indicesDtypeSize_ = 4;
    tilingBase.gatherDimSize_ = 8;
    int32_t inUbSize = 0;
    int32_t indicesUbSize = 0;
    int32_t outUbSize = 0;
    int32_t castUbSize = 0;
    int32_t inputNum = 0;
    int32_t indicesNum = 0;
    int32_t ubCols = 0;
    int32_t ubRows = 0;
    tilingBase.LastGatherUbTiling(inUbSize, indicesUbSize, outUbSize, castUbSize, inputNum, indicesNum, ubCols, ubRows,
                                  10, 500);
    tilingBase.ubSize_ = 8192;
    tilingBase.LastGatherUbTiling(inUbSize, indicesUbSize, outUbSize, castUbSize, inputNum, indicesNum, ubCols, ubRows,
                                  10, 64);
    tilingBase.ubSize_ = 196608;
    tilingBase.LastGatherUbTiling(inUbSize, indicesUbSize, outUbSize, castUbSize, inputNum, indicesNum, ubCols, ubRows,
                                  10, 128);

    tilingBase.isAscend96_ = false;
    tilingBase.batchSize_ = 1;
    tilingBase.outerSize_ = 1;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.innerSize_ = 32;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.gatherSize_ = 128;
    tilingBase.ySize_ = 4096;
    tilingBase.inputBatchDims_ = 0;
    (void)tilingBase.IsAfterGdimFullLoad();
    (void)tilingBase.IsGaAllLoad();
    tilingBase.gatherDimSize_ = 30000;
    tilingBase.innerSize_ = 1;
    tilingBase.gatherSize_ = 60000;
    (void)tilingBase.IsLastGatherAndFullLoad();
    tilingBase.isAscend96_ = true;
    tilingBase.innerSize_ = 200;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.gatherDimSize_ = 40000000;
    tilingBase.indicesDtype_ = ge::DT_INT32;
    tilingBase.ubSize_ = 196608;
    (void)tilingBase.IsSimdTwoDimDma();

    tilingBase.tilingMode_ = 8;
    tilingBase.isCastIndices_ = 0;
    tilingBase.negativeIndexSupport_ = false;
    (void)tilingBase.GetTilingKey();
    tilingBase.isCastIndices_ = 1;
    tilingBase.negativeIndexSupport_ = true;
    (void)tilingBase.GetTilingKey();
    tilingBase.tilingMode_ = 2;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.negativeIndexSupport_ = true;
    (void)tilingBase.GetTilingKey();
    tilingBase.tilingMode_ = 6;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.innerSize_ = 32;
    tilingBase.ySize_ = 3000000000LL;
    (void)tilingBase.GetTilingKey();
    tilingBase.tilingMode_ = 4;
    tilingBase.batchSize_ = 1;
    tilingBase.outerSize_ = 1;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.innerSize_ = 32;
    tilingBase.ySize_ = 2048;
    tilingBase.improveDtypeSize_ = 16;
    (void)tilingBase.GetTilingKey();
    tilingBase.improveDtypeSize_ = 8;
    (void)tilingBase.GetTilingKey();
    tilingBase.improveDtypeSize_ = 4;
    (void)tilingBase.GetTilingKey();
    tilingBase.improveDtypeSize_ = 2;
    tilingBase.ySize_ = 3000000000LL;
    (void)tilingBase.GetTilingKey();

    (void)tilingBase.IsSimtTwoDim();
    tilingBase.tilingMode_ = 0;
    tilingBase.improveDtypeSize_ = 4;
    tilingBase.batchSize_ = 1;
    tilingBase.outerSize_ = 1;
    tilingBase.gatherDimSize_ = 8;
    tilingBase.innerSize_ = 32;
    tilingBase.ySize_ = 3000000000LL;
    (void)tilingBase.GetTilingKey();

    tilingBase.tilingMode_ = 2;
    tilingBase.DumpTilingInfo();
    tilingBase.tilingMode_ = 1;
    tilingBase.DumpTilingInfo();
}
