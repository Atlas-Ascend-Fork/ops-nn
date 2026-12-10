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
 * \file test_fused_linear_cross_entropy_loss_grad_arch35_tiling.cpp
 * \brief Ascend 950 (arch35) host tiling unit test.
 *
 * Covers: TPL TilingKey encoding (KEY = mode*4 + inDtype*2 + idxDtype);
 * mainline tiling (GEMM grids, multi-core shrink invariants, vector layout,
 * workspace sizing); BT=0 / H=0 short-circuits; the full dtype/mode matrix
 * (8 combos); memSave logitsRecompute/stripe/wave tiling; and the runtime soc-dispatch
 * stub in the root tiling entry (NpuArch=3510 -> arch35, otherwise ascend910b/ascend910_93).
 *
 * Only compiled for the ascend950 UT build (target_dir=arch35).
 * Lifetime note: TilingContext holds raw pointers into FlcegTilingEnv, so all
 * objects must outlive the test scope (never build them on a helper's stack).
 */

#include <algorithm>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "array_ops.h"
#include "kernel_run_context_facker.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
// arch35 tiling entry + TPL declarations
#include "../../../op_host/op_tiling/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.h"

using namespace std;
using namespace ge;

namespace {

// 950PR platform mock (GetCoreNumAic/Aiv = 32/64, MatmulApiTiling available)
const string FLCEG_COMPILE_INFO_950 = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "0",
                      "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": true,
                      "intrinsic_fix_pipe_l0c2out_f322bf16": true,
                      "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": true,
                      "Intrinsic_fix_pipe_pre_conv_cast": true,
                      "Intrinsic_data_move_l12bt": true,
                      "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144, "CORE_NUM": 32,
                      "cube_core_cnt": 32, "vector_core_cnt": 64, "core_type_list": "CubeCore,VectorCore"}
                      })";

constexpr uint32_t FLCEG_EXPECTED_AIC = 32;                         // Mocked core count (GetCoreNumAic)
constexpr uint32_t FLCEG_EXPECTED_AIV = 64;                         // GetCoreNumAiv
constexpr uint64_t FLCEG_SYS_WORKSPACE = 16ULL * 1024ULL * 1024ULL; // RESERVED_WORKSPACE(3510)
constexpr uint64_t
    FLCEG_FALLBACK_HIGH_PERF_KEY = 100UL; // ascend910b/ascend910_93 high-perf tiling key (fallback anchor)

// TPL dimension values (must match flceg_tiling_key.h)
constexpr uint64_t FLCEG_MODE_HIGH_PERF_V = 0;
constexpr uint64_t FLCEG_MODE_MEM_SAVE_V = 1;
constexpr uint64_t FLCEG_T_IN_FP16_V = 0;
constexpr uint64_t FLCEG_T_IN_BF16_V = 1;
constexpr uint64_t FLCEG_T_IDX_INT64_V = 0;
constexpr uint64_t FLCEG_T_IDX_INT32_V = 1;

// Shared max_tiling_data_size budget (2048B) - compile-time hard constraint
static_assert(sizeof(FusedLinearCrossEntropyLossGradTilingData) <= 2048,
              "FusedLinearCrossEntropyLossGradTilingData exceeds shared max_tiling_data_size budget");

inline uint32_t CeilDiv(uint64_t a, uint64_t b) { return static_cast<uint32_t>((a + b - 1) / b); }

inline uint64_t AlignUp(uint64_t a, uint64_t align) { return (a + align - 1) / align * align; }

struct FlcegTilingCase {
    bool memSave; // true: softmaxOptional absent (memSave); false: present
    std::initializer_list<int64_t> grad;
    std::initializer_list<int64_t> input;
    std::initializer_list<int64_t> weight;
    std::initializer_list<int64_t> targetMask;
    std::initializer_list<int64_t> maskedTarget;
    std::initializer_list<int64_t> logitsMax; // memSave input
    std::initializer_list<int64_t> sumExp;    // memSave input
    std::initializer_list<int64_t> softmax;
    std::initializer_list<int64_t> inputGradOut;
    std::initializer_list<int64_t> weightGradOut;
    ge::DataType dtypeInput; // input/weight dtype
    ge::DataType dtypeIdx;   // maskedTarget dtype
    ge::DataType dtypeMask;  // targetMask dtype
    ge::graphStatus expectStatus;
};

// All faker resources owned by the test scope (host of TilingContext's internal pointers)
struct FlcegTilingEnv {
    static constexpr size_t N_INPUT = 8;
    static constexpr size_t N_OUTPUT = 2;
    static constexpr size_t IDX_GRAD = 0;
    static constexpr size_t IDX_INPUT = 1;
    static constexpr size_t IDX_WEIGHT = 2;
    static constexpr size_t IDX_MASK = 3;
    static constexpr size_t IDX_TARGET = 4;
    static constexpr size_t IDX_LMAX = 5;
    static constexpr size_t IDX_SUM = 6;
    static constexpr size_t IDX_SOFTMAX = 7;

    fe::PlatFormInfos platform;
    gert::StorageShape in[N_INPUT];
    gert::StorageShape out[N_OUTPUT];
    char compileInfo[8] = {0};
    std::unique_ptr<uint8_t[]> tilingBuf;
    std::unique_ptr<uint8_t[]> wsHolder;
    gert::KernelRunContextHolder holder;
    gert::TilingContext* ctx = nullptr;
};

// Fill env from the case and build the faker (ctx points into env; shortSocVersion,
// when non-empty, mocks the runtime platform version consumed by the dispatch stub)
static void BuildTilingEnv(const FlcegTilingCase& c, FlcegTilingEnv& env, const string& shortSocVersion = "")
{
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(FLCEG_COMPILE_INFO_950.c_str(), soc_infos, aicore_spec, intrinsics);
    env.platform.Init();

    env.in[FlcegTilingEnv::IDX_GRAD] = {c.grad, c.grad};
    env.in[FlcegTilingEnv::IDX_INPUT] = {c.input, c.input};
    env.in[FlcegTilingEnv::IDX_WEIGHT] = {c.weight, c.weight};
    env.in[FlcegTilingEnv::IDX_MASK] = {c.targetMask, c.targetMask};
    env.in[FlcegTilingEnv::IDX_TARGET] = {c.maskedTarget, c.maskedTarget};
    env.in[FlcegTilingEnv::IDX_LMAX] = {c.logitsMax, c.logitsMax};
    env.in[FlcegTilingEnv::IDX_SUM] = {c.sumExp, c.sumExp};
    env.in[FlcegTilingEnv::IDX_SOFTMAX] = {c.softmax, c.softmax};
    env.out[0] = {c.inputGradOut, c.inputGradOut};
    env.out[1] = {c.weightGradOut, c.weightGradOut};

    env.tilingBuf = gert::TilingData::CreateCap(4096);
    ASSERT_NE(env.tilingBuf.get(), nullptr);
    env.wsHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(env.wsHolder.get(), nullptr);
    auto* ws = reinterpret_cast<gert::ContinuousVector*>(env.wsHolder.get());

    const string opType("FusedLinearCrossEntropyLossGrad");
    env.holder = gert::TilingContextFaker()
                     .SetOpType(opType)
                     .NodeIoNum(FlcegTilingEnv::N_INPUT, FlcegTilingEnv::N_OUTPUT)
                     .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                     .InputShapes({&env.in[0], &env.in[1], &env.in[2], &env.in[3], &env.in[4],
                                   c.memSave ? &env.in[5] : static_cast<gert::StorageShape*>(nullptr),
                                   c.memSave ? &env.in[6] : static_cast<gert::StorageShape*>(nullptr),
                                   c.memSave ? static_cast<gert::StorageShape*>(nullptr) : &env.in[7]})
                     .OutputShapes({&env.out[0], &env.out[1]})
                     .CompileInfo(static_cast<void*>(env.compileInfo))
                     .PlatformInfo(reinterpret_cast<char*>(&env.platform))
                     .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(1, c.dtypeInput, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(2, c.dtypeInput, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(3, c.dtypeMask, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(4, c.dtypeIdx, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeOutputTd(0, c.dtypeInput, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeOutputTd(1, c.dtypeInput, ge::FORMAT_ND, ge::FORMAT_ND)
                     .TilingData(env.tilingBuf.get())
                     .Workspace(ws)
                     .Build();
    env.ctx = env.holder.GetContext<gert::TilingContext>();
    ASSERT_NE(env.ctx, nullptr);
    ASSERT_NE(env.ctx->GetPlatformInfo(), nullptr);
    env.ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    env.ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    env.ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    env.ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (!shortSocVersion.empty()) {
        map<string, string> versionInfos = {
            {"SoC_version", shortSocVersion}, {"Short_SoC_version", shortSocVersion}, {"NpuArch", shortSocVersion}};
        env.ctx->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    }
}

// Dual-GEMM grid invariants (contract of the multi-core shrink):
//   Ka/Kb == K (K never split); (cnt-1)*sc < M <= cnt*sc; 0 < tail <= sc;
//   16-divisible dims: sc 16-aligned and >= base; non-16-aligned (or tiny) dims:
//   the API adapts to a single raw block with sc == dim (shrink loop not triggered)
static void AssertGemmGrid(const FlcegTCubeTiling& t, uint32_t mCnt, uint32_t nCnt, int32_t tailM, int32_t tailN,
                           uint64_t m, uint64_t n, uint64_t k, const char* tag)
{
    const uint32_t scM = static_cast<uint32_t>(t.singleCoreM);
    const uint32_t scN = static_cast<uint32_t>(t.singleCoreN);
    EXPECT_EQ(t.Ka, static_cast<int32_t>(k)) << tag << ": Ka must equal K (K never split across cores)";
    EXPECT_EQ(t.Kb, static_cast<int32_t>(k)) << tag << ": Kb must equal K";
    EXPECT_EQ(mCnt, CeilDiv(m, scM)) << tag << ": M grid count";
    EXPECT_EQ(nCnt, CeilDiv(n, scN)) << tag << ": N grid count";
    EXPECT_GT(scM, 0U) << tag;
    EXPECT_GT(scN, 0U) << tag;
    if (m % 16 == 0) {
        EXPECT_EQ(scM % 16, 0U) << tag << ": singleCoreM must keep 16 alignment after shrink";
        EXPECT_GE(scM, static_cast<uint32_t>(t.baseM)) << tag << ": singleCoreM must not shrink below baseM";
    } else {
        // Non-16-aligned dim (or tiny): API adapts to a single raw block, mCnt is always 1
        EXPECT_EQ(scM, static_cast<uint32_t>(m)) << tag << ": non-16-aligned M adapts to single raw block";
        EXPECT_EQ(mCnt, 1U) << tag << ": non-16-aligned M is a single block";
    }
    if (n % 16 == 0) {
        EXPECT_EQ(scN % 16, 0U) << tag << ": singleCoreN must keep 16 alignment after shrink";
        EXPECT_GE(scN, static_cast<uint32_t>(t.baseN)) << tag << ": singleCoreN must not shrink below baseN";
    } else {
        EXPECT_EQ(scN, static_cast<uint32_t>(n)) << tag << ": non-16-aligned N adapts to single raw block";
        EXPECT_EQ(nCnt, 1U) << tag << ": non-16-aligned N is a single block";
    }
    EXPECT_GT(tailM, 0) << tag;
    EXPECT_GT(tailN, 0) << tag;
    EXPECT_LE(static_cast<uint32_t>(tailM), scM) << tag << ": tail M block rows";
    EXPECT_LE(static_cast<uint32_t>(tailN), scN) << tag << ": tail N block cols";
    EXPECT_EQ(static_cast<uint64_t>(tailM), m - (mCnt - 1) * scM) << tag << ": tail M";
    EXPECT_EQ(static_cast<uint64_t>(tailN), n - (nCnt - 1) * scN) << tag << ": tail N";
}

} // namespace

class FusedLinearCrossEntropyLossGradTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout
            << "FusedLinearCrossEntropyLossGradTilingArch35 SetUp (sizeof(FusedLinearCrossEntropyLossGradTilingData)="
            << sizeof(FusedLinearCrossEntropyLossGradTilingData) << "B, budget 2048B)" << std::endl;
    }

    static void TearDownTestCase() { std::cout << "FusedLinearCrossEntropyLossGradTilingArch35 TearDown" << std::endl; }
};

// 1. TPL TilingKey encoding: KEY = mode*4 + inDtype*2 + idxDtype must hold for all 8 combos
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, tpl_key_encoding_all_8_combos)
{
    struct Combo {
        uint64_t mode;
        uint64_t in;
        uint64_t idx;
    };
    const std::vector<Combo> combos = {
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT64_V}, // mainline KEY=0
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT32_V},
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_BF16_V, FLCEG_T_IDX_INT64_V},
        {FLCEG_MODE_HIGH_PERF_V, FLCEG_T_IN_BF16_V, FLCEG_T_IDX_INT32_V},
        {FLCEG_MODE_MEM_SAVE_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT64_V},
        {FLCEG_MODE_MEM_SAVE_V, FLCEG_T_IN_FP16_V, FLCEG_T_IDX_INT32_V},
        {FLCEG_MODE_MEM_SAVE_V, FLCEG_T_IN_BF16_V, FLCEG_T_IDX_INT64_V},
        {FLCEG_MODE_MEM_SAVE_V, FLCEG_T_IN_BF16_V, FLCEG_T_IDX_INT32_V},
    };
    uint64_t expectKey = 0;
    for (const auto& c : combos) {
        const uint64_t key = AscendC::FastEncodeTilingKeyDirect(g_tilingDeclareParams, {c.idx, c.in, c.mode});
        EXPECT_EQ(key, expectKey) << "TPL encode: mode=" << c.mode << " in=" << c.in << " idx=" << c.idx;
        EXPECT_EQ(key, c.mode * 4 + c.in * 2 + c.idx) << "TPL encode must follow DESIGN formula";
        expectKey++;
    }
}

// 2. High-perf mainline typical shape: tiling + dispatch (KEY=0) + workspace + vector layout
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, high_perf_mainline_typical_success)
{
    constexpr int64_t tokenCount = 8192;
    constexpr int64_t hiddenDim = 4096;
    constexpr int64_t vocabSize = 19392;
    FlcegTilingCase c{false,
                      {tokenCount},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount, vocabSize},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      ge::DT_FLOAT16,
                      ge::DT_INT64,
                      ge::DT_UINT8,
                      ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);

    // Template dispatch: mainline KEY=0 (highPerf x fp16 x int64)
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->tokenCount, tokenCount);
    EXPECT_EQ(tilingData->vocabSize, vocabSize);
    EXPECT_EQ(tilingData->hiddenDim, hiddenDim);
    // uint8 targetMask -> bitmap semantics
    EXPECT_EQ(tilingData->maskIsBitmap, 1U);
    // blockDim = min(aic, aiv), obtained from the platform at runtime
    EXPECT_EQ(tilingData->blockDim, std::min<uint32_t>(FLCEG_EXPECTED_AIC, FLCEG_EXPECTED_AIV));
    EXPECT_EQ(env.ctx->GetBlockDim(), tilingData->blockDim);
    // Success path must set BATCH_MODE_SCHEDULE=1 (kernel uses SyncAll; multi-stream deadlock guard)
    EXPECT_EQ(env.ctx->GetScheduleMode(), 1U);

    // inputGrad: SetShape(M=BT, N=H, K=V), A=updateMatrix with transA=false
    AssertGemmGrid(tilingData->inputGradTiling, tilingData->inputGradMBlockCount, tilingData->inputGradNBlockCount,
                   tilingData->inputGradTailM, tilingData->inputGradTailN, tokenCount, hiddenDim, vocabSize,
                   "inputGrad");
    EXPECT_EQ(tilingData->inputGradTotalBlockCount,
              tilingData->inputGradMBlockCount * tilingData->inputGradNBlockCount);
    // weightGrad: SetShape(M=V, N=H, K=BT), A=updateMatrix^T with transA=true
    AssertGemmGrid(tilingData->weightGradTiling, tilingData->weightGradMBlockCount, tilingData->weightGradNBlockCount,
                   tilingData->weightGradTailM, tilingData->weightGradTailN, vocabSize, hiddenDim, tokenCount,
                   "weightGrad");
    EXPECT_EQ(tilingData->weightGradTotalBlockCount,
              tilingData->weightGradMBlockCount * tilingData->weightGradNBlockCount);

    // After the multi-core extension both grids must saturate cores or hit the shrink floor
    EXPECT_TRUE(tilingData->inputGradTotalBlockCount >= tilingData->blockDim ||
                tilingData->inputGradTiling.singleCoreM == 16 || tilingData->inputGradTiling.singleCoreN == 16 ||
                (tilingData->inputGradTiling.singleCoreM <= tilingData->inputGradTiling.baseM * 2 &&
                 tilingData->inputGradTiling.singleCoreN <= tilingData->inputGradTiling.baseN * 2))
        << "inputGrad grid should saturate cores or hit shrink floor";
    EXPECT_TRUE(tilingData->weightGradTotalBlockCount >= tilingData->blockDim ||
                tilingData->weightGradTiling.singleCoreM == 16 || tilingData->weightGradTiling.singleCoreN == 16 ||
                (tilingData->weightGradTiling.singleCoreM <= tilingData->weightGradTiling.baseM * 2 &&
                 tilingData->weightGradTiling.singleCoreN <= tilingData->weightGradTiling.baseN * 2))
        << "weightGrad grid should saturate cores or hit shrink floor";

    // Vector layout: updateRowTileSize=16; updateColTileSize=min(alignUp(V,16),1024)=1024; row/col counts and tails
    EXPECT_EQ(tilingData->updateRowTile, 16U);
    EXPECT_EQ(tilingData->updateColTile, 1024U);
    EXPECT_EQ(tilingData->updateRowCount, CeilDiv(tokenCount, 16));
    EXPECT_EQ(tilingData->updateRowTail, static_cast<uint32_t>(tokenCount - (CeilDiv(tokenCount, 16) - 1) * 16));
    EXPECT_EQ(tilingData->updateColCount, CeilDiv(vocabSize, 1024));
    EXPECT_EQ(tilingData->updateColTail, static_cast<uint32_t>(vocabSize - (CeilDiv(vocabSize, 1024) - 1) * 1024));
    EXPECT_EQ(tilingData->updateTotalTileCount, tilingData->updateRowCount * tilingData->updateColCount);

    // High-perf mode: all memSave logitsRecompute/stripe/wave fields stay zero
    EXPECT_EQ(tilingData->stripeRowCount, 0U);
    EXPECT_EQ(tilingData->stripeCount, 0U);
    EXPECT_EQ(tilingData->waveCount, 0U);
    EXPECT_EQ(tilingData->logitsRecomputeMBlockCount, 0U);
    EXPECT_EQ(tilingData->logitsRecomputeNBlockCount, 0U);

    // workspace = 16MB system + full U (BT*V*2B, 32B aligned)
    const uint64_t expectUpdateMatrixSize = AlignUp(static_cast<uint64_t>(tokenCount) * vocabSize * 2, 32);
    EXPECT_EQ(tilingData->workspaceUpdateMatrixSize, static_cast<int64_t>(expectUpdateMatrixSize));
    auto* wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectUpdateMatrixSize);

    // Serialized tiling data must stay within the shared 2048B budget
    EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
    EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
}

// 3. Small-shape multi-core shrink: grid invariants + adaptive updateColTileSize
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, high_perf_small_shape_shrink_grid)
{
    constexpr int64_t tokenCount = 16;
    constexpr int64_t hiddenDim = 16;
    constexpr int64_t vocabSize = 128;
    FlcegTilingCase c{false,
                      {tokenCount},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount, vocabSize},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      ge::DT_FLOAT16,
                      ge::DT_INT64,
                      ge::DT_UINT8,
                      ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(tilingData, nullptr);
    AssertGemmGrid(tilingData->inputGradTiling, tilingData->inputGradMBlockCount, tilingData->inputGradNBlockCount,
                   tilingData->inputGradTailM, tilingData->inputGradTailN, tokenCount, hiddenDim, vocabSize,
                   "inputGrad");
    AssertGemmGrid(tilingData->weightGradTiling, tilingData->weightGradMBlockCount, tilingData->weightGradNBlockCount,
                   tilingData->weightGradTailM, tilingData->weightGradTailN, vocabSize, hiddenDim, tokenCount,
                   "weightGrad");
    // V=128 small shape: updateColTileSize adapts to alignUp(128,16)=128
    EXPECT_EQ(tilingData->updateColTile, 128U);
    EXPECT_EQ(tilingData->updateColCount, 1U);
    EXPECT_EQ(tilingData->updateColTail, 128U);
    const uint64_t expectUpdateMatrixSize = AlignUp(static_cast<uint64_t>(tokenCount) * vocabSize * 2, 32);
    auto* wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectUpdateMatrixSize);
}

// 3b. Adaptive updateColTileSize: alignUp and clamp branches (updateColTileSize = alignUp(min(V,1024),16)):
//     V=129 -> carry branch updateColTileSize=144; V=1025 -> clamp updateColTileSize=1024 + single-element col tail.
//     Also asserts the inputGrad K=V grid invariants for non-16-aligned K.
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, high_perf_cb_adaptive_alignup_and_clamp)
{
    struct VsCase {
        int64_t vocabSize;
        uint32_t expectUpdateColTile;
        uint32_t expectUpdateColCount;
        uint32_t expectUpdateColTail;
    };
    const std::vector<VsCase> cases = {
        {129, 144U, 1U, 129U}, // alignUp(129,16)=144: carry branch
        {1025, 1024U, 2U, 1U}, // min(1025,1024)=1024: clamp + single-element tail
    };
    constexpr int64_t tokenCount = 8;
    constexpr int64_t hiddenDim = 4;
    for (const auto& c : cases) {
        FlcegTilingCase tc{false,
                           {tokenCount},
                           {tokenCount, hiddenDim},
                           {c.vocabSize, hiddenDim},
                           {tokenCount},
                           {tokenCount},
                           {tokenCount},
                           {tokenCount},
                           {tokenCount, c.vocabSize},
                           {tokenCount, hiddenDim},
                           {c.vocabSize, hiddenDim},
                           ge::DT_FLOAT16,
                           ge::DT_INT64,
                           ge::DT_UINT8,
                           ge::GRAPH_SUCCESS};
        FlcegTilingEnv env;
        ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(tc, env));
        ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS)
            << "V=" << c.vocabSize;
        EXPECT_EQ(env.ctx->GetTilingKey(), 0UL) << "V=" << c.vocabSize;
        auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
        ASSERT_NE(tilingData, nullptr);
        // updateColTileSize adaptive formula anchor
        EXPECT_EQ(tilingData->updateColTile, c.expectUpdateColTile)
            << "V=" << c.vocabSize << ": updateColTileSize must follow alignUp(min(V,1024),16)";
        EXPECT_EQ(tilingData->updateRowTile, 16U) << "V=" << c.vocabSize;
        EXPECT_EQ(tilingData->updateRowCount, 1U) << "V=" << c.vocabSize;
        EXPECT_EQ(tilingData->updateRowTail, static_cast<uint32_t>(tokenCount)) << "V=" << c.vocabSize;
        EXPECT_EQ(tilingData->updateColCount, c.expectUpdateColCount) << "V=" << c.vocabSize;
        EXPECT_EQ(tilingData->updateColTail, c.expectUpdateColTail) << "V=" << c.vocabSize;
        EXPECT_EQ(tilingData->updateTotalTileCount, tilingData->updateRowCount * tilingData->updateColCount)
            << "V=" << c.vocabSize;
        // Grid invariants for non-16-aligned K=V: Ka/Kb==K + tiny-dim adaptation
        AssertGemmGrid(tilingData->inputGradTiling, tilingData->inputGradMBlockCount, tilingData->inputGradNBlockCount,
                       tilingData->inputGradTailM, tilingData->inputGradTailN, tokenCount, hiddenDim,
                       static_cast<uint64_t>(c.vocabSize), "inputGrad");
        AssertGemmGrid(tilingData->weightGradTiling, tilingData->weightGradMBlockCount,
                       tilingData->weightGradNBlockCount, tilingData->weightGradTailM, tilingData->weightGradTailN,
                       static_cast<uint64_t>(c.vocabSize), hiddenDim, tokenCount, "weightGrad");
        // workspace = sys + U (32B aligned); no logits slots in high-perf mode
        const uint64_t expectUpdateMatrixSize = AlignUp(static_cast<uint64_t>(tokenCount) * c.vocabSize * 2, 32);
        EXPECT_EQ(tilingData->workspaceUpdateMatrixSize, static_cast<int64_t>(expectUpdateMatrixSize))
            << "V=" << c.vocabSize;
        auto* wsSizes = env.ctx->GetWorkspaceSizes(1);
        ASSERT_NE(wsSizes, nullptr);
        EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectUpdateMatrixSize) << "V=" << c.vocabSize;
    }
}

// 4. BT=0 short-circuit: tiling returns early, GEMM/vector fields all zero, wsU=0
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, bt0_short_circuit)
{
    constexpr int64_t vocabSize = 128;
    constexpr int64_t hiddenDim = 4;
    FlcegTilingCase c{false,
                      {0},
                      {0, hiddenDim},
                      {vocabSize, hiddenDim},
                      {0},
                      {0},
                      {0},
                      {0},
                      {0, vocabSize},
                      {0, hiddenDim},
                      {vocabSize, hiddenDim},
                      ge::DT_FLOAT16,
                      ge::DT_INT64,
                      ge::DT_UINT8,
                      ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->tokenCount, 0);
    EXPECT_EQ(tilingData->vocabSize, vocabSize);
    EXPECT_EQ(tilingData->hiddenDim, hiddenDim);
    EXPECT_EQ(tilingData->blockDim, std::min<uint32_t>(FLCEG_EXPECTED_AIC, FLCEG_EXPECTED_AIV));
    // Short-circuit marks: U workspace 0, GEMM grids/counts all zero (struct zero-init, no GEMM tiling)
    EXPECT_EQ(tilingData->workspaceUpdateMatrixSize, 0);
    EXPECT_EQ(tilingData->inputGradTotalBlockCount, 0U);
    EXPECT_EQ(tilingData->weightGradTotalBlockCount, 0U);
    EXPECT_EQ(tilingData->updateTotalTileCount, 0U);
    EXPECT_EQ(tilingData->inputGradTiling.Ka, 0); // MatmulApiTiling never entered (zero-init struct)
    // Workspace is system-only: the kernel takes the weightGradOut [V,H] zeroing path (U unused)
    auto* wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE);
}

// 5. H=0 short-circuit: both outputs empty, wsU=0, early return
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, h0_short_circuit)
{
    constexpr int64_t tokenCount = 8;
    constexpr int64_t vocabSize = 128;
    FlcegTilingCase c{
        false,        {tokenCount}, {tokenCount, 0},         {vocabSize, 0},  {tokenCount},   {tokenCount},
        {tokenCount}, {tokenCount}, {tokenCount, vocabSize}, {tokenCount, 0}, {vocabSize, 0}, ge::DT_FLOAT16,
        ge::DT_INT64, ge::DT_UINT8, ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.ctx->GetTilingKey(), 0UL);

    auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->tokenCount, tokenCount);
    EXPECT_EQ(tilingData->hiddenDim, 0);
    EXPECT_EQ(tilingData->workspaceUpdateMatrixSize, 0);
    EXPECT_EQ(tilingData->inputGradTotalBlockCount, 0U);
    EXPECT_EQ(tilingData->weightGradTotalBlockCount, 0U);
    auto* wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE);
}

// 6. memSave mode (softmaxOptional absent): KEY=4 + logitsRecompute/stripe/wave tiling + logits workspace
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, mem_save_mainline_typical_success)
{
    constexpr int64_t tokenCount = 320; // 3 stripes (128+128+64) -> 2 waves: multi-wave loop + tail stripe
    constexpr int64_t hiddenDim = 8;
    constexpr int64_t vocabSize = 256; // logitsRecompute N grid is shrunk/split (transB column-slice anchor)
    FlcegTilingCase c{true,
                      {tokenCount},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount, vocabSize},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      ge::DT_FLOAT16,
                      ge::DT_INT64,
                      ge::DT_UINT8,
                      ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);

    // Template dispatch: memSave x fp16 x int64 -> KEY = 1*4 + 0*2 + 0 = 4
    EXPECT_EQ(env.ctx->GetTilingKey(), 4UL);

    auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->tokenCount, tokenCount);
    EXPECT_EQ(tilingData->vocabSize, vocabSize);
    EXPECT_EQ(tilingData->hiddenDim, hiddenDim);
    EXPECT_EQ(tilingData->maskIsBitmap, 1U); // uint8 bitmap semantics
    EXPECT_EQ(tilingData->blockDim, std::min<uint32_t>(FLCEG_EXPECTED_AIC, FLCEG_EXPECTED_AIV));
    // memSave (wave-loop SyncAll) must also set BATCH_MODE_SCHEDULE
    EXPECT_EQ(env.ctx->GetScheduleMode(), 1U);

    // inputGrad/weightGrad grid invariants (same as high-perf)
    AssertGemmGrid(tilingData->inputGradTiling, tilingData->inputGradMBlockCount, tilingData->inputGradNBlockCount,
                   tilingData->inputGradTailM, tilingData->inputGradTailN, tokenCount, hiddenDim, vocabSize,
                   "inputGrad");
    AssertGemmGrid(tilingData->weightGradTiling, tilingData->weightGradMBlockCount, tilingData->weightGradNBlockCount,
                   tilingData->weightGradTailM, tilingData->weightGradTailN, vocabSize, hiddenDim, tokenCount,
                   "weightGrad");
    EXPECT_EQ(tilingData->inputGradTotalBlockCount,
              tilingData->inputGradMBlockCount * tilingData->inputGradNBlockCount);
    EXPECT_EQ(tilingData->weightGradTotalBlockCount,
              tilingData->weightGradMBlockCount * tilingData->weightGradNBlockCount);
    // logitsRecompute: SetShape(M=R=128, N=V, K=H), transB=true, C=FP32; grid invariants (K never split)
    AssertGemmGrid(tilingData->logitsRecomputeTiling, tilingData->logitsRecomputeMBlockCount,
                   tilingData->logitsRecomputeNBlockCount,
                   static_cast<int32_t>(128 - (tilingData->logitsRecomputeMBlockCount - 1) *
                                                  tilingData->logitsRecomputeTiling.singleCoreM),
                   static_cast<int32_t>(vocabSize - (tilingData->logitsRecomputeNBlockCount - 1) *
                                                        tilingData->logitsRecomputeTiling.singleCoreN),
                   128, vocabSize, hiddenDim, "logitsRecompute");
    EXPECT_EQ(tilingData->logitsRecomputeTiling.Ka, static_cast<int32_t>(hiddenDim));

    // Vector layout (fields shared with high-perf; the rebuild chain consumes logits slots per tile)
    EXPECT_EQ(tilingData->updateRowTile, 16U);
    EXPECT_EQ(tilingData->updateColTile, 256U); // V=256 -> updateColTileSize = alignUp(min(256,1024),16) = 256
    EXPECT_EQ(tilingData->updateRowCount, CeilDiv(tokenCount, 16));
    EXPECT_EQ(tilingData->updateRowTail, static_cast<uint32_t>(tokenCount - (CeilDiv(tokenCount, 16) - 1) * 16));
    EXPECT_EQ(tilingData->updateColCount, CeilDiv(vocabSize, 256));
    EXPECT_EQ(tilingData->updateColTail, static_cast<uint32_t>(vocabSize - (CeilDiv(vocabSize, 256) - 1) * 256));
    EXPECT_EQ(tilingData->updateTotalTileCount, tilingData->updateRowCount * tilingData->updateColCount);

    // stripe/wave layout: R=128 (16-aligned, multiple of updateRowTileSize); wave = ceil(stripeCount/2)
    EXPECT_EQ(tilingData->stripeRowCount, 128U);
    EXPECT_EQ(tilingData->stripeCount, CeilDiv(tokenCount, 128));
    EXPECT_EQ(tilingData->waveCount, CeilDiv(tilingData->stripeCount, 2));

    // workspace = 16MB sys + U (BT*V*2B) + logits double-buffer (2*R*V*4B), all 32B aligned
    const uint64_t expectUpdateMatrixSize = AlignUp(static_cast<uint64_t>(tokenCount) * vocabSize * 2, 32);
    const uint64_t expectLogits = AlignUp(2ULL * 128 * vocabSize * 4, 32);
    EXPECT_EQ(tilingData->workspaceUpdateMatrixSize, static_cast<int64_t>(expectUpdateMatrixSize));
    auto* wsSizes = env.ctx->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizes, nullptr);
    EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectUpdateMatrixSize + expectLogits);

    // Serialized tiling data must stay within the shared 2048B budget
    EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
    EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
}

// 6b. memSave BT=13 bitmap tail: single stripe (tail rows < R) + all fields outside the shortcut
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, mem_save_bt13_bitmap_tail)
{
    constexpr int64_t tokenCount = 13; // stripeCount=1 (the single tail stripe covers all 13 rows) -> waveCount=1
    constexpr int64_t hiddenDim = 4;
    constexpr int64_t vocabSize = 128;
    FlcegTilingCase c{true,
                      {tokenCount},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      {2},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount, vocabSize},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      ge::DT_FLOAT16,
                      ge::DT_INT64,
                      ge::DT_UINT8,
                      ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
    ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS);
    EXPECT_EQ(env.ctx->GetTilingKey(), 4UL);
    auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->stripeCount, 1U);
    EXPECT_EQ(tilingData->waveCount, 1U);
}

// 7. dtype matrix: bf16 / int32 combos all succeed (KEY = mode*4 + inDtype*2 + idxDtype).
//    Per-cell checks (8/8): the dtype dimension may only affect the KEY encoding and the
//    MatmulApiTiling dtype faces; grid/layout/workspace semantics must be identical per cell.
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, dtype_matrix_all_combos_success)
{
    constexpr int64_t tokenCount = 8;
    constexpr int64_t hiddenDim = 4;
    constexpr int64_t vocabSize = 128;
    struct Combo {
        ge::DataType inDtype;
        ge::DataType idxDtype;
        bool memSave;
        uint64_t expectKey;
    };
    const std::vector<Combo> combos = {
        {ge::DT_FLOAT16, ge::DT_INT64, false, 0}, // mainline regression
        {ge::DT_FLOAT16, ge::DT_INT32, false, 1}, {ge::DT_BF16, ge::DT_INT64, false, 2},
        {ge::DT_BF16, ge::DT_INT32, false, 3},    {ge::DT_FLOAT16, ge::DT_INT64, true, 4}, // memSave mode
        {ge::DT_FLOAT16, ge::DT_INT32, true, 5},  {ge::DT_BF16, ge::DT_INT64, true, 6},
        {ge::DT_BF16, ge::DT_INT32, true, 7},
    };
    for (const auto& c : combos) {
        FlcegTilingCase tc{c.memSave,
                           {tokenCount},
                           {tokenCount, hiddenDim},
                           {vocabSize, hiddenDim},
                           {tokenCount},
                           {tokenCount},
                           {tokenCount},
                           {tokenCount},
                           {tokenCount, vocabSize},
                           {tokenCount, hiddenDim},
                           {vocabSize, hiddenDim},
                           c.inDtype,
                           c.idxDtype,
                           ge::DT_UINT8,
                           ge::GRAPH_SUCCESS};
        FlcegTilingEnv env;
        ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(tc, env));
        ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS)
            << "inDtype=" << c.inDtype << " idxDtype=" << c.idxDtype << " memSave=" << c.memSave;
        EXPECT_EQ(env.ctx->GetTilingKey(), c.expectKey) << "KEY = mode*4 + inDtype*2 + idxDtype (mode=" << c.memSave
                                                        << " in=" << c.inDtype << " idx=" << c.idxDtype << ")";
        auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
        ASSERT_NE(tilingData, nullptr);

        // Per cell: GEMM grid invariants (tokenCount=8/H=4 are tiny dims -> single-block adapt; K never split)
        AssertGemmGrid(tilingData->inputGradTiling, tilingData->inputGradMBlockCount, tilingData->inputGradNBlockCount,
                       tilingData->inputGradTailM, tilingData->inputGradTailN, tokenCount, hiddenDim, vocabSize,
                       "inputGrad");
        AssertGemmGrid(tilingData->weightGradTiling, tilingData->weightGradMBlockCount,
                       tilingData->weightGradNBlockCount, tilingData->weightGradTailM, tilingData->weightGradTailN,
                       vocabSize, hiddenDim, tokenCount, "weightGrad");
        EXPECT_EQ(tilingData->inputGradTotalBlockCount,
                  tilingData->inputGradMBlockCount * tilingData->inputGradNBlockCount);
        EXPECT_EQ(tilingData->weightGradTotalBlockCount,
                  tilingData->weightGradMBlockCount * tilingData->weightGradNBlockCount);
        if (c.memSave) {
            // memSave cell: logitsRecompute (M=R=128, N=V, K=H, transB) + stripe/wave + logits workspace
            AssertGemmGrid(tilingData->logitsRecomputeTiling, tilingData->logitsRecomputeMBlockCount,
                           tilingData->logitsRecomputeNBlockCount,
                           static_cast<int32_t>(128 - (tilingData->logitsRecomputeMBlockCount - 1) *
                                                          tilingData->logitsRecomputeTiling.singleCoreM),
                           static_cast<int32_t>(vocabSize - (tilingData->logitsRecomputeNBlockCount - 1) *
                                                                tilingData->logitsRecomputeTiling.singleCoreN),
                           128, vocabSize, hiddenDim, "logitsRecompute");
            EXPECT_EQ(tilingData->logitsRecomputeTiling.Ka, static_cast<int32_t>(hiddenDim));
            EXPECT_EQ(tilingData->stripeRowCount, 128U);
            EXPECT_EQ(tilingData->stripeCount, 1U);
            EXPECT_EQ(tilingData->waveCount, 1U);
        } else {
            // high-perf cell: memSave logitsRecompute/stripe/wave fields all zero (mode-branch isolation)
            EXPECT_EQ(tilingData->stripeRowCount, 0U);
            EXPECT_EQ(tilingData->stripeCount, 0U);
            EXPECT_EQ(tilingData->waveCount, 0U);
            EXPECT_EQ(tilingData->logitsRecomputeMBlockCount, 0U);
            EXPECT_EQ(tilingData->logitsRecomputeNBlockCount, 0U);
        }

        // Per cell: vector layout and workspace (dtype must not change any layout field)
        EXPECT_EQ(tilingData->updateRowTile, 16U);
        EXPECT_EQ(tilingData->updateColTile, 128U); // V=128 -> updateColTileSize = alignUp(128, 16) = 128
        EXPECT_EQ(tilingData->updateRowCount, 1U);
        EXPECT_EQ(tilingData->updateRowTail, 8U);
        EXPECT_EQ(tilingData->updateColCount, 1U);
        EXPECT_EQ(tilingData->updateColTail, 128U);
        EXPECT_EQ(tilingData->updateTotalTileCount, 1U);
        const uint64_t expectUpdateMatrixSize = AlignUp(static_cast<uint64_t>(tokenCount) * vocabSize * 2, 32);
        EXPECT_EQ(tilingData->workspaceUpdateMatrixSize, static_cast<int64_t>(expectUpdateMatrixSize));
        auto* wsSizes = env.ctx->GetWorkspaceSizes(1);
        ASSERT_NE(wsSizes, nullptr);
        if (c.memSave) {
            const uint64_t expectLogits = AlignUp(2ULL * 128 * vocabSize * 4, 32);
            EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectUpdateMatrixSize + expectLogits);
        } else {
            EXPECT_EQ(wsSizes[0], FLCEG_SYS_WORKSPACE + expectUpdateMatrixSize);
        }

        // Per cell: serialized tiling data must stay within the shared 2048B budget
        EXPECT_EQ(env.ctx->GetRawTilingData()->GetDataSize(), sizeof(FusedLinearCrossEntropyLossGradTilingData));
        EXPECT_LE(env.ctx->GetRawTilingData()->GetDataSize(), 2048U);
    }
}

// 8. Runtime soc dispatch: NpuArch=3510 lets arch35 take over (discriminator: arch35 memSave
//    KEY=4; without takeover the ascend910b/ascend910_93 MemFriendly path would set KEY=101 with a different layout)
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, dispatch_stub_arch35_takes_over_on_3510)
{
    constexpr int64_t tokenCount = 8192;
    constexpr int64_t hiddenDim = 4096;
    constexpr int64_t vocabSize = 19392;
    FlcegTilingCase c{true, // softmax absent -> memSave: arch35 sets KEY=4 (ascend910b/ascend910_93 MemFriendly is 101)
                      {tokenCount},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount, vocabSize},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      ge::DT_FLOAT16,
                      ge::DT_INT64,
                      ge::DT_UINT8,
                      ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env, "3510"));
    const string opType("FusedLinearCrossEntropyLossGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(env.ctx), ge::GRAPH_SUCCESS); // arch35 takes over (memSave)
    EXPECT_EQ(env.ctx->GetTilingKey(),
              4UL); // 4 = arch35 memSave KEY; 101 = ascend910b/ascend910_93 MemFriendly (no takeover)
}

// 9. Runtime soc dispatch fallback: non-3510 platforms keep the ascend910b/ascend910_93 path untouched (high-perf
// KEY=100)
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, dispatch_stub_falls_back_to_a23_on_non_3510)
{
    constexpr int64_t tokenCount = 8192;
    constexpr int64_t hiddenDim = 4096;
    constexpr int64_t vocabSize = 19392;
    FlcegTilingCase c{false, // softmax present + known-good ascend910b/ascend910_93 dtype combo (fp16 x int32 x bool)
                      {tokenCount},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount},
                      {tokenCount, vocabSize},
                      {tokenCount, hiddenDim},
                      {vocabSize, hiddenDim},
                      ge::DT_FLOAT16,
                      ge::DT_INT32,
                      ge::DT_BOOL,
                      ge::GRAPH_SUCCESS};

    FlcegTilingEnv env;
    ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env, "Ascend910B"));
    const string opType("FusedLinearCrossEntropyLossGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    ASSERT_NE(tilingFunc, nullptr);
    EXPECT_EQ(tilingFunc(env.ctx), ge::GRAPH_SUCCESS); // existing ascend910b/ascend910_93 high-perf path
    // ascend910b/ascend910_93 HighPerfTilingFunc keeps its existing tiling key (100) - fallback untouched
    EXPECT_EQ(env.ctx->GetTilingKey(), FLCEG_FALLBACK_HIGH_PERF_KEY);
}

// 10. Upper-bound rejection for tokenCount/vocabSize/hiddenDim (> INT32_MAX) - GRAPH_FAILED before uint32 narrowing,
//     preventing silent grid truncation while workspace uses the full value
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, upper_bound_rejects_oversized_dims)
{
    constexpr int64_t overDim = static_cast<int64_t>(0x7FFFFFFFULL) + 1; // INT32_MAX + 1
    struct OverCase {
        int64_t tokenCount;
        int64_t hiddenDim;
        int64_t vocabSize;
        const char* tag;
    };
    const std::vector<OverCase> overCases = {
        {overDim, 128, 128, "tokenCount"},  // oversized BT (defensive reject)
        {8, 128, overDim, "vocabSize"},     // oversized V (main guard: silent truncation would occur)
        {8, overDim, 128, "hiddenDim"},     // oversized H
        {overDim, overDim, overDim, "all"}, // all oversized
    };
    for (const auto& oc : overCases) {
        FlcegTilingCase c{false,
                          {oc.tokenCount},
                          {oc.tokenCount, oc.hiddenDim},
                          {oc.vocabSize, oc.hiddenDim},
                          {oc.tokenCount},
                          {oc.tokenCount},
                          {oc.tokenCount},
                          {oc.tokenCount},
                          {oc.tokenCount, oc.vocabSize},
                          {oc.tokenCount, oc.hiddenDim},
                          {oc.vocabSize, oc.hiddenDim},
                          ge::DT_FLOAT16,
                          ge::DT_INT64,
                          ge::DT_UINT8,
                          ge::GRAPH_FAILED};
        FlcegTilingEnv env;
        ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
        EXPECT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_FAILED)
            << "oversized dim (" << oc.tag << ") must be rejected before uint32 narrowing";
    }
}

// 11. targetMask DT_BOOL -> per-element semantics flag (maskIsBitmap=0), TilingKey unchanged
//     (the 950 registration inherits the ascend910b/ascend910_93 8-signature set including the bool bin)
TEST_F(FusedLinearCrossEntropyLossGradTilingArch35, bool_target_mask_sets_per_element_flag)
{
    constexpr int64_t tokenCount = 8;
    constexpr int64_t hiddenDim = 4;
    constexpr int64_t vocabSize = 128;
    struct BoolCase {
        bool memSave;
        ge::DataType maskDtype;
        uint64_t expectKey;
        const char* tag;
    };
    const std::vector<BoolCase> boolCases = {
        {false, ge::DT_BOOL, 0UL, "highPerf"},        // bool x highPerf -> KEY=0 (mask dtype not in KEY)
        {true, ge::DT_BOOL, 4UL, "memSave"},          // bool x memSave -> KEY=4
        {false, ge::DT_UINT8, 0UL, "uint8-highPerf"}, // control group: bitmap flag=1
        {true, ge::DT_UINT8, 4UL, "uint8-memSave"},
    };
    for (const auto& bc : boolCases) {
        FlcegTilingCase c{bc.memSave,
                          {tokenCount},
                          {tokenCount, hiddenDim},
                          {vocabSize, hiddenDim},
                          {tokenCount},
                          {tokenCount},
                          {tokenCount},
                          {tokenCount},
                          {tokenCount, vocabSize},
                          {tokenCount, hiddenDim},
                          {vocabSize, hiddenDim},
                          ge::DT_FLOAT16,
                          ge::DT_INT64,
                          bc.maskDtype,
                          ge::GRAPH_SUCCESS};
        FlcegTilingEnv env;
        ASSERT_NO_FATAL_FAILURE(BuildTilingEnv(c, env));
        ASSERT_EQ(optiling::FusedLinearCrossEntropyLossGradTilingArch35(env.ctx), ge::GRAPH_SUCCESS) << bc.tag;
        EXPECT_EQ(env.ctx->GetTilingKey(), bc.expectKey) << bc.tag; // TilingKey unchanged (maskIsBitmap not in KEY)
        auto* tilingData = env.ctx->GetTilingData<FusedLinearCrossEntropyLossGradTilingData>();
        ASSERT_NE(tilingData, nullptr);
        EXPECT_EQ(tilingData->maskIsBitmap, (bc.maskDtype == ge::DT_UINT8) ? 1U : 0U)
            << bc.tag << ": maskIsBitmap must follow targetMask dtype semantics";
    }
}
