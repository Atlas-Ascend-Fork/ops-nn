/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file test_batch_norm_grad_apt_gm_offset.cpp
 * \brief GM 偏移 64 位域算式级单测（见 issue #10316）
 *
 * 1) 回绕判定（full_load / RAR split_r1 / infer SplitR1 三条路径各一）：用使 gmOffset * r0Dim == 2^32
 *    的假想 tiling 驱动 Kernel，经成员张量（SetGlobalBuffer 基址）断言 64 位寻址——旧代码 uint32 域
 *    回绕为 0（读写 GM 头部），新代码按 int64 落在 GM + 8G 处。超过 4G 元素的完整张量不在设备上
 *    分配，仅在稀疏标记位置断言（GmAlloc 底层为 MAP_SHARED 映射，ICPU_RUN_KF fork 出的子进程
 *    写回对父进程可见）。
 * 2) 小步距对照：stride 不足以触发回绕，验证块间寻址语义（blockLen + stride）与拷贝接口回归。
 */

#include <cstdint>
#include <cstring>
#include <iostream>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"
#include "../../../op_kernel/arch35/batch_norm_grad_full_load_regbase.h"
#include "../../../op_kernel/arch35/batch_norm_grad_split_r1_regbase.h"
#include "../../../op_kernel/arch35/batch_norm_grad_infer.h"

using namespace AscendC;
using namespace BatchNormGrad;

#if defined(ASCENDC_CPU_DEBUG)
extern int32_t g_coreType;
#endif

namespace {
constexpr int64_t TEST_R1_DIM = 2;
constexpr int64_t TEST_R0_DIM = 16;
constexpr int64_t TEST_R_ALIGN = 32;
constexpr uint64_t WRAP_STRIDE_ELEMS = 1ULL << 32; // gmOffset * r0Dim，uint32 域回绕点
constexpr uint64_t GM_TAIL_GUARD_BYTES = 512;
constexpr uint64_t HALF_BLOCK_ELEMS = TEST_R0_DIM;
constexpr uint64_t LOCAL_OBSERVE_BYTES = 128;
constexpr float MARKER_HEAD = 1.0f;
constexpr float MARKER_TAIL = 255.0f;

// 回绕判定 tiling 公共参数：gmOffset(2^30) * r0Dim(4) == 2^32；blockNum=2、tailBlockNum=0、
// formerBlockDim=2^30 → blockIdx==1 的核 gmOffset_ == 2^30（aDim==2^31 不越过 uint32）
constexpr int64_t WRAP_R0_DIM = 4;
constexpr int64_t WRAP_R_ALIGN = 16; // ceil(r1 * r0 * 2B / 32B) / 2B
constexpr int64_t WRAP_FORMER_BLOCK_DIM = 1LL << 30;
constexpr int64_t WRAP_ADIM = 2LL * WRAP_FORMER_BLOCK_DIM;
constexpr uint64_t WRAP_BLOCK_ELEMS = static_cast<uint64_t>(WRAP_R0_DIM);

class batch_norm_grad_gm_offset_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "batch_norm_grad_gm_offset_test SetUp\n" << std::endl; }
    static void TearDownTestCase() { std::cout << "batch_norm_grad_gm_offset_test TearDown\n" << std::endl; }
};

static void FillHalfBlock(uint8_t* gm, uint64_t offsetElems, uint64_t elemNum, float value)
{
    half* block = reinterpret_cast<half*>(gm) + offsetElems;
    for (uint64_t i = 0; i < elemNum; i++) {
        block[i] = static_cast<half>(value);
    }
}

static uint64_t CountHalfValue(const half* buffer, uint64_t elemNum, float value)
{
    uint64_t count = 0;
    for (uint64_t i = 0; i < elemNum; i++) {
        if (buffer[i] == static_cast<half>(value)) {
            count++;
        }
    }
    return count;
}

// 分配一组共享 GM；任一失败时释放已分配项并返回 false，调用方走 SKIP（避免失败/跳过路径泄漏大映射）
static bool AllocSharedGm(uint64_t gmBytes, uint64_t tilingBytes, uint8_t** dy, uint8_t** observeOut, uint8_t** tiling)
{
    *dy = static_cast<uint8_t*>(AscendC::GmAlloc(gmBytes));
    *observeOut = static_cast<uint8_t*>(AscendC::GmAlloc(LOCAL_OBSERVE_BYTES));
    *tiling = static_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));
    if ((*dy != nullptr) && (*observeOut != nullptr) && (*tiling != nullptr)) {
        return true;
    }
    if (*dy != nullptr) {
        AscendC::GmFree(*dy);
        *dy = nullptr;
    }
    if (*observeOut != nullptr) {
        AscendC::GmFree(*observeOut);
        *observeOut = nullptr;
    }
    if (*tiling != nullptr) {
        AscendC::GmFree(*tiling);
        *tiling = nullptr;
    }
    return false;
}

static void ReleaseSharedGm(uint8_t* dy, uint8_t* observeOut, uint8_t* tiling)
{
    if (dy != nullptr) {
        AscendC::GmFree(dy);
    }
    if (observeOut != nullptr) {
        AscendC::GmFree(observeOut);
    }
    if (tiling != nullptr) {
        AscendC::GmFree(tiling);
    }
}

#if defined(ASCENDC_CPU_DEBUG)
// CPU 仿真直调 kernel 类时核类型未装配（g_coreType 未定时 AIV/AIC 判定均为假，MTE 拷贝静默跳过），显式按 AIV 执行
#define BNG_UT_FORCE_AIV() (g_coreType = static_cast<int32_t>(EngineType::AIV))
#else
#define BNG_UT_FORCE_AIV() ((void)0)
#endif

// 回绕判定公共断言：新代码应从 GM + 8G 处取到 TAIL 标记，旧代码（uint32 回绕为 0）只能取到头部 HEAD 标记
static void ExpectWrapObserved(const uint8_t* observeOut)
{
    const half* localAddr = reinterpret_cast<const half*>(observeOut);
    EXPECT_GE(CountHalfValue(localAddr, LOCAL_OBSERVE_BYTES / sizeof(half), MARKER_TAIL), 1)
        << "GM base offset lost: gmOffset_ * r0Dim_ still wrapped in uint32 domain";
}

// full_load：经成员张量 dxGm_ 写回判定基址
static void BngGmOffsetFullLoadKernel(GM_ADDR dx, GM_ADDR unused, GM_ADDR tiling)
{
    (void)unused;
    if (GetBlockIdx() != 1) {
        return; // 只让 blockIdx==1 的核写，其余核直接返回，避免多个核的写回互相干扰断言
    }
    GET_TILING_DATA_WITH_STRUCT(BatchNormGradRARFullLoadTilingData, tilingDataIn, tiling);
    BNG_UT_FORCE_AIV();
    TPipe pipe;
    BatchNormGradRARFullLoad<half, float, 2> op(&pipe);
    op.Init(dx, dx, dx, dx, dx, dx, dx, dx, dx, &tilingDataIn);

    TBuf<TPosition::VECCALC> localBuf;
    pipe.InitBuffer(localBuf, 256);
    LocalTensor<half> local = localBuf.Get<half>();
    for (uint32_t i = 0; i < 64; i++) {
        local.SetValue(i, static_cast<half>(MARKER_TAIL));
    }
    // 经成员张量 dxGm_ 写回：基址由 Init 内 gmOffset_ * r0Dim_ 决定（本用例的回绕判定点）
    op.CopyOutDx(local, 0, 1);
}

// RAR split_r1：经成员张量 dyGm_ 读入判定基址（PrepareInDy → CopyInRAR(dy, dyGm_, ...)）
static void BngGmOffsetSplitR1Kernel(GM_ADDR dy, GM_ADDR observeOut, GM_ADDR tiling)
{
    if (GetBlockIdx() != 1) {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(BatchNormGradRARRecomputeTilingData, tilingDataIn, tiling);
    BNG_UT_FORCE_AIV();
    TPipe pipe;
    BatchNormGradRARSplitR1<half, float, 2> op(&pipe);
    op.Init(dy, dy, dy, dy, dy, dy, dy, dy, dy, &tilingDataIn);

    TBuf<TPosition::VECCALC> localBuf;
    pipe.InitBuffer(localBuf, 256);
    LocalTensor<half> local = localBuf.Get<half>();
    for (uint32_t i = 0; i < 64; i++) {
        local.SetValue(i, static_cast<half>(0.0f));
    }
    // 单块拷入（r1Factor=1）：块间步距不参与寻址，基址 gmOffset_ * r0Dim_ 是唯一判定点
    op.PrepareInDy(local, 0, 0, 1);
    // UB 在子进程内，观测结果经共享 GM 映射回传父进程
    memcpy(observeOut, local.GetPhyAddr(), LOCAL_OBSERVE_BYTES);
}

// infer SplitR1：经成员张量 dyGm_ 读入判定基址（推理路径 is_training=false 时该模板生效）
static void BngGmOffsetInferSplitR1Kernel(GM_ADDR dy, GM_ADDR observeOut, GM_ADDR tiling)
{
    if (GetBlockIdx() != 1) {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(BatchNormGradInferTilingData, tilingDataIn, tiling);
    BNG_UT_FORCE_AIV();
    TPipe pipe;
    BatchNormGradInferDgammaDbetaSplitR1<half, float, 2> op(&pipe);
    op.Init(dy, dy, dy, dy, dy, dy, dy, dy, dy, &tilingDataIn);

    TBuf<TPosition::VECCALC> localBuf;
    pipe.InitBuffer(localBuf, 256);
    LocalTensor<half> local = localBuf.Get<half>();
    for (uint32_t i = 0; i < 64; i++) {
        local.SetValue(i, static_cast<half>(0.0f));
    }
    op.PrepareInDy(local, 0, 0, 1);
    memcpy(observeOut, local.GetPhyAddr(), LOCAL_OBSERVE_BYTES);
}

// 小步距对照 kernel：blockIdx == 1 的核经自定义 gm 拷入，验证 blockLen + stride 的块间寻址语义
static void BngGmOffsetSmallStrideKernel(GM_ADDR dy, GM_ADDR observeOut, GM_ADDR tiling)
{
    if (GetBlockIdx() != 1) {
        return;
    }
    GET_TILING_DATA_WITH_STRUCT(BatchNormGradRARFullLoadTilingData, tilingDataIn, tiling);
    BNG_UT_FORCE_AIV();
    TPipe pipe;
    BatchNormGradRARFullLoad<half, float, 2> op(&pipe);
    op.Init(dy, dy, dy, dy, dy, dy, dy, dy, dy, &tilingDataIn);

    TBuf<TPosition::VECCALC> localBuf;
    pipe.InitBuffer(localBuf, 256);
    LocalTensor<half> local = localBuf.Get<half>();
    for (uint32_t i = 0; i < 64; i++) {
        local.SetValue(i, static_cast<half>(0.0f));
    }
    GlobalTensor<half> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(dy));
    op.CopyInRAR(local, gm, 0, 0, 1);
    // UB 在子进程内，观测结果经共享 GM 映射回传父进程
    memcpy(observeOut, local.GetPhyAddr(), LOCAL_OBSERVE_BYTES);
}

TEST_F(batch_norm_grad_gm_offset_test, test_gm_base_offset_not_wrapped_in_uint32_domain)
{
    // r1=1（单块写即可判定基址，避开大跨距第二块）；r1*r0 == 4 元素满足 UB 全载约束
    const uint64_t gmBytes = (WRAP_STRIDE_ELEMS + HALF_BLOCK_ELEMS) * sizeof(half) + GM_TAIL_GUARD_BYTES;
    uint8_t* dx = nullptr;
    uint8_t* observeOut = nullptr;
    uint8_t* tiling = nullptr;
    if (!AllocSharedGm(gmBytes, sizeof(BatchNormGradRARFullLoadTilingData), &dx, &observeOut, &tiling)) {
        GTEST_SKIP() << "skip: cannot allocate " << gmBytes << " bytes sparse shared GM for the wrap-inducing "
                     << "base offset case";
    }
    FillHalfBlock(dx, 0, HALF_BLOCK_ELEMS, MARKER_HEAD);
    // 预填充远端判定页（提交物理页），旧代码回绕时不写此处、新代码写入 TAIL 标记
    FillHalfBlock(dx, WRAP_STRIDE_ELEMS, HALF_BLOCK_ELEMS, 0.0f);

    BatchNormGradRARFullLoadTilingData tilingData{};
    tilingData.baseTilingData.r1Dim = 1;
    tilingData.baseTilingData.aDim = WRAP_ADIM;
    tilingData.baseTilingData.r0Dim = WRAP_R0_DIM;
    tilingData.baseTilingData.rAlign = WRAP_R_ALIGN;
    tilingData.baseTilingData.blockNum = 2;
    tilingData.baseTilingData.tailBlockNum = 0;
    tilingData.baseTilingData.formerBlockDim = WRAP_FORMER_BLOCK_DIM;
    tilingData.baseTilingData.tailBlockDim = WRAP_FORMER_BLOCK_DIM;
    tilingData.binaryAddTilingData.binaryAddQuotient = 4096;
    tilingData.binaryAddTilingData.binaryAddk = 0;
    tilingData.binaryAddTilingData.binaryAddLastNum = 64;
    tilingData.formerUbDim = 1;
    tilingData.ubLoopOfFormerBlock = 1;
    tilingData.ubTailOfFormerBlock = 1;
    tilingData.ubLoopOfTailBlock = 1;
    tilingData.ubTailOfTailBlock = 1;
    *reinterpret_cast<BatchNormGradRARFullLoadTilingData*>(tiling) = tilingData;

    ICPU_RUN_KF(BngGmOffsetFullLoadKernel, 2, dx, dx, tiling);

    const half* gmBase = reinterpret_cast<const half*>(dx) + WRAP_STRIDE_ELEMS;
    EXPECT_GE(CountHalfValue(gmBase, HALF_BLOCK_ELEMS, MARKER_TAIL), 1)
        << "dxGm_ base offset lost: gmOffset_ * r0Dim_ still wrapped in uint32 domain";

    ReleaseSharedGm(dx, observeOut, tiling);
}

TEST_F(batch_norm_grad_gm_offset_test, test_split_r1_gm_base_offset_not_wrapped_in_uint32_domain)
{
    const uint64_t gmBytes = (WRAP_STRIDE_ELEMS + HALF_BLOCK_ELEMS) * sizeof(half) + GM_TAIL_GUARD_BYTES;
    uint8_t* dy = nullptr;
    uint8_t* observeOut = nullptr;
    uint8_t* tiling = nullptr;
    if (!AllocSharedGm(gmBytes, sizeof(BatchNormGradRARRecomputeTilingData), &dy, &observeOut, &tiling)) {
        GTEST_SKIP() << "skip: cannot allocate " << gmBytes << " bytes sparse shared GM for the wrap-inducing "
                     << "base offset case";
    }
    FillHalfBlock(dy, 0, HALF_BLOCK_ELEMS, MARKER_HEAD);
    // 远端判定页预置 TAIL 标记：新代码基址按 int64 落在此处并读回，旧代码回绕到头部只能读回 HEAD
    FillHalfBlock(dy, WRAP_STRIDE_ELEMS, HALF_BLOCK_ELEMS, MARKER_TAIL);

    BatchNormGradRARRecomputeTilingData tilingData{};
    tilingData.baseTilingData.r1Dim = 1;
    tilingData.baseTilingData.aDim = WRAP_ADIM;
    tilingData.baseTilingData.r0Dim = WRAP_R0_DIM;
    tilingData.baseTilingData.rAlign = WRAP_R_ALIGN;
    tilingData.baseTilingData.blockNum = 2;
    tilingData.baseTilingData.tailBlockNum = 0;
    tilingData.baseTilingData.formerBlockDim = WRAP_FORMER_BLOCK_DIM;
    tilingData.baseTilingData.tailBlockDim = WRAP_FORMER_BLOCK_DIM;
    tilingData.generalBinAddTilingData.binaryAddQuotient = 4096;
    tilingData.generalBinAddTilingData.binaryAddk = 0;
    tilingData.generalBinAddTilingData.binaryAddLastNum = 64;
    tilingData.ubRDimFactor = WRAP_R0_DIM; // nFactor_ = ubRDimFactor / r0Dim_ = 1，避免除零
    tilingData.ubRDimFactorAlign = WRAP_R0_DIM;
    tilingData.ubRDimLoopNum = 1;
    *reinterpret_cast<BatchNormGradRARRecomputeTilingData*>(tiling) = tilingData;

    ICPU_RUN_KF(BngGmOffsetSplitR1Kernel, 2, dy, observeOut, tiling);

    ExpectWrapObserved(observeOut);

    ReleaseSharedGm(dy, observeOut, tiling);
}

TEST_F(batch_norm_grad_gm_offset_test, test_infer_split_r1_gm_base_offset_not_wrapped_in_uint32_domain)
{
    const uint64_t gmBytes = (WRAP_STRIDE_ELEMS + HALF_BLOCK_ELEMS) * sizeof(half) + GM_TAIL_GUARD_BYTES;
    uint8_t* dy = nullptr;
    uint8_t* observeOut = nullptr;
    uint8_t* tiling = nullptr;
    if (!AllocSharedGm(gmBytes, sizeof(BatchNormGradInferTilingData), &dy, &observeOut, &tiling)) {
        GTEST_SKIP() << "skip: cannot allocate " << gmBytes << " bytes sparse shared GM for the wrap-inducing "
                     << "base offset case";
    }
    FillHalfBlock(dy, 0, HALF_BLOCK_ELEMS, MARKER_HEAD);
    FillHalfBlock(dy, WRAP_STRIDE_ELEMS, HALF_BLOCK_ELEMS, MARKER_TAIL);

    BatchNormGradInferTilingData tilingData{};
    tilingData.baseTilingData.r1Dim = 1;
    tilingData.baseTilingData.aDim = WRAP_ADIM;
    tilingData.baseTilingData.r0Dim = WRAP_R0_DIM;
    tilingData.baseTilingData.epsilon = 1e-5f;
    tilingData.blockNum = 2;
    tilingData.tailBlockNum = 0;
    tilingData.formerBlockDim = WRAP_FORMER_BLOCK_DIM;
    tilingData.tailBlockDim = WRAP_FORMER_BLOCK_DIM;
    tilingData.generalBinAddTilingData.binaryAddQuotient = 4096;
    tilingData.generalBinAddTilingData.binaryAddk = 0;
    tilingData.generalBinAddTilingData.binaryAddLastNum = 64;
    tilingData.ubRDimFactor = WRAP_R0_DIM; // nFactor_ = ubRDimFactor / r0Dim_ = 1，避免除零
    tilingData.ubRDimLoopNum = 1;
    *reinterpret_cast<BatchNormGradInferTilingData*>(tiling) = tilingData;

    ICPU_RUN_KF(BngGmOffsetInferSplitR1Kernel, 2, dy, observeOut, tiling);

    ExpectWrapObserved(observeOut);

    ReleaseSharedGm(dy, observeOut, tiling);
}

TEST_F(batch_norm_grad_gm_offset_test, test_copy_in_rar_small_stride_control)
{
    // (aDim - 1) * r0Dim = 64 元素 → srcStride = 128B；DataCopyPad 块间寻址 = blockLen + srcStride，
    // 第 2 个 r1 块源 = 头部 + 128B + 32B = 元素 80 处的 TAIL 标记
    constexpr int64_t smallADim = 5;
    const uint64_t tailBlockElems = 4 * TEST_R0_DIM + HALF_BLOCK_ELEMS;
    uint8_t* dy = nullptr;
    uint8_t* observeOut = nullptr;
    uint8_t* tiling = nullptr;
    if (!AllocSharedGm(1024, sizeof(BatchNormGradRARFullLoadTilingData), &dy, &observeOut, &tiling)) {
        GTEST_SKIP() << "skip: cannot allocate GM for the small stride control case";
    }
    FillHalfBlock(dy, 0, HALF_BLOCK_ELEMS, MARKER_HEAD);
    FillHalfBlock(dy, tailBlockElems, HALF_BLOCK_ELEMS, MARKER_TAIL);

    BatchNormGradRARFullLoadTilingData tilingData{};
    tilingData.baseTilingData.r1Dim = TEST_R1_DIM;
    tilingData.baseTilingData.aDim = smallADim;
    tilingData.baseTilingData.r0Dim = TEST_R0_DIM;
    tilingData.baseTilingData.rAlign = TEST_R_ALIGN;
    tilingData.baseTilingData.blockNum = 2;
    tilingData.baseTilingData.tailBlockNum = 0;
    tilingData.baseTilingData.formerBlockDim = 1;
    tilingData.baseTilingData.tailBlockDim = 1;
    tilingData.binaryAddTilingData.binaryAddQuotient = 4096;
    tilingData.binaryAddTilingData.binaryAddk = 0;
    tilingData.binaryAddTilingData.binaryAddLastNum = 64;
    tilingData.formerUbDim = 1;
    tilingData.ubLoopOfFormerBlock = 1;
    tilingData.ubTailOfFormerBlock = 1;
    tilingData.ubLoopOfTailBlock = 1;
    tilingData.ubTailOfTailBlock = 1;
    *reinterpret_cast<BatchNormGradRARFullLoadTilingData*>(tiling) = tilingData;

    ICPU_RUN_KF(BngGmOffsetSmallStrideKernel, 2, dy, observeOut, tiling);

    const half* localAddr = reinterpret_cast<const half*>(observeOut);
    EXPECT_GE(CountHalfValue(localAddr, LOCAL_OBSERVE_BYTES / sizeof(half), MARKER_HEAD), HALF_BLOCK_ELEMS)
        << "first r1 block missing";
    EXPECT_GE(CountHalfValue(localAddr, LOCAL_OBSERVE_BYTES / sizeof(half), MARKER_TAIL), HALF_BLOCK_ELEMS)
        << "second r1 block lost in small-stride control: harness layout assumption wrong";

    ReleaseSharedGm(dy, observeOut, tiling);
}
} // namespace
