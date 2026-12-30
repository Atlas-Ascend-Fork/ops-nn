/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Additional op_kernel UT cases for conv2d_v2, complementing test_conv2d_v2.cpp:
//  - the non-folded (InnerBatchMode=0) base weight-partload / fm-partload processors;
//  - the CinSplit small-kernel pipeline (never selected by the shared NCHW entry, so it
//    is driven directly with a handcrafted M-mode tiling, like the existing folded
//    pipeline cases);
//  - the base full-load processor (InnerBatch=0) for both 1x1 and 3x3.
// These are pure CPU-simulation smoke/execution-coverage cases: they assert the kernel
// completes without crashing or deadlocking (output values are not checked, matching the
// existing ICPU cases).
#include <iostream>
#include <vector>
#include <numeric>
#include <functional>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "version/asc_devkit_version.h"
#include "conv2d_v2_tiling_def.h"

#ifndef CONV_KERNEL
#include "conv2d_v2/conv2d_v2.cpp"
#define CONV_KERNEL
#endif

constexpr uint8_t EXTRA_FP16_SIZE = 2;
constexpr uint32_t EXTRA_DIM2 = 2;
constexpr uint32_t EXTRA_DIM3 = 3;
constexpr uint32_t EXTRA_SIZE_1K = 1024;
constexpr uint32_t EXTRA_NUM_16 = 16;

class Conv2DV2KernelExtraTest : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};
namespace {
struct ConvShapeExtra {
    uint64_t shape;
    uint64_t pad1;
    uint64_t pad2;
    uint64_t dilation;
    uint64_t stride;
    uint64_t kernelSize;
};

struct TilingInputExtra {
    std::vector<uint64_t> inputShape;
    std::vector<uint64_t> weightShape;
    std::vector<uint64_t> outputShape;
    std::vector<uint64_t> pads;
    std::vector<uint64_t> strides;
    std::vector<uint64_t> dilations;
};

uint64_t CalcOutputShapeExtra(const ConvShapeExtra& convShape)
{
    return ((convShape.shape + convShape.pad1 + convShape.pad2 - convShape.dilation * (convShape.kernelSize - 1) - 1) /
                convShape.stride +
            1);
}

size_t VectorReduceMulExtra(const std::vector<uint64_t>& vec)
{
    return std::accumulate(std::begin(vec), std::end(vec), 1, std::multiplies<size_t>());
}

void SetConv2dRunInfoExtra(Conv2DTilingData* tiling, const TilingInputExtra& tilingInput)
{
    std::vector<uint64_t> inputShape = tilingInput.inputShape;
    std::vector<uint64_t> weightShape = tilingInput.weightShape;
    std::vector<uint64_t> outputShape = tilingInput.outputShape;
    std::vector<uint64_t> pads = tilingInput.pads;
    std::vector<uint64_t> strides = tilingInput.strides;
    std::vector<uint64_t> dilations = tilingInput.dilations;
    tiling->hin = inputShape[EXTRA_DIM2];
    tiling->win = inputShape[EXTRA_DIM3];
    tiling->hout = outputShape[EXTRA_DIM2];
    tiling->wout = outputShape[EXTRA_DIM3];
    tiling->batch = inputShape[0];
    tiling->cin = inputShape[1];
    tiling->cout = weightShape[0];
    tiling->kh = weightShape[EXTRA_DIM2];
    tiling->kw = weightShape[EXTRA_DIM3];
    tiling->batchDim = 1;
    tiling->groupDim = 1;
    tiling->nDim = 1;
    tiling->hoDim = 1;
    tiling->woDim = 1;
    tiling->strideH = strides[0];
    tiling->strideW = strides[1];
    tiling->dilationH = dilations[0];
    tiling->dilationW = dilations[1];
    tiling->padTop = pads[0];
    tiling->padLeft = pads[EXTRA_DIM2];
    tiling->groups = 1;
    tiling->enlarge = 0;
    tiling->cinOpt = 0;
    tiling->coutOpt = 0;
    tiling->groupOpt = 0;
    tiling->hasBias = 0;
}

void SetConv2dApiPartOneExtra(Conv2DTilingData* tiling, const TilingInputExtra& tilingInput)
{
    std::vector<uint64_t> inputShape = tilingInput.inputShape;
    std::vector<uint64_t> weightShape = tilingInput.weightShape;
    std::vector<uint64_t> outputShape = tilingInput.outputShape;
    tiling->orgHi = inputShape[EXTRA_DIM2];
    tiling->orgWi = inputShape[EXTRA_DIM3];
    tiling->orgHo = outputShape[EXTRA_DIM2];
    tiling->orgWo = outputShape[EXTRA_DIM3];
    tiling->singleCoreBatch = inputShape[0];
    tiling->singleCoreHo = outputShape[EXTRA_DIM2] * outputShape[EXTRA_DIM3];
    tiling->singleCoreWo = outputShape[EXTRA_DIM3];
    tiling->orgCi = inputShape[1];
    tiling->orgCo = weightShape[0];
    tiling->singleCoreCi = inputShape[1];
    tiling->singleCoreCo = weightShape[0];
    tiling->hoL1 = EXTRA_NUM_16;
    tiling->woL1 = 0;
    tiling->orgHixWi = inputShape[EXTRA_DIM2] * inputShape[EXTRA_DIM3];
    tiling->kernelHxkernelW = weightShape[EXTRA_DIM2] * weightShape[EXTRA_DIM3];
    tiling->kernelHxkernelWxkernelD = weightShape[EXTRA_DIM2] * weightShape[EXTRA_DIM3];
    uint64_t kL1 = tiling->singleCoreCi * tiling->kernelHxkernelW;
    tiling->kAL1 = kL1;
    tiling->kBL1 = kL1;
    tiling->nBL1 = EXTRA_NUM_16;
    tiling->hoL0 = EXTRA_NUM_16;
    tiling->woL0 = 0;
    tiling->kL0 = EXTRA_NUM_16;
    tiling->nL0 = EXTRA_NUM_16;
    tiling->pBufferFlag = 0;
    tiling->groups = 1;
    tiling->enlarge = 0;
    tiling->singleCoreGroups = 0;
    tiling->singleCoreGroupOpt = 0;
    tiling->bUbNStep = 0;
    tiling->bUbKStep = 0;
    tiling->multiNBL1 = 1;
    tiling->cinAInCore = tiling->kAL1 / tiling->kernelHxkernelW;
    tiling->cinATailInCore = tiling->cinAInCore;
    tiling->cinBInCore = tiling->kBL1 / tiling->kernelHxkernelW;
    tiling->cinBTailInCore = tiling->cinBInCore;
    tiling->aL1SpaceSize = tiling->cinAInCore * tiling->orgHixWi * EXTRA_FP16_SIZE;
}

void SetConv2dApiPartTwoExtra(Conv2DTilingData* tiling, const TilingInputExtra& tilingInput)
{
    std::vector<uint64_t> weightShape = tilingInput.weightShape;
    std::vector<uint64_t> pads = tilingInput.pads;
    std::vector<uint64_t> strides = tilingInput.strides;
    std::vector<uint64_t> dilations = tilingInput.dilations;
    tiling->mStep = EXTRA_NUM_16;
    tiling->kStep = 1;
    tiling->nStep = 1;
    tiling->fmapKStride = 1;
    tiling->weightKStride = 1;
    tiling->cinOffsetBlockInGM = tiling->kAL1 / tiling->kernelHxkernelW * tiling->orgHixWi;
    tiling->coutOffsetBlock = (tiling->orgCi / tiling->groups) * tiling->kernelHxkernelW;
    tiling->nL1DivBlockSize = tiling->nBL1 / 16;
    tiling->kernelH = weightShape[EXTRA_DIM2];
    tiling->kernelW = weightShape[EXTRA_DIM3];
    tiling->strideH = strides[0];
    tiling->strideW = strides[1];
    tiling->dilationH = dilations[0];
    tiling->dilationW = dilations[1];
    tiling->padTop = pads[0];
    tiling->padBottom = pads[1];
    tiling->padLeft = pads[EXTRA_DIM2];
    tiling->padRight = pads[EXTRA_DIM3];
    tiling->iterateMNOrder = 0;
    tiling->biasFullLoadFlag = 1;
    tiling->fixpParamsFullLoadFlag = 1;
    tiling->hf32Enable = 0;
    tiling->hf32TransMode = 0;
    tiling->hasBias = 0;
    tiling->hasScale = 0;
    tiling->dualOutput = 0;
    tiling->quantMode0 = 0;
    tiling->reluMode0 = 0;
    tiling->clipMode0 = 0;
    tiling->quantMode1 = 0;
    tiling->reluMode1 = 0;
    tiling->clipMode1 = 0;
    tiling->offsetx = 0;
    tiling->roundMode = 0;
}

void SetUnionDataXtExtra(Conv2DTilingData* tiling)
{
    uint64_t xt = 0;
    xt |= static_cast<uint64_t>(tiling->strideW & 0x3f);
    xt |= (static_cast<uint64_t>(tiling->strideH & 0x3f) << 6);
    xt |= (static_cast<uint64_t>(tiling->kw & 0xff) << 12);
    xt |= (static_cast<uint64_t>(tiling->kh & 0xff) << 20);
    xt |= (static_cast<uint64_t>(tiling->dilationW & 0xff) << 28);
    xt |= (static_cast<uint64_t>(tiling->dilationH & 0xff) << 36);
    xt |= ((static_cast<uint64_t>(tiling->kw) & 0x100) >> 8) << 44;
    xt |= ((static_cast<uint64_t>(tiling->kh) & 0x100) >> 8) << 45;
    tiling->unionDataXt = xt;
}

void SetTilingDataExtra(Conv2DTilingData* tiling, const TilingInputExtra& tilingInput)
{
    SetConv2dRunInfoExtra(tiling, tilingInput);
    SetConv2dApiPartOneExtra(tiling, tilingInput);
    SetConv2dApiPartTwoExtra(tiling, tilingInput);
    SetUnionDataXtExtra(tiling);
}

// Shared allocation/free helper for the direct-pipeline cases.
struct KernelBuffers {
    uint8_t* input = nullptr;
    uint8_t* weight = nullptr;
    uint8_t* output = nullptr;
    uint8_t* workspace = nullptr;
    uint8_t* tiling = nullptr;
    size_t workspaceSize = EXTRA_SIZE_1K * EXTRA_SIZE_1K * EXTRA_NUM_16;

    KernelBuffers(size_t inputBytes, size_t weightBytes, size_t outputBytes, size_t tilingBytes)
    {
        input = static_cast<uint8_t*>(AscendC::GmAlloc(inputBytes));
        weight = static_cast<uint8_t*>(AscendC::GmAlloc(weightBytes));
        output = static_cast<uint8_t*>(AscendC::GmAlloc(outputBytes));
        workspace = static_cast<uint8_t*>(AscendC::GmAlloc(workspaceSize));
        tiling = static_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));
        memset(workspace, 0, workspaceSize);
        memset(tiling, 0, tilingBytes);
        memset(output, 0xAA, outputBytes);
    }
    KernelBuffers(const KernelBuffers&) = delete;
    KernelBuffers& operator=(const KernelBuffers&) = delete;
    KernelBuffers(KernelBuffers&& o) noexcept
        : input(o.input),
          weight(o.weight),
          output(o.output),
          workspace(o.workspace),
          tiling(o.tiling),
          workspaceSize(o.workspaceSize)
    {
        o.input = o.weight = o.output = o.workspace = o.tiling = nullptr;
    }
    ~KernelBuffers()
    {
        AscendC::GmFree(input);
        AscendC::GmFree(weight);
        AscendC::GmFree(output);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
    }
};

// Base (non-folded) WeightPartloadProcessor: FRACTAL_Z weight, SPLIT fmap load.
// Tiling mirrors the existing folded weight-partload runtime cases, with innerBatch=1
// so the non-folded processor is selected.
template <bool Is3x3>
void RunBaseWeightPartload()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 18;
    const uint64_t ci = 64;
    const uint64_t hi = 7;
    const uint64_t wi = 7;
    const uint64_t co = 32;
    const uint64_t kh = Is3x3 ? 3 : 1;
    const uint64_t kw = kh;
    const uint64_t pad = Is3x3 ? 1 : 0;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t k1 = ((ci + 15) / 16 * 16) * kh * kw / 16;
    size_t n1 = (co + 15) / 16;
    size_t weightBytes = k1 * n1 * EXTRA_NUM_16 * EXTRA_NUM_16 * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    const uint64_t kBlk = Is3x3 ? 288 : 32;
    td->singleCoreBatch = batch;
    td->innerBatch = 1;
    td->singleCoreHo = ho * wo;
    td->hoL1 = static_cast<uint32_t>(ho * wo);
    td->hoL0 = static_cast<uint32_t>(ho * wo);
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(kBlk);
    td->kBL1 = static_cast<uint32_t>(kBlk);
    td->nBL1 = static_cast<uint32_t>(co);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 27; // AL1_DB(bit3) + BL1_DB(bit4) + L0A/L0B PP
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->groupDim = 1;
    td->groups = 1;
    td->groupOpt = 0;
    td->enlarge = 0;
    td->cinOpt = 0;
    td->coutOpt = 0;
    td->multiNBL1 = 1;

    auto wp_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                      GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::WeightPartloadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false,
                                           small_conv::FmapLoadMode::SPLIT, false, Conv2DTilingData, 0>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(wp_func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

// Base (non-folded) FmPartloadProcessor: weight resident, fmap chunked over Cin.
// Reuses the tiling shape of the existing folded FM-partload runtime case with
// innerBatch=1 so the non-folded processor is selected.
void RunBaseFmPartload(bool is3x3)
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 5;
    // 3x3 keeps ci small enough that the fully-resident weight fits in L1 (with
    // ci=1024 the 3x3 weight exceeds L1 and the handcrafted tiling aborts).
    const uint64_t ci = is3x3 ? 128 : 1024;
    const uint64_t hi = 7;
    const uint64_t wi = 7;
    const uint64_t co = 32;
    const uint64_t kh = is3x3 ? 3 : 1;
    const uint64_t kw = kh;
    const uint64_t pad = is3x3 ? 1 : 0;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t k1 = ((ci + 15) / 16 * 16) * kh * kw / 16;
    size_t n1 = (co + 15) / 16;
    size_t weightBytes = k1 * n1 * EXTRA_NUM_16 * EXTRA_NUM_16 * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = static_cast<uint32_t>(batch);
    td->innerBatch = 1;
    td->singleCoreHo = ho * wo;
    td->hoL1 = static_cast<uint32_t>(ho * wo);
    td->hoL0 = static_cast<uint32_t>(ho * wo);
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(is3x3 ? 288 : 64); // < full K, so fmap is chunked
    td->kBL1 = static_cast<uint32_t>((ci + 15) / 16 * 16);
    td->nBL1 = static_cast<uint32_t>(co);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 11; // AL1_DB(bit3) + L0A/L0B PP; BL1 single
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->groupDim = 1;
    td->groups = 1;
    td->groupOpt = 0;
    td->enlarge = 0;
    td->cinOpt = 0;
    td->coutOpt = 0;
    td->multiNBL1 = 1;
    td->aL1SpaceSize = static_cast<uint32_t>(((static_cast<uint64_t>(ho) * wo * td->kAL1 * EXTRA_FP16_SIZE + 31) / 32) *
                                             32);

    auto fm_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                      GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::FmPartloadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false, false,
                                       Conv2DTilingData, 0>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(fm_func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

// CinSplit small-kernel pipeline (M-mode): fmap streams through a two-buffer L1
// ping-pong while the weight is loaded per cin block. The shared NCHW entry only
// selects this pipeline for FRACTAL_Z weights with runtime innerBatch==1, so drive
// the pipeline directly. Two batches and two spatial chunks exercise the batch loop
// and the cross-chunk prefetch path.
void RunCinSplitPipeline()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 2;
    // ci=128 keeps the per-cin-block weight list well inside L1; larger ci makes the
    // full-K weight buffer overflow the simulated L1 and trips a LocalTensor assert.
    const uint64_t ci = 128;
    const uint64_t hi = 7;
    const uint64_t wi = 7;
    const uint64_t co = 32;
    const uint64_t kh = 3;
    const uint64_t kw = 3;
    const uint64_t pad = 1;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t k1 = ((ci + 15) / 16 * 16) * kh * kw / 16;
    size_t n1 = (co + 15) / 16;
    size_t weightBytes = k1 * n1 * EXTRA_NUM_16 * EXTRA_NUM_16 * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = static_cast<uint32_t>(batch);
    td->innerBatch = 1;
    td->singleCoreHo = ho * wo;
    td->hoL1 = static_cast<uint32_t>(ho * wo);
    td->hoL0 = 24; // split M (49) into 24 + 24 + 1 chunks
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(ci * kh * kw);
    td->kBL1 = static_cast<uint32_t>(ci * kh * kw);
    td->nBL1 = static_cast<uint32_t>(co);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = 64;
    td->pBufferFlag = 11; // AL1_DB(bit3) + L0A/L0B PP
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->groupDim = 1;
    td->groups = 1;
    td->groupOpt = 0;
    td->enlarge = 0;
    td->cinOpt = 0;
    td->coutOpt = 0;
    td->multiNBL1 = 1;
    td->aL1SpaceSize = static_cast<uint32_t>(ho * wo * ci * EXTRA_FP16_SIZE);

    auto cin_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                       GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::CinSplitPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false, false,
                                     Conv2DTilingData>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(cin_func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

// Base FullLoadProcessor (InnerBatch=SINGLE): directly drives the base full-load
// processor (the shared NCHW entry only compiles it for InnerBatch=1/2 folded keys).
template <int8_t InnerBatchMode>
void RunBaseFullLoad()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 8;
    const uint64_t ci = 64;
    const uint64_t hi = 7;
    const uint64_t wi = 7;
    const uint64_t co = 64;
    const uint64_t kh = 3;
    const uint64_t kw = 3;
    const uint64_t pad = 1;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t weightBytes = VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = static_cast<uint32_t>(batch);
    td->innerBatch = static_cast<uint32_t>(InnerBatchMode);
    td->singleCoreHo = ho * wo;
    td->hoL1 = static_cast<uint32_t>(ho * wo);
    td->hoL0 = static_cast<uint32_t>(ho * wo);
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(ci * kh * kw);
    td->kBL1 = static_cast<uint32_t>(ci * kh * kw);
    td->nBL1 = static_cast<uint32_t>(co);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 27;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->groupDim = 1;
    td->groups = 1;
    td->groupOpt = 0;
    td->enlarge = 0;
    td->cinOpt = 0;
    td->coutOpt = 0;
    td->multiNBL1 = 1;

    auto fl_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                      GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::FullLoadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false,
                                     InnerBatchMode, Conv2DTilingData>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(fl_func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}
} // namespace

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_base_weight_partload_1x1) { RunBaseWeightPartload<false>(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_base_weight_partload_3x3) { RunBaseWeightPartload<true>(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_base_fm_partload_1x1) { RunBaseFmPartload(false); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_base_fm_partload_3x3) { RunBaseFmPartload(true); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_cin_split_pipeline) { RunCinSplitPipeline(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_base_full_load_3x3) { RunBaseFullLoad<0>(); }

namespace {
// ASWT path: M-mode with tiling.mWindows != 0 makes Conv2dBase take the ASWT
// task-splitting path (GetASWTMTile / SetASWTTile / Conv2dASWTKernelImpl /
// IterateSingleTile) instead of the regular Conv2dKernelImpl.
void RunAsWtKernel()
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 1;
    const uint64_t ci = 16;
    const uint64_t hi = 16;
    const uint64_t wi = 16;
    const uint64_t co = 16;
    const uint64_t kh = 1;
    const uint64_t kw = 1;
    const uint64_t ho = hi;
    const uint64_t wo = wi;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {0, 0, 0, 0};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t weightBytes = VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    // mTile = min(singleCoreHo=256, hoL1=64) = 64 -> totalM 256 splits into 4 ASWT tasks.
    td->hoL1 = 64;
    td->hoL0 = 16;
    td->mWindows = 1;
    td->innerBatch = 1; // ASWT divides batch by innerBatch; must be non-zero
    td->singleCoreBatch = 1;
    td->singleCoreHo = ho * wo;
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(ci * kh * kw);
    td->kBL1 = static_cast<uint32_t>(ci * kh * kw);
    td->nBL1 = static_cast<uint32_t>(co);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 0;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->groupDim = 1;

    auto aswt_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                        GM_ADDR tilingAddr) {
        ::conv2dv2<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, bias, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(aswt_func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

// Base Conv2dBase in HW output order (OutputOrder=0): exercises the HW-mode
// partition/start-address branches and the HW-mode iterate/instr common headers.
void RunHwModeBaseKernel()
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 1;
    const uint64_t ci = 16;
    const uint64_t hi = 16;
    const uint64_t wi = 16;
    const uint64_t co = 16;
    const uint64_t kh = 3;
    const uint64_t kw = 3;
    const uint64_t pad = 1;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t weightBytes = VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    // HW mode: single core owns the whole Ho x Wo output plane; L1/L0 windows are
    // full-plane so every direction has exactly one iteration.
    td->singleCoreHo = ho;
    td->singleCoreWo = wo;
    td->hoL1 = static_cast<uint32_t>(ho);
    td->woL1 = static_cast<uint32_t>(wo);
    td->hoL0 = static_cast<uint32_t>(ho);
    td->woL0 = static_cast<uint32_t>(wo);
    td->hoDim = 1;
    td->woDim = 1;
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(ci * kh * kw);
    td->kBL1 = static_cast<uint32_t>(ci * kh * kw);
    td->nBL1 = static_cast<uint32_t>(co);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 0;
    td->innerBatch = 1;
    td->batchDim = 1;
    td->nDim = 1;
    td->groupDim = 1;

    auto hw_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                      GM_ADDR tilingAddr) {
        // OutputOrder=0 -> HW_MODE.
        ::conv2dv2<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, bias, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(hw_func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

// Bias with biasFullLoadFlag=0: biases are loaded into L1 lazily instead of being
// full-loaded before the main loop; exercises the deferred bias path in the common
// iterate/instr code.
void RunBiasNonFullLoadKernel()
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 1;
    const uint64_t ci = 16;
    const uint64_t hi = 16;
    const uint64_t wi = 16;
    const uint64_t co = 16;
    const uint64_t kh = 1;
    const uint64_t kw = 1;
    const uint64_t ho = hi;
    const uint64_t wo = wi;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t weightBytes = VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE;
    size_t biasBytes = co * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));
    uint8_t* bias = static_cast<uint8_t*>(AscendC::GmAlloc(biasBytes));
    memset(bias, 0, biasBytes);

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, {0, 0, 0, 0}, {1, 1}, {1, 1}};
    SetTilingDataExtra(td, tilingInput);
    td->hasBias = 1;
    td->biasFullLoadFlag = 0;
    td->singleCoreBatch = 1;
    td->singleCoreHo = ho * wo;
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(ci * kh * kw);
    td->kBL1 = static_cast<uint32_t>(ci * kh * kw);
    td->nBL1 = static_cast<uint32_t>(co);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->hoL1 = EXTRA_NUM_16;
    td->hoL0 = EXTRA_NUM_16;
    td->pBufferFlag = 0;
    td->innerBatch = 1;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->groupDim = 1;

    auto bias_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR biasAddr, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                        GM_ADDR tilingAddr) {
        ::conv2dv2<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, biasAddr, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(bias_func, numBlocks, buf.input, buf.weight, bias, nullptr, buf.output, buf.workspace, buf.tiling);
    AscendC::GmFree(bias);
}

// Multi-K iteration: 3x3 with K=1152 split into kAL1=kBL1=576 so the K loop runs
// two L1 blocks and multiple L0 blocks (kAL1Tail/kBL1Tail/kL0Tail, ping-pong flags).
void RunMultiKKernel()
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 1;
    const uint64_t ci = 128;
    const uint64_t hi = 16;
    const uint64_t wi = 16;
    const uint64_t co = 32;
    const uint64_t kh = 3;
    const uint64_t kw = 3;
    const uint64_t pad = 1;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t weightBytes = VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    const uint64_t fullK = ci * kh * kw; // 1152
    td->singleCoreBatch = 1;
    td->singleCoreHo = ho * wo;
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(fullK / 2);
    td->kBL1 = static_cast<uint32_t>(fullK / 2);
    td->nBL1 = static_cast<uint32_t>(co);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->hoL1 = EXTRA_NUM_16;
    td->hoL0 = EXTRA_NUM_16;
    td->pBufferFlag = 12; // cl0_db(bit2) + AL1 db(bit3)
    td->innerBatch = 1;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->groupDim = 1;
    td->cinAInCore = static_cast<uint32_t>(td->kAL1 / (kh * kw));
    td->cinATailInCore = td->cinAInCore;
    td->cinBInCore = td->cinAInCore;
    td->cinBTailInCore = td->cinAInCore;
    // SetTilingDataExtra computed this from the default full-K tiling; refresh it for the
    // split-K tiling so the second K block reads inside the fmap GM allocation.
    td->cinOffsetBlockInGM = td->cinAInCore * static_cast<uint32_t>(hi * wi);
    td->aL1SpaceSize = td->cinAInCore * static_cast<uint32_t>(hi * wi) * EXTRA_FP16_SIZE;

    auto multik_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                          GM_ADDR tilingAddr) {
        ::conv2dv2<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, bias, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(multik_func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}
} // namespace

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_aswt_mmode) { RunAsWtKernel(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_hw_mode_base) { RunHwModeBaseKernel(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_bias_non_fullload) { RunBiasNonFullLoadKernel(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_multi_k) { RunMultiKKernel(); }

namespace {
// HW-mode small-kernel variants: the same four small-case pipelines with
// IsHwMode=true. The shared NCHW entry only selects HW-mode for the base kernel,
// so drive each pipeline directly to cover the HwScheme partition/chunk code and
// the HW branches in the small-kernel loaders/processors.
struct HwTilingSpec {
    uint64_t batch;
    uint64_t ci;
    uint64_t hi;
    uint64_t wi;
    uint64_t co;
    uint64_t kh;
    uint64_t kw;
    uint64_t pad;
    uint64_t ho;
    uint64_t wo;
    uint64_t hoL0;
    uint64_t woL0;
    uint64_t kAL1;
    uint64_t kBL1;
    uint64_t nBL1;
    uint64_t kL0;
};

HwTilingSpec MakeHwSpec(uint64_t batch, uint64_t ci, uint64_t co, uint64_t kh, uint64_t kw, uint64_t hoL0,
                        uint64_t woL0, uint64_t kAL1)
{
    const uint64_t hi = 7;
    const uint64_t wi = 7;
    const uint64_t pad = (kh - 1) / 2;
    HwTilingSpec s;
    s.batch = batch;
    s.ci = ci;
    s.hi = hi;
    s.wi = wi;
    s.co = co;
    s.kh = kh;
    s.kw = kw;
    s.pad = pad;
    s.ho = hi + 2 * pad - kh + 1;
    s.wo = wi + 2 * pad - kw + 1;
    s.hoL0 = hoL0;
    s.woL0 = woL0;
    s.kAL1 = kAL1;
    s.kBL1 = ci * kh * kw;
    s.nBL1 = co;
    s.kL0 = 16;
    return s;
}

Conv2DTilingData* SetupHwTiling(const HwTilingSpec& s, KernelBuffers& buf, bool innerBatchOne)
{
    std::vector<uint64_t> inputShape = {s.batch, s.ci, s.hi, s.wi};
    std::vector<uint64_t> weightShape = {s.co, s.ci, s.kh, s.kw};
    std::vector<uint64_t> outputShape = {s.batch, s.co, s.ho, s.wo};
    std::vector<uint64_t> pads = {s.pad, s.pad, s.pad, s.pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};
    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = static_cast<uint32_t>(s.batch);
    td->innerBatch = innerBatchOne ? 1 : 0;
    td->singleCoreHo = static_cast<uint32_t>(s.ho);
    td->singleCoreWo = static_cast<uint32_t>(s.wo);
    td->hoL1 = static_cast<uint32_t>(s.ho);
    td->woL1 = static_cast<uint32_t>(s.wo);
    td->hoL0 = static_cast<uint32_t>(s.hoL0);
    td->woL0 = static_cast<uint32_t>(s.woL0);
    td->singleCoreCi = static_cast<uint32_t>(s.ci);
    td->singleCoreCo = static_cast<uint32_t>(s.co);
    td->kAL1 = static_cast<uint32_t>(s.kAL1);
    td->kBL1 = static_cast<uint32_t>(s.kBL1);
    td->nBL1 = static_cast<uint32_t>(s.nBL1);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = static_cast<uint32_t>(s.kL0);
    td->pBufferFlag = 27;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->woDim = 1;
    td->groupDim = 1;
    td->groups = 1;
    td->groupOpt = 0;
    td->enlarge = 0;
    td->cinOpt = 0;
    td->coutOpt = 0;
    td->multiNBL1 = 1;
    td->cinAInCore = static_cast<uint32_t>(s.kAL1 / (s.kh * s.kw));
    td->cinATailInCore = td->cinAInCore;
    td->cinBInCore = static_cast<uint32_t>(s.kBL1 / (s.kh * s.kw));
    td->cinBTailInCore = td->cinBInCore;
    td->cinOffsetBlockInGM = td->cinAInCore * static_cast<uint32_t>(s.hi * s.wi);
    td->aL1SpaceSize = static_cast<uint32_t>(s.ho * s.wo * s.kAL1 * EXTRA_FP16_SIZE);
    return td;
}

KernelBuffers MakeHwBuffers(const HwTilingSpec& s)
{
    size_t inputBytes = s.batch * s.ci * s.hi * s.wi * EXTRA_FP16_SIZE;
    size_t weightBytes = s.co * s.ci * s.kh * s.kw * EXTRA_FP16_SIZE;
    size_t outputBytes = s.batch * s.co * s.ho * s.wo * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));
    memset(buf.tiling, 0, sizeof(Conv2DTilingData));
    return buf;
}

void RunFullLoadHwMode()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    HwTilingSpec s = MakeHwSpec(1, 64, 64, 3, 3, 7, 7, 64 * 9);
    KernelBuffers buf = MakeHwBuffers(s);
    Conv2DTilingData* td = SetupHwTiling(s, buf, true);
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::FullLoadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, true, 0,
                                     Conv2DTilingData>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

void RunWeightPartloadHwMode()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    // kAL1 = 288 < full K = 576 -> SPLIT fmap load with weight resident.
    HwTilingSpec s = MakeHwSpec(2, 64, 32, 3, 3, 7, 7, 288);
    KernelBuffers buf = MakeHwBuffers(s);
    Conv2DTilingData* td = SetupHwTiling(s, buf, true);
    (void)td;
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::WeightPartloadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, true,
                                           small_conv::FmapLoadMode::SPLIT, false, Conv2DTilingData, 0>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

void RunFmPartloadHwMode()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    HwTilingSpec s = MakeHwSpec(2, 128, 32, 3, 3, 7, 7, 288);
    KernelBuffers buf = MakeHwBuffers(s);
    Conv2DTilingData* td = SetupHwTiling(s, buf, true);
    (void)td;
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::FmPartloadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, true, false,
                                       Conv2DTilingData, 0>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

void RunCinSplitHwMode()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    // hoL0=4 splits the 7 Ho rows into 4+3 HW chunks to exercise cross-chunk prefetch.
    HwTilingSpec s = MakeHwSpec(2, 128, 32, 3, 3, 4, 7, 128 * 9);
    KernelBuffers buf = MakeHwBuffers(s);
    Conv2DTilingData* td = SetupHwTiling(s, buf, true);
    (void)td;
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::CinSplitPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, true, false,
                                     Conv2DTilingData>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}
} // namespace

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_hw_full_load) { RunFullLoadHwMode(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_hw_weight_partload) { RunWeightPartloadHwMode(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_hw_fm_partload) { RunFmPartloadHwMode(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_hw_cin_split) { RunCinSplitHwMode(); }

namespace {
// Multi-tile M-mode case: enables the M/N/H/W/batch iteration flags by using
// non-full-load template keys (fmapTiling=OTHER, weightTiling=OTHER, L1/L0
// ping-pong ALL_OPEN). The stock tests use <0,0,0,0,...>, which forces all
// has*IterFlag flags false and collapses every core to a single tile.
// Tiling: batch=2, cin=32, cout=32, 16x16 3x3 pad=1, hoL1=64, hoL0=32
// (4 M chunks x 2 L0 chunks), nBL1=16 (2 N chunks), kAL1=144 (2 L1 K chunks),
// bias full load. nFirst selects N-first vs M-first iterate order.
void RunMultiTileMMode(bool nFirst)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 2;
    const uint64_t ci = 32;
    const uint64_t hi = 16;
    const uint64_t wi = 16;
    const uint64_t co = 32;
    const uint64_t kh = 3;
    const uint64_t kw = 3;
    const uint64_t pad = 1;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    size_t weightBytes = VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE;
    size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    size_t biasBytes = co * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));
    uint8_t* bias = static_cast<uint8_t*>(AscendC::GmAlloc(biasBytes));
    memset(bias, 0, biasBytes);

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = static_cast<uint32_t>(batch);
    td->innerBatch = 1;
    td->singleCoreHo = static_cast<uint32_t>(ho * wo);
    td->singleCoreWo = static_cast<uint32_t>(wo);
    td->hoL1 = 64;
    td->hoL0 = 32;
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(ci * kh * kw / 2); // 144: 2 L1 K chunks
    td->kBL1 = static_cast<uint32_t>(ci * kh * kw / 2);
    td->nBL1 = 16;
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 12; // cl0_db(bit2) + AL1_db(bit3)
    td->iterateMNOrder = nFirst ? 1 : 0;
    td->hasBias = 1;
    td->biasFullLoadFlag = 1;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->woDim = 1;
    td->groupDim = 1;
    td->cinAInCore = static_cast<uint32_t>(td->kAL1 / (kh * kw));
    td->cinATailInCore = td->cinAInCore;
    td->cinBInCore = td->cinAInCore;
    td->cinBTailInCore = td->cinAInCore;
    td->cinOffsetBlockInGM = td->cinAInCore * static_cast<uint32_t>(hi * wi);
    td->aL1SpaceSize = td->cinAInCore * static_cast<uint32_t>(hi * wi) * EXTRA_FP16_SIZE;

    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR biasAddr, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        // fmapTiling=OTHER(2), weightTiling=OTHER(2), L1/L0 ping-pong=ALL_OPEN(3).
        ::conv2dv2<2, 2, 3, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, biasAddr, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, bias, nullptr, buf.output, buf.workspace, buf.tiling);
    AscendC::GmFree(bias);
}

// M-mode with disContinuous=1 (HWNC view over NCHW storage): exercises the
// disContinuous fmap start-address and HWNC LoadAL1 path in common/conv2d_v2.
void RunDisContinuousMMode()
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    std::vector<uint64_t> inputShape = {1, 16, 16, 16};
    std::vector<uint64_t> weightShape = {16, 16, 1, 1};
    std::vector<uint64_t> outputShape = {1, 16, 16, 16};
    std::vector<uint64_t> pads = {0, 0, 0, 0};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    KernelBuffers buf(VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE,
                      VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE,
                      VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE, sizeof(Conv2DTilingData));
    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = 1;
    td->innerBatch = 1;
    td->singleCoreHo = static_cast<uint32_t>(16 * 16);
    td->hoL1 = EXTRA_NUM_16;
    td->hoL0 = EXTRA_NUM_16;
    td->singleCoreCi = 16;
    td->singleCoreCo = 16;
    td->kAL1 = 16;
    td->kBL1 = 16;
    td->nBL1 = 16;
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 0;
    td->disContinuous = 1;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->groupDim = 1;

    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR biasAddr, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        ::conv2dv2<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, biasAddr, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

// HW-mode with disContinuous=1: exercises CalcStartAddrHWode HWNC offsets and
// the HW-mode HWNC LoadAL1 (LoadAL1DataInputHWNC / SetNd2NzIntriParamsInputHWNC).
void RunDisContinuousHWMode()
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t hi = 8;
    const uint64_t wi = 10;
    const uint64_t kh = 3;
    const uint64_t kw = 3;
    const uint64_t pad = 1;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;
    std::vector<uint64_t> inputShape = {1, 16, hi, wi};
    std::vector<uint64_t> weightShape = {16, 16, kh, kw};
    std::vector<uint64_t> outputShape = {1, 16, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};

    KernelBuffers buf(VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE,
                      VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE,
                      VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE, sizeof(Conv2DTilingData));
    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, {1, 1}, {1, 1}};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = 1;
    td->innerBatch = 1;
    td->singleCoreHo = static_cast<uint32_t>(ho);
    td->singleCoreWo = static_cast<uint32_t>(wo);
    td->hoL1 = static_cast<uint32_t>(ho);
    td->woL1 = static_cast<uint32_t>(wo);
    td->hoL0 = static_cast<uint32_t>(ho);
    td->woL0 = static_cast<uint32_t>(wo);
    td->singleCoreCi = 16;
    td->singleCoreCo = 16;
    td->kAL1 = 16 * kh * kw;
    td->kBL1 = 16 * kh * kw;
    td->nBL1 = 16;
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 0;
    td->disContinuous = 1;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->woDim = 1;
    td->groupDim = 1;

    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR biasAddr, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        // OutputOrder=0 -> HW_MODE.
        ::conv2dv2<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, biasAddr, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

// Null workspace: covers the early `if (workspace == nullptr) return;` guard in
// conv2d_v2.cpp (the single missed line in that file).
void RunNullWorkspace()
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    std::vector<uint64_t> inputShape = {1, 16, 16, 16};
    std::vector<uint64_t> weightShape = {16, 16, 1, 1};
    std::vector<uint64_t> outputShape = {1, 16, 16, 16};
    KernelBuffers buf(VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE,
                      VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE,
                      VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE, sizeof(Conv2DTilingData));
    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, {0, 0, 0, 0}, {1, 1}, {1, 1}};
    SetTilingDataExtra(td, tilingInput);

    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR biasAddr, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        ::conv2dv2<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, biasAddr, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, nullptr, buf.tiling);
}
} // namespace

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_multitile_mmode_nfirst) { RunMultiTileMMode(true); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_multitile_mmode_mfirst) { RunMultiTileMMode(false); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_discontinuous_mmode) { RunDisContinuousMMode(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_discontinuous_hwmode) { RunDisContinuousHWMode(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_null_workspace) { RunNullWorkspace(); }

namespace {
// Multi-tile HW-mode case: batch=2, cout=32 (2 N chunks), wo=14 with
// woL1=8/woL0=4 (3 Wo chunks incl. woL1SmallTail), hoL1=hoL0=8, K split into
// kAL1=kBL1=144 full K but 9 L0 K steps. Template flags are non-full-load so
// the HW iteration flags are enabled, covering both M-first and N-first HW
// iterate loops, multi-Wo left-pad offsets, wo small-tail and batch/N loops.
void RunMultiTileHWMode(bool nFirst)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 2;
    const uint64_t ci = 16;
    const uint64_t hi = 8;
    const uint64_t wi = 14;
    const uint64_t co = 32;
    const uint64_t kh = 3;
    const uint64_t kw = 3;
    const uint64_t pad = 1;
    const uint64_t ho = hi + 2 * pad - kh + 1;
    const uint64_t wo = wi + 2 * pad - kw + 1;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {co, ci, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, ho, wo};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    KernelBuffers buf(VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE,
                      VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE,
                      VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE, sizeof(Conv2DTilingData));
    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = static_cast<uint32_t>(batch);
    td->innerBatch = 1;
    td->singleCoreHo = static_cast<uint32_t>(ho);
    td->singleCoreWo = static_cast<uint32_t>(wo);
    td->hoL1 = static_cast<uint32_t>(ho);
    td->woL1 = 8;
    td->hoL0 = static_cast<uint32_t>(ho);
    td->woL0 = 4;
    td->singleCoreCi = static_cast<uint32_t>(ci);
    td->singleCoreCo = static_cast<uint32_t>(co);
    td->kAL1 = static_cast<uint32_t>(ci * kh * kw);
    td->kBL1 = static_cast<uint32_t>(ci * kh * kw);
    td->nBL1 = 16;
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 12;
    td->iterateMNOrder = nFirst ? 1 : 0;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->woDim = 1;
    td->groupDim = 1;

    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR biasAddr, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        // OutputOrder=0 -> HW_MODE; OTHER tiling keys + ALL_OPEN ping-pong.
        ::conv2dv2<2, 2, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, biasAddr, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}
} // namespace

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_multitile_hwmode_nfirst) { RunMultiTileHWMode(true); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_multitile_hwmode_mfirst) { RunMultiTileHWMode(false); }

namespace {
// Grouped (groups=2) small-kernel cases: the shared NCHW entry only selects the
// small-case pipelines for FRACTAL_Z weights, and the stock direct-pipeline tests
// all use groups=1. With groups=2 + singleCoreBatch=2 the group-axis loop,
// cross-group/cross-batch prefetch (MakeGpUnitPlan), weightNext reload and the
// per-group GM offsets in SetupGmTool are exercised for each pipeline.
// Shape: batch=2, cin=128 (64/group), cout=64 (32/group), 7x7 3x3 pad=1,
// singleCoreCi=64, singleCoreCo=32, hoL1=hoL0=49, nBL1=32, nL0=16, kL0=16.
struct GroupedShape {
    uint64_t batch = 2;
    uint64_t ci = 128;
    uint64_t hi = 7;
    uint64_t wi = 7;
    uint64_t co = 64;
    uint64_t kh = 3;
    uint64_t kw = 3;
    uint64_t pad = 1;
    uint64_t ho = 7;
    uint64_t wo = 7;
    uint64_t groups = 2;
    uint64_t ciPerGroup = 64;
    uint64_t coPerGroup = 32;
};

KernelBuffers MakeGroupedBuffers(const GroupedShape& s)
{
    size_t inputBytes = s.batch * s.ci * s.hi * s.wi * EXTRA_FP16_SIZE;
    size_t weightBytes = s.groups * s.coPerGroup * s.ciPerGroup * s.kh * s.kw * EXTRA_FP16_SIZE;
    size_t outputBytes = s.batch * s.co * s.ho * s.wo * EXTRA_FP16_SIZE;
    KernelBuffers buf(inputBytes, weightBytes, outputBytes, sizeof(Conv2DTilingData));
    memset(buf.tiling, 0, sizeof(Conv2DTilingData));
    return buf;
}

Conv2DTilingData* SetupGroupedTiling(Conv2DTilingData* td, const GroupedShape& s, uint64_t kAL1, uint64_t kBL1,
                                     uint32_t pBufferFlag = 27)
{
    std::vector<uint64_t> inputShape = {s.batch, s.ci, s.hi, s.wi};
    std::vector<uint64_t> weightShape = {s.co, s.ci, s.kh, s.kw};
    std::vector<uint64_t> outputShape = {s.batch, s.co, s.ho, s.wo};
    std::vector<uint64_t> pads = {s.pad, s.pad, s.pad, s.pad};
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, {1, 1}, {1, 1}};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = static_cast<uint32_t>(s.batch);
    td->innerBatch = 1;
    td->singleCoreHo = static_cast<uint32_t>(s.ho * s.wo);
    td->singleCoreWo = static_cast<uint32_t>(s.wo);
    td->hoL1 = static_cast<uint32_t>(s.ho * s.wo);
    td->hoL0 = static_cast<uint32_t>(s.ho * s.wo);
    td->singleCoreCi = static_cast<uint32_t>(s.ciPerGroup);
    td->singleCoreCo = static_cast<uint32_t>(s.coPerGroup);
    td->singleCoreGroups = static_cast<uint32_t>(s.groups);
    td->singleCoreGroupOpt = 0;
    td->groups = static_cast<uint32_t>(s.groups);
    td->groupOpt = 0;
    td->enlarge = 0;
    td->cinOpt = 0;
    td->coutOpt = 0;
    td->kAL1 = static_cast<uint32_t>(kAL1);
    td->kBL1 = static_cast<uint32_t>(kBL1);
    td->nBL1 = static_cast<uint32_t>(s.coPerGroup);
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = pBufferFlag; // default: AL1_DB + BL1_DB + L0A/L0B PP
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->woDim = 1;
    td->groupDim = 1;
    td->cinAInCore = static_cast<uint32_t>(kAL1 / (s.kh * s.kw));
    td->cinATailInCore = td->cinAInCore;
    td->cinBInCore = static_cast<uint32_t>(kBL1 / (s.kh * s.kw));
    td->cinBTailInCore = td->cinBInCore;
    td->cinOffsetBlockInGM = td->cinAInCore * static_cast<uint32_t>(s.hi * s.wi);
    td->aL1SpaceSize = static_cast<uint32_t>(s.ho * s.wo * kAL1 * EXTRA_FP16_SIZE);
    return td;
}

void RunGroupedFullLoad()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    GroupedShape s;
    KernelBuffers buf = MakeGroupedBuffers(s);
    Conv2DTilingData* td = SetupGroupedTiling(reinterpret_cast<Conv2DTilingData*>(buf.tiling), s,
                                              s.ciPerGroup * s.kh * s.kw, s.ciPerGroup * s.kh * s.kw);
    (void)td;
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::FullLoadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false, 0,
                                     Conv2DTilingData>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

void RunGroupedWeightPartload()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    GroupedShape s;
    KernelBuffers buf = MakeGroupedBuffers(s);
    // kAL1 = 288 < full K per group (576) -> SPLIT fmap load.
    Conv2DTilingData* td = SetupGroupedTiling(reinterpret_cast<Conv2DTilingData*>(buf.tiling), s,
                                              s.ciPerGroup * s.kh * s.kw / 2, s.ciPerGroup * s.kh * s.kw);
    (void)td;
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::WeightPartloadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false,
                                           small_conv::FmapLoadMode::SPLIT, false, Conv2DTilingData, 0>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

void RunGroupedFmPartload()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    GroupedShape s;
    KernelBuffers buf = MakeGroupedBuffers(s);
    Conv2DTilingData* td = SetupGroupedTiling(reinterpret_cast<Conv2DTilingData*>(buf.tiling), s,
                                              s.ciPerGroup * s.kh * s.kw / 2, s.ciPerGroup * s.kh * s.kw);
    (void)td;
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::FmPartloadPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false, false,
                                       Conv2DTilingData, 0>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

void RunGroupedCinSplit()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    GroupedShape s;
    KernelBuffers buf = MakeGroupedBuffers(s);
    Conv2DTilingData* td = SetupGroupedTiling(reinterpret_cast<Conv2DTilingData*>(buf.tiling), s,
                                              s.ciPerGroup * s.kh * s.kw, s.ciPerGroup * s.kh * s.kw);
    (void)td;
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::CinSplitPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false, false,
                                     Conv2DTilingData>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}
} // namespace

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_grouped_full_load) { RunGroupedFullLoad(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_grouped_weight_partload) { RunGroupedWeightPartload(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_grouped_fm_partload) { RunGroupedFmPartload(); }

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_grouped_cin_split) { RunGroupedCinSplit(); }

// Grouped CinSplit with AL1 double-buffer off (pBufferFlag bit3 cleared): the
// single-A1 prefetch is issued after RunKL0Loop and re-bases fmapGm for the
// cross-group/cross-batch next unit (cin_split_processor.h single-A1 leg).
void RunGroupedCinSplitNoAl1Db()
{
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    const uint64_t numBlocks = 1;
    GroupedShape s;
    KernelBuffers buf = MakeGroupedBuffers(s);
    // 19 = BL1_DB(16) + L0A/L0B PP(3); AL1_DB(8) off.
    Conv2DTilingData* td = SetupGroupedTiling(reinterpret_cast<Conv2DTilingData*>(buf.tiling), s,
                                              s.ciPerGroup * s.kh * s.kw, s.ciPerGroup * s.kh * s.kw, 19);
    (void)td;
    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        const Conv2DTilingData* t = reinterpret_cast<const Conv2DTilingData*>(tilingAddr);
        small_conv::CinSplitPipeline<half, half, half, half, half, false, false, ConvFormat::FRACTAL_Z, false, false,
                                     Conv2DTilingData>
            op;
        op(*t, x, filter, bias, y, nullptr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_grouped_cin_split_no_al1db) { RunGroupedCinSplitNoAl1Db(); }

namespace {
// 2D ORI_GROUP_CONV (GroupType=1): groups=2, cin=cout=16 (8 per group),
// 8x8 3x3 pad=1. Drives GroupConv2d (conv2d_v2_group.h) +
// ConvGroupCommon::ConvKernelImplOriGroup for the 2D kernel entry.
void RunOriGroup2D()
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t batch = 1;
    const uint64_t ci = 16;
    const uint64_t hi = 8;
    const uint64_t wi = 8;
    const uint64_t co = 16;
    const uint64_t kh = 3;
    const uint64_t kw = 3;
    const uint64_t pad = 1;
    const uint64_t hout = hi + 2 * pad - kh + 1;
    const uint64_t wout = wi + 2 * pad - kw + 1;
    const uint64_t groups = 2;
    const uint64_t ciPerGroup = ci / groups;
    const uint64_t coPerGroup = co / groups;

    std::vector<uint64_t> inputShape = {batch, ci, hi, wi};
    std::vector<uint64_t> weightShape = {groups, coPerGroup, ciPerGroup, kh, kw};
    std::vector<uint64_t> outputShape = {batch, co, hout, wout};
    std::vector<uint64_t> pads = {pad, pad, pad, pad};

    // Hand tiling for the 2D group path aligns K to 16, so the kernel may read
    // up to 16 channels per group from the 8-channel group slice. Allocate loose
    // buffers (smoke coverage only; values are not checked).
    KernelBuffers buf(VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE * 4,
                      VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE * 8,
                      VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE * 4, sizeof(Conv2DTilingData));
    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(buf.tiling);
    TilingInputExtra tilingInput = {inputShape, {co, ciPerGroup, kh, kw}, outputShape, pads, {1, 1}, {1, 1}};
    SetTilingDataExtra(td, tilingInput);
    td->singleCoreBatch = static_cast<uint32_t>(batch);
    td->innerBatch = 1;
    td->singleCoreHo = static_cast<uint32_t>(hout * wout);
    td->hoL1 = EXTRA_NUM_16;
    td->hoL0 = EXTRA_NUM_16;
    td->singleCoreCi = static_cast<uint32_t>(ciPerGroup);
    td->singleCoreCo = static_cast<uint32_t>(coPerGroup);
    td->singleCoreGroups = static_cast<uint32_t>(groups);
    td->singleCoreGroupOpt = 0;
    td->groups = static_cast<uint32_t>(groups);
    td->groupOpt = 0;
    td->enlarge = 0;
    td->cinOpt = 0;
    td->coutOpt = 0;
    td->kAL1 = static_cast<uint32_t>(EXTRA_NUM_16 * kh * kw);
    td->kBL1 = static_cast<uint32_t>(EXTRA_NUM_16 * kh * kw);
    td->nBL1 = EXTRA_NUM_16;
    td->nL0 = EXTRA_NUM_16;
    td->kL0 = EXTRA_NUM_16;
    td->pBufferFlag = 0;
    td->batchDim = 1;
    td->nDim = 1;
    td->hoDim = 1;
    td->woDim = 1;
    td->groupDim = 1;
    td->cinAInCore = static_cast<uint32_t>(td->kAL1 / (kh * kw));
    td->cinATailInCore = td->cinAInCore;
    td->cinBInCore = td->cinAInCore;
    td->cinBTailInCore = td->cinAInCore;
    td->cinOffsetBlockInGM = td->cinAInCore * static_cast<uint32_t>(hi * wi);
    td->aL1SpaceSize = td->cinAInCore * static_cast<uint32_t>(hi * wi) * EXTRA_FP16_SIZE;

    auto func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR biasAddr, GM_ADDR offset_w, GM_ADDR y, GM_ADDR ws,
                   GM_ADDR tilingAddr) {
        // GroupType=1 -> GroupConv2d (ORI_GROUP_CONV).
        ::conv2dv2<0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, biasAddr, offset_w, y, ws, tilingAddr);
    };
    ICPU_RUN_KF(func, numBlocks, buf.input, buf.weight, nullptr, nullptr, buf.output, buf.workspace, buf.tiling);
}
} // namespace

TEST_F(Conv2DV2KernelExtraTest, conv2dv2_extra_origroup_2d) { RunOriGroup2D(); }
