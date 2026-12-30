/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Additional extend_conv2d op_kernel UT cases: the stock test runs a single
// half/NO_QUANT/NO_RELU/no-dual-output case. These cases drive the extend-specific
// fixpipe feature set through Conv2dBase + conv/common:
//   - dual output (y0 + y1)
//   - scalar / vector quant (scale0/scale1) and scalar / vector relu (reluWeight0/1)
//   - bias full-load vs non-full-load
//   - fixpParamsFullLoadFlag on/off (scale/relu L1 full-load vs per-N-tile load)
// All cases are execution/smoke coverage (output values are not checked).
#include <iostream>
#include <vector>
#include <numeric>
#include <functional>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "version/asc_devkit_version.h"
#include "extend_conv2d_tiling_def.h"

#ifndef CONV_KERNEL
#include "extend_conv2d/extend_conv2d.cpp"
#define CONV_KERNEL
#endif

constexpr uint8_t EXTRA_FP16_SIZE = 2;
constexpr uint32_t EXTRA_DIM2 = 2;
constexpr uint32_t EXTRA_DIM3 = 3;
constexpr uint32_t EXTRA_SIZE_1K = 1024;
constexpr uint32_t EXTRA_NUM_16 = 16;

class ExtendConv2DKernelExtraTest : public testing::Test {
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
    tiling->kernelHxkernelWxkernelD = tiling->kernelHxkernelW;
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
    tiling->aL1SpaceSize = tiling->cinAInCore * tiling->orgHixWi * EXTRA_FP16_SIZE;
    tiling->cinATailInCore = tiling->cinAInCore;
    tiling->cinBInCore = tiling->kBL1 / tiling->kernelHxkernelW;
    tiling->cinBTailInCore = tiling->cinBInCore;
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
    tiling->nL1DivBlockSize = tiling->nBL1 / EXTRA_NUM_16;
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

struct ExtendFeatureCfg {
    uint8_t quantMode0;
    uint8_t reluMode0;
    uint8_t quantMode1;
    uint8_t reluMode1;
    bool dualOutput;
    bool hasBias;
    bool biasFullLoad;
    bool fixpFullLoad;
};

// One extend_conv2d run with configurable fixpipe feature flags and valid GM
// buffers for every optional operand. Shape is the stock 1x16x16x16 / 1x1 case.
void RunExtendFeature(const ExtendFeatureCfg& cfg)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    std::vector<uint64_t> inputShape = {1, 16, 16, 16};
    std::vector<uint64_t> weightShape = {16, 16, 1, 1};
    std::vector<uint64_t> outputShape = {1, 16, 16, 16};
    std::vector<uint64_t> pads = {0, 0, 0, 0};
    std::vector<uint64_t> strides = {1, 1};
    std::vector<uint64_t> dilations = {1, 1};

    const size_t inputBytes = VectorReduceMulExtra(inputShape) * EXTRA_FP16_SIZE;
    const size_t weightBytes = VectorReduceMulExtra(weightShape) * EXTRA_FP16_SIZE;
    const size_t outputBytes = VectorReduceMulExtra(outputShape) * EXTRA_FP16_SIZE;
    const size_t biasBytes = weightShape[0] * EXTRA_FP16_SIZE;
    // Vector quant reads one uint64 scale per output channel; scalar reads one value.
    const size_t scaleBytes = weightShape[0] * sizeof(uint64_t);
    // Vector relu reads one float per output channel; scalar reads one value.
    const size_t reluBytes = weightShape[0] * sizeof(float);
    const size_t workspaceSize = EXTRA_SIZE_1K * EXTRA_SIZE_1K * EXTRA_NUM_16;

    uint8_t* input = (uint8_t*)AscendC::GmAlloc(inputBytes);
    uint8_t* weight = (uint8_t*)AscendC::GmAlloc(weightBytes);
    uint8_t* bias = (uint8_t*)AscendC::GmAlloc(biasBytes);
    uint8_t* scale0 = (uint8_t*)AscendC::GmAlloc(scaleBytes);
    uint8_t* relu0 = (uint8_t*)AscendC::GmAlloc(reluBytes);
    uint8_t* clip0 = (uint8_t*)AscendC::GmAlloc(reluBytes);
    uint8_t* scale1 = (uint8_t*)AscendC::GmAlloc(scaleBytes);
    uint8_t* relu1 = (uint8_t*)AscendC::GmAlloc(reluBytes);
    uint8_t* clip1 = (uint8_t*)AscendC::GmAlloc(reluBytes);
    uint8_t* output = (uint8_t*)AscendC::GmAlloc(outputBytes);
    uint8_t* output1 = (uint8_t*)AscendC::GmAlloc(outputBytes);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(Conv2DTilingData));

    memset(bias, 0, biasBytes);
    memset(scale0, 0, scaleBytes);
    memset(scale1, 0, scaleBytes);
    memset(relu0, 0, reluBytes);
    memset(relu1, 0, reluBytes);
    memset(workspace, 0, workspaceSize);
    memset(tiling, 0, sizeof(Conv2DTilingData));

    Conv2DTilingData* td = reinterpret_cast<Conv2DTilingData*>(tiling);
    TilingInputExtra tilingInput = {inputShape, weightShape, outputShape, pads, strides, dilations};
    SetTilingDataExtra(td, tilingInput);
    td->hasBias = cfg.hasBias ? 1 : 0;
    td->biasFullLoadFlag = cfg.biasFullLoad ? 1 : 0;
    td->fixpParamsFullLoadFlag = cfg.fixpFullLoad ? 1 : 0;
    td->dualOutput = cfg.dualOutput ? 1 : 0;
    td->quantMode0 = cfg.quantMode0;
    td->reluMode0 = cfg.reluMode0;
    td->quantMode1 = cfg.quantMode1;
    td->reluMode1 = cfg.reluMode1;
    td->hasScale = 1;

    auto extend_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR biasAddr, GM_ADDR offset_w, GM_ADDR scaleAddr0,
                          GM_ADDR reluAddr0, GM_ADDR clipAddr0, GM_ADDR scaleAddr1, GM_ADDR reluAddr1,
                          GM_ADDR clipAddr1, GM_ADDR y0, GM_ADDR y1, GM_ADDR ws, GM_ADDR tilingAddr) {
        ::extend_conv2d<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, biasAddr, offset_w, scaleAddr0,
                                                                     reluAddr0, clipAddr0, scaleAddr1, reluAddr1,
                                                                     clipAddr1, y0, y1, ws, tilingAddr);
    };
    ICPU_RUN_KF(extend_func, numBlocks, input, weight, bias, nullptr, scale0, relu0, clip0, scale1, relu1, clip1,
                output, output1, workspace, tiling);

    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(bias);
    AscendC::GmFree(scale0);
    AscendC::GmFree(relu0);
    AscendC::GmFree(clip0);
    AscendC::GmFree(scale1);
    AscendC::GmFree(relu1);
    AscendC::GmFree(clip1);
    AscendC::GmFree(output);
    AscendC::GmFree(output1);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

// Dual output, scalar quant + vector relu on both outputs, bias full load,
// scale/relu L1 full load. (Vector quant is avoided: LoadChannelWiseL1FullLoad
// uses InitConstValue<uint64_t>, which the CPU simulator does not implement.)
TEST_F(ExtendConv2DKernelExtraTest, extend_conv2d_extra_dual_reluvec_fullload)
{
    ExtendFeatureCfg cfg = {
        /*quantMode0*/ 1,    /*reluMode0*/ 3,  /*quantMode1*/ 1,      /*reluMode1*/ 3,
        /*dualOutput*/ true, /*hasBias*/ true, /*biasFullLoad*/ true, /*fixpFullLoad*/ true};
    RunExtendFeature(cfg);
}

// Dual output, scalar quant + scalar relu, bias non-full-load, scale/relu
// per-N-tile load (fixpParamsFullLoadFlag=0).
TEST_F(ExtendConv2DKernelExtraTest, extend_conv2d_extra_dual_scalar_nofull)
{
    ExtendFeatureCfg cfg = {
        /*quantMode0*/ 1,    /*reluMode0*/ 2,  /*quantMode1*/ 1,       /*reluMode1*/ 2,
        /*dualOutput*/ true, /*hasBias*/ true, /*biasFullLoad*/ false, /*fixpFullLoad*/ false};
    RunExtendFeature(cfg);
}

// Dual output, scalar quant + vector relu on both outputs, non-full-load fixpipe, no bias.
TEST_F(ExtendConv2DKernelExtraTest, extend_conv2d_extra_dual_reluvec_nofull)
{
    ExtendFeatureCfg cfg = {
        /*quantMode0*/ 1,    /*reluMode0*/ 3,   /*quantMode1*/ 1,       /*reluMode1*/ 3,
        /*dualOutput*/ true, /*hasBias*/ false, /*biasFullLoad*/ false, /*fixpFullLoad*/ false};
    RunExtendFeature(cfg);
}

// Single output, scalar quant + vector relu, bias full load, non-full-load
// fixpipe (per-N-tile scale/relu load).
TEST_F(ExtendConv2DKernelExtraTest, extend_conv2d_extra_single_reluvec_nofull)
{
    ExtendFeatureCfg cfg = {
        /*quantMode0*/ 1,     /*reluMode0*/ 3,  /*quantMode1*/ 0,      /*reluMode1*/ 0,
        /*dualOutput*/ false, /*hasBias*/ true, /*biasFullLoad*/ true, /*fixpFullLoad*/ false};
    RunExtendFeature(cfg);
}

// Single output, scalar quant + vector relu, bias non-full-load, full-load fixpipe.
TEST_F(ExtendConv2DKernelExtraTest, extend_conv2d_extra_single_scalar_reluvec_fullload)
{
    ExtendFeatureCfg cfg = {
        /*quantMode0*/ 1,     /*reluMode0*/ 3,  /*quantMode1*/ 0,       /*reluMode1*/ 0,
        /*dualOutput*/ false, /*hasBias*/ true, /*biasFullLoad*/ false, /*fixpFullLoad*/ true};
    RunExtendFeature(cfg);
}
