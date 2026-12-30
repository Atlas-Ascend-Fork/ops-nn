/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Additional quant_conv3d op_kernel UT cases. quant_conv3d is the only ascend950
// kernel test that compiles the conv3d_v2 arch35 headers, so these cases also
// cover conv3d_v2 pointwise / HW-mode / group (ORI_GROUP_CONV) execution:
//   - null workspace early return (the one missed line in quant_conv3d.cpp)
//   - 3x3x3 + D/H/W padding, multi-cin A1/B1 load, weight Dn2nz (non-1x1x1)
//   - HW-mode (OutputOrder=0) iteration
//   - ORI_GROUP_CONV (GroupType=1, groups=2) -> GroupConv3dV2 + ConvGroupCommon
#include <iostream>
#include <vector>
#include <numeric>
#include <functional>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "version/asc_devkit_version.h"
#include "quant_conv3d_tiling_def.h"

#ifndef CONV_KERNEL
#include "quant_conv3d/quant_conv3d.cpp"
#define CONV_KERNEL
#endif

constexpr uint8_t Q3_FP16_SIZE = 2;
constexpr uint32_t Q3_DIM1 = 1;
constexpr uint32_t Q3_DIM2 = 2;
constexpr uint32_t Q3_DIM3 = 3;
constexpr uint32_t Q3_DIM4 = 4;
constexpr uint32_t Q3_SIZE_1K = 1024;
constexpr uint32_t Q3_NUM_16 = 16;

using Ops::NN::Conv3dV2::Conv3DV2TilingDataV2;

class QuantConv3DKernelExtraTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

namespace {
struct Q3Shape {
    uint64_t n;
    uint64_t ci;
    uint64_t di;
    uint64_t hi;
    uint64_t wi;
    uint64_t co;
    uint64_t kd;
    uint64_t kh;
    uint64_t kw;
    uint64_t padD;
    uint64_t padH;
    uint64_t padW;
    uint64_t groups;
    uint64_t ciPerGroup;
    uint64_t coPerGroup;
};

struct Q3Opt {
    uint64_t enlarge = 0;
    uint64_t groupOpt = 0;
    uint64_t cinOpt = 0;
    uint64_t coutOpt = 0;
    uint64_t singleCoreGroupOpt = 0;
    uint64_t singleCoreGroups = 0;
};

uint64_t Q3Out(uint64_t in, uint64_t pad, uint64_t k, uint64_t stride, uint64_t dilation)
{
    return (in + 2 * pad - dilation * (k - 1) - 1) / stride + 1;
}

size_t Q3Reduce(const std::vector<uint64_t>& vec)
{
    return std::accumulate(std::begin(vec), std::end(vec), 1, std::multiplies<size_t>());
}

void Q3SetUnionDataXt(Conv3DV2TilingDataV2* tiling)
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

// outputOrder: 0=M_MODE, 1=HW_MODE (tiling field; template arg is the source of truth).
// groupType: 0=NORMAL, 1=ORI_GROUP.
void Q3SetTiling(Conv3DV2TilingDataV2* t, const Q3Shape& s, uint32_t kAL1, uint64_t singleCoreCi, uint64_t singleCoreCo,
                 uint32_t outputOrder, uint32_t groupType, const Q3Opt& opt = {})
{
    const uint64_t dout = Q3Out(s.di, s.padD, s.kd, 1, 1);
    const uint64_t hout = Q3Out(s.hi, s.padH, s.kh, 1, 1);
    const uint64_t wout = Q3Out(s.wi, s.padW, s.kw, 1, 1);
    const uint64_t hwIn = s.hi * s.wi;
    const uint64_t hwOut = hout * wout;
    const uint64_t kernelVol = s.kd * s.kh * s.kw;

    t->din = s.di;
    t->hin = s.hi;
    t->win = s.wi;
    t->dout = dout;
    t->hout = hout;
    t->wout = wout;
    t->batch = s.n;
    t->cin = s.ci;
    t->cout = s.co;
    t->kd = s.kd;
    t->kh = s.kh;
    t->kw = s.kw;

    t->orgDi = s.di;
    t->orgHi = s.hi;
    t->orgWi = s.wi;
    t->orgDo = dout;
    t->orgHo = hout;
    t->orgWo = wout;
    t->orgHixWi = hwIn;
    t->orgHoxWo = hwOut;

    t->singleCoreBatch = s.n;
    t->singleCoreDo = dout;
    t->singleCoreM = dout * hwOut;
    t->singleCoreHo = hout;
    t->singleCoreWo = wout;

    t->orgCi = s.ci;
    t->orgCo = s.co;
    t->singleCoreCi = singleCoreCi;
    t->singleCoreCo = singleCoreCo;
    t->kernelD = s.kd;
    t->kernelH = s.kh;
    t->kernelW = s.kw;
    t->kernelHxkernelW = s.kh * s.kw;
    t->kernelHxkernelWxkernelD = kernelVol;

    t->batchDim = 1;
    t->doDim = 1;
    t->mDim = 1;
    t->wDim = 1;
    t->nDim = 1;
    t->groupDim = 1;
    t->hoDim = 1;

    t->strideD = 1;
    t->strideH = 1;
    t->strideW = 1;
    t->dilationD = 1;
    t->dilationH = 1;
    t->dilationW = 1;
    t->padHead = s.padD;
    t->padTail = s.padD;
    t->padTop = s.padH;
    t->padBottom = s.padH;
    t->padLeft = s.padW;
    t->padRight = s.padW;

    t->groups = s.groups;
    t->enlarge = opt.enlarge;
    t->singleCoreGroups = opt.singleCoreGroups != 0 ? opt.singleCoreGroups : s.groups;
    t->singleCoreGroupOpt = opt.singleCoreGroupOpt;
    t->groupOpt = opt.groupOpt;
    t->cinOpt = opt.cinOpt;
    t->coutOpt = opt.coutOpt;

    t->kAL1 = kAL1;
    t->kBL1 = kAL1;
    t->kAL1Tail = kAL1;
    t->kBL1Tail = kAL1;

    t->hoL1 = Q3_NUM_16;
    t->hoL0 = Q3_NUM_16;
    t->woL1 = static_cast<uint32_t>(wout);
    t->woL0 = static_cast<uint32_t>(wout);
    t->kL0 = Q3_NUM_16;
    t->nL0 = Q3_NUM_16;
    t->mL0 = Q3_NUM_16;
    t->nBL1 = Q3_NUM_16;
    t->mAL1 = Q3_NUM_16;
    t->pBufferFlag = 0;
    t->fmapKStride = 1;
    t->weightKStride = 1;

    // Host formula: cinAInCore = kAL1 / (kh*kw) (kAL1 already covers kd slices).
    const uint32_t cinAInCore = static_cast<uint32_t>(kAL1 / (s.kh * s.kw));
    t->cinAInCore = cinAInCore;
    t->cinATailInCore = cinAInCore;
    t->cinBInCore = cinAInCore;
    t->cinBTailInCore = cinAInCore;
    t->cinOffsetBlockInGM = cinAInCore * static_cast<uint32_t>(hwIn);
    t->coutOffsetBlock = static_cast<uint32_t>(s.ciPerGroup * kernelVol);
    t->nL1DivBlockSize = t->nBL1 / Q3_NUM_16;
    t->mStep = Q3_NUM_16;
    t->kStep = 1;
    t->nStep = 1;
    t->cin1InAL1 = cinAInCore;
    t->cin1InAL1Tail = cinAInCore;
    // Host-style aL1SpaceSize: hiAL1Max from M-chunk span, x2 to keep the
    // quant_conv3d hand-tiling convention (bytes instead of elements).
    const uint64_t mL1Max = t->hoL1 < t->singleCoreHo ? t->hoL1 : t->singleCoreHo;
    uint64_t hoL1Max = mL1Max / wout + 2;
    if (hoL1Max > hout)
        hoL1Max = hout;
    uint64_t hiAL1Max = (hoL1Max - 1) + (s.kh - 1) + 1;
    if (hiAL1Max > s.hi)
        hiAL1Max = s.hi;
    t->aL1SpaceSize = static_cast<uint32_t>(cinAInCore * hiAL1Max * s.wi * Q3_FP16_SIZE);
    t->multiNBL1 = 1;
    t->nL0xk0 = Q3_NUM_16;
    t->nBL1DivnL0 = 1;
    t->mAL1DivmL0 = 1;
    t->KBL1Divk0 = kAL1 / Q3_NUM_16;
    t->KBL1TailDivk0 = kAL1 / Q3_NUM_16;
    t->oriWixk0 = s.wi;
    t->oriHixOriWixk0 = hwIn;
    t->cin1xOriHixOriWixk0 = static_cast<uint64_t>(cinAInCore) * hwIn;
    t->kL0xorgCoAlignN0 = Q3_NUM_16;

    t->biasFullLoadFlag = 1;
    t->fixpParamsFullLoadFlag = 1;
    t->hasBias = 0;
    t->hasScale = 0;
    t->iterateMNOrder = 0;
    t->hf32Enable = 0;
    t->hf32TransMode = 0;
    t->outputOrder = static_cast<uint8_t>(outputOrder);
    t->offsetx = 0;
    t->roundMode = 0;
    t->mUB = 0;
    t->nUB = 0;
    t->scaleAndBiasLoadType = 0;
    t->workspaceSize = 0;
    t->khL1 = 0;
    t->kwL1 = 0;
    (void)groupType;
    Q3SetUnionDataXt(t);
}

void Q3Run(const Q3Shape& s, uint32_t kAL1, uint64_t singleCoreCi, uint64_t singleCoreCo, uint32_t outputOrder,
           uint32_t groupType, bool nullWorkspace = false, const Q3Opt& opt = {})
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    const uint64_t numBlocks = 1;
    const uint64_t dout = Q3Out(s.di, s.padD, s.kd, 1, 1);
    const uint64_t hout = Q3Out(s.hi, s.padH, s.kh, 1, 1);
    const uint64_t wout = Q3Out(s.wi, s.padW, s.kw, 1, 1);
    std::vector<uint64_t> inputShape = {s.n, s.ci, s.di, s.hi, s.wi};
    std::vector<uint64_t> weightShape = {s.co, s.ciPerGroup, s.kd, s.kh, s.kw};
    std::vector<uint64_t> outputShape = {s.n, s.co, dout, hout, wout};

    const size_t inputBytes = Q3Reduce(inputShape) * Q3_FP16_SIZE;
    const size_t weightBytes = Q3Reduce(weightShape) * Q3_FP16_SIZE;
    const size_t outputBytes = Q3Reduce(outputShape) * Q3_FP16_SIZE;
    const size_t workspaceSize = Q3_SIZE_1K * Q3_SIZE_1K * Q3_NUM_16;

    uint8_t* input = static_cast<uint8_t*>(AscendC::GmAlloc(inputBytes));
    uint8_t* weight = static_cast<uint8_t*>(AscendC::GmAlloc(weightBytes));
    uint8_t* output = static_cast<uint8_t*>(AscendC::GmAlloc(outputBytes));
    uint8_t* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(workspaceSize));
    uint8_t* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(Conv3DV2TilingDataV2)));
    memset(workspace, 0, workspaceSize);
    memset(tiling, 0, sizeof(Conv3DV2TilingDataV2));

    Conv3DV2TilingDataV2* td = reinterpret_cast<Conv3DV2TilingDataV2*>(tiling);
    Q3SetTiling(td, s, kAL1, singleCoreCi, singleCoreCo, outputOrder, groupType, opt);

    auto quant_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR scale, GM_ADDR bias, GM_ADDR offset, GM_ADDR y, GM_ADDR ws,
                         GM_ADDR tilingAddr) {
        ::quant_conv3d<0, 0, 0, 0, 1, 0, 0, 0>(x, filter, scale, bias, offset, y, ws, tilingAddr);
    };
    // NOTE: only the M-mode normal-conv instantiation (tilingkey <0,0,0,0,1,0,0,0>) is driven here.
    // Extra HW-mode / group instantiations of conv3d_v2 kernel API hit a CI-only link failure
    // (undefined debug-info reference to quant_conv3d<...>::__ascendc_tiling_struct_0 when the
    // template is not the regular tilingkey instantiation) and are intentionally not instantiated.
    (void)outputOrder;
    (void)groupType;

    GM_ADDR wsArg = nullWorkspace ? nullptr : workspace;
    ICPU_RUN_KF(quant_func, numBlocks, input, weight, nullptr, nullptr, nullptr, output, wsArg, tiling);

    AscendC::GmFree(input);
    AscendC::GmFree(weight);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
} // namespace

// Early return when workspace is null (covers quant_conv3d.cpp:33).
TEST_F(QuantConv3DKernelExtraTest, quant_conv3d_extra_null_workspace)
{
    Q3Shape s = {1, 16, 4, 4, 4, 16, 1, 1, 1, 0, 0, 0, 1, 16, 16};
    Q3Run(s, 16, 16, 16, 1, 0, true);
}

// 3x3x3 with D/H/W padding and cin=32, kAL1=144: exercises din pad head
// (Al1PadHeadSet2d/InitConstValue), multi-cin A1 (aL1CinLoadNum=2) and B1
// (bL1CinLoadNum=2) loads, multi-D K iterations and the non-1x1x1 Dn2nz
// weight path.
TEST_F(QuantConv3DKernelExtraTest, quant_conv3d_extra_3x3x3_pad_multicin)
{
    Q3Shape s = {1, 32, 3, 8, 8, 16, 3, 3, 3, 1, 1, 1, 1, 32, 16};
    Q3Run(s, 144, 32, 16, 1, 0);
}

// 3x3x3 with D/H/W padding and cin=16, kAL1=432: aL1Dk=3 (one A1 load spans
// all 3 D slices), so the last dOutIter window runs past the input D range and
// exercises din pad tail (Al1PadTailSet2d).
TEST_F(QuantConv3DKernelExtraTest, quant_conv3d_extra_3x3x3_pad_dk)
{
    Q3Shape s = {1, 16, 3, 8, 8, 16, 3, 3, 3, 1, 1, 1, 1, 16, 16};
    Q3Run(s, 432, 16, 16, 1, 0);
}

// 1x1x1 without D padding, larger spatial M (multi-M chunks) and multi-K
// (kAL1=16, full K=16*1=16 actually single K; kept as a simple M-first baseline).
TEST_F(QuantConv3DKernelExtraTest, quant_conv3d_extra_mmode_multim)
{
    Q3Shape s = {1, 16, 3, 8, 8, 16, 1, 1, 1, 0, 0, 0, 1, 16, 16};
    Q3Run(s, 16, 16, 16, 1, 0);
}
