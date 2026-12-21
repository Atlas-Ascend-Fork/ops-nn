/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_streamk_config.h
 * \brief 小shape通用核间切K模板（TPL_SMALL_SHAPE_STREAMK）的专属常量与上下文，
 *        复用#19435小shape模板的配置（conv_bp_small_shape_config.h，含SmallShapeConfig/
 *        SmallShapeCtx/BatchInfo装载口径），仅追加切K泛化与fp32/hf32（b32分形）所需字段。
 */

#ifndef CONV_BP_SMALL_SHAPE_STREAMK_CONFIG_H
#define CONV_BP_SMALL_SHAPE_STREAMK_CONFIG_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

// fp16/bf16的NZ C0（通道对齐）；32B数据块粒度（NZ C0/分形k0/load2d 32B计量随dtype折算）
constexpr uint32_t SS_C0_BYTES = 32;
// fp32的32B对齐元素数（y写回UB源对齐/workspace slot步长按该粒度对齐）
constexpr uint32_t SS_F32_ALIGN = SS_C0_BYTES / sizeof(float);

// dtype的NZ C0（L1 NZ通道组/分形k0元素数）：fp16/bf16=16、fp32=8（3510 b32分形16m×8k）
template <typename SrcT>
__aicore__ inline constexpr uint32_t C0Of()
{
    return SS_C0_BYTES / static_cast<uint32_t>(sizeof(SrcT));
}

// fp32输入分支判据（b32：k0=8，L1/L0装载与fixpipe源步长与b16分形口径不同，见各模块注释）。
// 本模板host侧放通fp32输入（hf32按dwTiling.hf32Flag承接，Mmad经SetHF32Mode对称开关），
// fp16/bf16路径与小shape模板口径一致
template <typename SrcT>
__aicore__ inline constexpr bool IsFp32()
{
    return IsSameType<SrcT, float>::value;
}

// 确定性归约跨核同步flag（与主模板streamk确定性路径同号：4=全AIC栅栏、8=AIC→AIV定向通知；
// 不与入口InitOutput的VEC_FALG_ID(9)冲突，本模板独占使用）
constexpr uint16_t SS_DET_AIC_BARRIER_FLAG = 4;
constexpr uint16_t SS_DET_AIC_NOTIFY_FLAG = 8;
constexpr uint8_t SS_DET_SYNC_MODE0 = 0;
constexpr uint8_t SS_DET_SYNC_MODE2 = 2;
// 确定性workspace每核slot步长（fp32元素），与主模板CUBE_WORKSPACE口径一致（=L0C/4字节）；
// 小shape准入mLen*nLen<=L0C/4/dbL0C<=该步长，slot内紧凑布局恒不越界
constexpr uint64_t SS_CUBE_WORKSPACE = static_cast<uint64_t>(TOTAL_L0C_SIZE) >> 2;
// AIV归约UB分片上界（fp32元素；acc+tmp两块合计2*SS_REDUCE_CHUNK*4B=128KB，须不超过目标UB规格）
constexpr uint32_t SS_REDUCE_CHUNK = 16384;
// 确定性归约的最小切核数：N>=SS_DET_WS_CORE_MIN走workspace+AIV归约；
// N==2维持小shape模板atomic直出（两加数对零基相加可交换，天然逐位确定），host/entry/kernel三方按同一阈值分支
constexpr uint32_t SS_DET_WS_CORE_MIN = 3;

// 通用切K模板配置：小shape模板SmallShapeConfig + hf32开关（dwTiling.hf32Flag直传，
// runInfo经GetShapeAttrsInfo按enable_hf32属性写入）
struct SmallShapeStreamkConfig : SmallShapeConfig {
    uint32_t hf32Flag = 0;
};

// 通用切K模板上下文：小shape模板SmallShapeCtx之上追加切K泛化与b32分形字段（其余量纲口径与小shape模板同源）
template <typename SrcT>
struct SmallShapeStreamkCtx : SmallShapeCtx<SrcT> {
    // 核间切K有效分核数N（本模板恒>=2）。N=2维持块尾atomic直出（两加数对零基可交换，
    // 逐位确定）；N>=3各核部分和落盘workspace、AIV按固定slot顺序归约（逐位确定）
    uint32_t kSplitCoreNum = 0;
    // cin*hwK段真实长度（=ciSlice*hwK，StoreOutWs/reduce的slot紧凑布局行宽）
    uint32_t nLen = 0;
    // 确定性workspace（N>=3时有效；slot=block_idx*SS_CUBE_WORKSPACE）
    GlobalTensor<float> wsGm;
    // 批级派生（串联类按批计算一次，Load/Mmad共享，替代模块内重复派生）：bStartW为批首列偏移
    // （批首%wo，漂移项）、srcHo/hoRows为批首输出行/批覆盖输出行数、bh为B侧窗口装载参数
    uint32_t bStartW = 0;
    uint32_t srcHo = 0;
    uint32_t hoRows = 0;
    BHWindowParams bh = {};
    // shape级标量缓存（串联类DeriveBlock一次初始化，模块内仅patch逐批/逐子块变化字段，
    // 消除逐子块重复的除法/结构体重建标量）：
    uint32_t ciSlice16 = 0;               // Ceil(ciSlice,16)*16（B1装载NZ布局的16填充通道组宽）
    uint32_t nExt = 0;                    // load3d N轴结构范围=mmad.n=Ceil(ciSlice,16)*16*hwK
    uint32_t smallMmad = 0;               // mmadM*nExt<SS_MMAD_BARRIER_THRESHOLD（小块补PIPE_M同步判据）
    LoadData2DParamsV2 load2d = {};       // 静态：kStartPosition/mStartPosition/kStep/dstStride/ifTranspose；
                                          // 逐批patch srcStride、逐子块patch mStep
    LoadData3DParamsV2<SrcT> load3d = {}; // 静态：l1W/padList[0,1,3]/channelSize/kExtension/kStartPt/
                                          // stride/filter等；逐批patch l1H/padList[2]、逐子块patch
                                          // mStartPt/mExtension
    MmadParams mmad = {};                 // 静态：m/n/unitFlag/kDirectionAlign/cmatrixSource；逐子块patch
                                          // k/cmatrixInitVal
    Dn2NzParams aNz = {};                 // A侧装载：静态 dnNum/dValue/srcDValue/dstNzNStride/
                                          // dstNzMatrixStride；逐批patch nValue/dstNzC0Stride
    Dn2NzParams bNz = {};                 // B侧装载：静态 dnNum/dValue/srcDValue/srcDnMatrixStride/
                                          // dstNzNStride；逐批patch nValue/dstNzC0Stride/dstNzMatrixStride
    LoadDataRepeatParamWithStride load3dRepeat = {}; // 全静态：N轴16组数
};

// 驻留批长度（bStart为批首K起点，residencyK为批长上界，kEnd为本核K区间终点=kOffset+kLenTotal）
__aicore__ inline uint32_t BatchKLen(uint32_t residencyK, uint32_t bStart, uint32_t kEnd)
{
    return (bStart + residencyK <= kEnd) ? residencyK : (kEnd - bStart);
}

// 核间切K有效分核数N（host侧DoStreamkByBatchDout/DoStreamkByHWout已将coreStreamK收敛为该值，
// blockDim=usedCoreNum=N*totalCnt，block_idx=N*blockIdx+kCoreIdx——kernel/入口侧与host三方一致）：
//   BATCHDOUT: N = Ceil(batch*dout / singleCoreBatchDout)（bd段恒非空：kIdx<N时kIdx*sCBD<bd）
//   HWOUT:    N = Ceil(ho*wo / singleCoreK)（singleCoreK=Ceil(ho/coreStreamK)*wo为wo对齐段长，
//             K段恒非空）；N=2维持atomic直出，N>=3走workspace确定性归约
__aicore__ inline uint32_t CalStreamkCoreNum(uint32_t streamkType, uint64_t batch, uint64_t dout, uint64_t ho,
                                             uint64_t wo, uint64_t singleCoreBatchDout, uint64_t singleCoreK)
{
    if (streamkType == SS_STREAMK_HWOUT) {
        if (singleCoreK == 0) {
            return 1;
        }
        return static_cast<uint32_t>(CeilDivU64(ho * wo, static_cast<uint32_t>(singleCoreK)));
    }
    if (singleCoreBatchDout == 0) {
        return 1;
    }
    return static_cast<uint32_t>(CeilDivU64(batch * dout, static_cast<uint32_t>(singleCoreBatchDout)));
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STREAMK_CONFIG_H
