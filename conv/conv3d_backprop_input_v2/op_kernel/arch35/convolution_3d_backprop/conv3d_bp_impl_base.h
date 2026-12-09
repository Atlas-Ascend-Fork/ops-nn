/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_bp_impl_base.h
 * \brief
 */

#ifndef CONV3D_BP_IMPL_ADVANCE_H
#define CONV3D_BP_IMPL_ADVANCE_H

#include "conv3d_bp_config_base.h"
#include "conv3d_bp_func_arch35.h"
#include "conv3d_bp_util_arch35.h"
#include "basic_api/kernel_basic_intf.h"
#include "kernel_common.h"

using AscendC::LoadData2DParams;
using AscendC::LoadData3DParamsV2;
using AscendC::MmadParams;
using AscendC::TPipe;
using AscendC::TQue;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) || __DAV_35_FAMILY__
using AscendC::LoadData2DParamsV2;
#endif

namespace Convolution3DBackprop {
constexpr uint8_t GROUP_NDDMA_DIM_NUM = 4;
constexpr uint8_t SUB_KERNEL_NUM = 4;

template <typename Intf, class Config_>
struct ConvBpImpl {
public:
    using Config = Config_;

public:
    __aicore__ inline ConvBpImpl() {}

    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, Init, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetWeight, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetBias, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetScale, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetOutBackprop, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetKernelSplitParams, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetSingleShapeParams, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetSingleShape, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetStartIdx, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, SetBatchCoreIdx, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, FreeB1Tensor, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, FreeBiasTensor, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, Iterate, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, IterateAll, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, IterateAllForKernelSplit, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, GetTensorC, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, VecPreProcess, Intf);
    DECLARE_SYNC_IMPL(Config_, Convolution3DBackpropFunc, VecPostProcess, Intf);
    DECLARE_IMPL(Config_, Convolution3DBackpropFunc, End, Intf);
    struct ContextData : public Config::ContextData {
        __aicore__ inline ContextData(){};
        DEFINE_STUCT_FIELD(TPipe, pipe_);
        DEFINE_STUCT_FIELD(__tiling_data_ptr__ Conv3DBackpropInputArch35TilingData*, tiling_);
        // === K 循环高频访问字段: 集中前置 ===
        DEFINE_STUCT_FIELD(uint64_t, kIter_);
        DEFINE_STUCT_FIELD(uint32_t, tailK_);
        DEFINE_STUCT_FIELD(uint32_t, curLoadKbl1_);
        DEFINE_STUCT_FIELD(uint64_t, kIterStepKaTail);
        DEFINE_STUCT_FIELD(uint64_t, kIterStepKbTail);
        DEFINE_STUCT_FIELD(uint32_t, stepKaTail);
        DEFINE_STUCT_FIELD(uint32_t, stepKbTail);
        DEFINE_STUCT_FIELD(LoadData2DParamsV2, load2dv2_);
        DEFINE_STUCT_FIELD(MmadParams, mmad_);
        DEFINE_STUCT_FIELD(LoadData3DParamsV2<typename Intf::SrcAT>, load3d_);

        DEFINE_STUCT_FIELD(uint8_t, curEnableFullLoad_);
        DEFINE_STUCT_FIELD(uint64_t, mIter_);
        DEFINE_STUCT_FIELD(uint32_t, nIter_);
        DEFINE_STUCT_FIELD(uint32_t, tailM_);
        DEFINE_STUCT_FIELD(uint32_t, tailN_);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, inQueL1A_, TPosition::A1, 2); // 有Preload, 队列深度2
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, inQueL1B_, TPosition::B1, 2);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, l0cPing_, TPosition::CO1, 1);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, l0cPong_, TPosition::CO1, 1);
        DEFINE_STUCT_FIELD(uint8_t, l0cPingPongFlag_);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, biasL1Que_, TPosition::A1, 1);
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, scale0L1Que_, TPosition::A1, 1);
#ifdef DTYPE_Y1
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, scale1L1Que_, TPosition::A1, 1);
#endif
        DEFINE_STUCT_TEMPLATE_FIELD(TQue, biasBTQue_, TPosition::C2, 1);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, l0aBuf_, TPosition::A2);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, l0bBuf_, TPosition::B2);
        DEFINE_STUCT_FIELD(uint32_t, curNIdx_);
        DEFINE_STUCT_FIELD(uint64_t, curMIdx_);
        DEFINE_STUCT_FIELD(uint32_t, curDinIdx_);
        DEFINE_STUCT_FIELD(uint32_t, curDkIdx_);
        DEFINE_STUCT_FIELD(uint32_t, channelSize_);
        DEFINE_STUCT_FIELD(uint32_t, curHoSize_);
        DEFINE_STUCT_FIELD(int32_t, curHoIdx_);
        DEFINE_STUCT_FIELD(int32_t, curHkIdx_);
        DEFINE_STUCT_FIELD(int32_t, curWkIdx_);
        DEFINE_STUCT_FIELD(int32_t, curWoLeftIdx_);
        DEFINE_STUCT_FIELD(int32_t, curWoRightIdx_);
        DEFINE_STUCT_FIELD(uint32_t, baseB1Offset_);
        DEFINE_STUCT_FIELD(uint32_t, blockBaseN_);
        DEFINE_STUCT_FIELD(uint32_t, baseUseM_);
        DEFINE_STUCT_FIELD(uint32_t, baseUseN_);
        DEFINE_STUCT_FIELD(uint32_t, baseUseK_);
        DEFINE_STUCT_FIELD(uint64_t, hkWk_);
        DEFINE_STUCT_FIELD(uint32_t, khDilation_);
        DEFINE_STUCT_FIELD(uint32_t, kwDilation_);
        DEFINE_STUCT_FIELD(uint32_t, woExpand_);
        DEFINE_STUCT_FIELD(uint32_t, cin1G_);
        DEFINE_STUCT_FIELD(uint64_t, singleShapeHWk_);
        DEFINE_STUCT_FIELD(uint64_t, singleShapeM_);
        DEFINE_STUCT_FIELD(uint32_t, singleShapeCin_);
        DEFINE_STUCT_FIELD(uint32_t, singleShapeCout_);
        DEFINE_STUCT_FIELD(uint32_t, curEnlargeCin1_);
        DEFINE_STUCT_FIELD(uint32_t, groupNzUbBytes_);
        DEFINE_STUCT_FIELD(uint32_t, vselrScatterPadElems_);
        DEFINE_STUCT_FIELD(uint32_t, singleShapeDin_);
        DEFINE_STUCT_FIELD(uint32_t, curDinStartIdx_);
        DEFINE_STUCT_FIELD(int32_t, curHoStartIdx_);
        DEFINE_STUCT_FIELD(int32_t, curCinStartIdx_);
        DEFINE_STUCT_FIELD(int32_t, curCoutStartIdx_);
        DEFINE_STUCT_FIELD(int32_t, hoExpand_);
        // NO_SPLIT 钳制常量: Hp/Wp/M 仅依赖 tiling 与 hoExpand_(每核常量),
        // InitParams 算一次存此, UpdateL1ComputeInfo 每块只做钳制比较
        DEFINE_STUCT_FIELD(uint64_t, noSplitClampM_);
        // 步长 D 派生常量: dout*strideD 与 strideD>1, Init 期算一次
        DEFINE_STUCT_FIELD(int64_t, strideDMulDout_);
        DEFINE_STUCT_FIELD(uint8_t, strideDgtOne_);
        // K 方向需要计算与否的判定结果缓存, 以 curDinIdx_/curDkIdx_ 为键; kNeedComputeValid_ 为 0 表示尚无有效缓存
        DEFINE_STUCT_FIELD(uint32_t, kNeedComputeDinIdx_);
        DEFINE_STUCT_FIELD(uint32_t, kNeedComputeDkIdx_);
        DEFINE_STUCT_FIELD(uint8_t, kNeedComputeCache_);
        DEFINE_STUCT_FIELD(uint8_t, kNeedComputeValid_);

        DEFINE_STUCT_FIELD(bool, enableSplitK_);
        DEFINE_STUCT_FIELD(bool, useUbAccumForSplitK_);
        DEFINE_STUCT_FIELD(bool, isLastKSegment_);
        DEFINE_STUCT_FIELD(uint32_t, realMSize_);

        DEFINE_STUCT_ARRAY_FIELD(uint32_t, splitHkList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(uint32_t, splitWkList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(uint32_t, splitHkWkList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(uint32_t, splitHkWkC0List_, SUB_KERNEL_NUM);
        DEFINE_STUCT_FIELD(uint32_t, splitWi_);
        DEFINE_STUCT_FIELD(uint32_t, splitHIndex_);
        DEFINE_STUCT_FIELD(uint32_t, splitWIndex_);
        DEFINE_STUCT_FIELD(uint32_t, splitHStartIndex_);
        DEFINE_STUCT_FIELD(uint32_t, splitWStartIndex_);
        DEFINE_STUCT_FIELD(uint32_t, rearrangeHIndex_);
        DEFINE_STUCT_FIELD(uint32_t, rearrangeWIndex_);
        DEFINE_STUCT_FIELD(uint32_t, splitIndex_);
        // hkwk 除数块内缓存: splitIndex_ 仅块边界刷新, 除数块内不变 —
        // 块边界一次取值存此, DivHkWk/DivCeilHkWk 频繁执行路径免每次列表间接与分支
        DEFINE_STUCT_FIELD(uint32_t, hkWkDivisor_);
        DEFINE_STUCT_ARRAY_FIELD(int32_t, subPadLeftList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(int32_t, subPadRightList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_ARRAY_FIELD(int32_t, subPadUpList_, SUB_KERNEL_NUM);
        DEFINE_STUCT_FIELD(uint64_t, curMStartIdx_);
        DEFINE_STUCT_FIELD(uint32_t, curBatchCoreIdx_);
        DEFINE_STUCT_FIELD(uint32_t, groupIterIdx_);
        DEFINE_STUCT_FIELD(uint32_t, curEnlarge);
        DEFINE_STUCT_FIELD(bool, isA1FullLoadFlag_);
        DEFINE_STUCT_FIELD(bool, isB1FullLoadFlag_);
        DEFINE_STUCT_FIELD(bool, isLoadA1_);
        DEFINE_STUCT_FIELD(bool, isLoadB1_);
        DEFINE_STUCT_FIELD(bool, isFreeA1_);
        DEFINE_STUCT_FIELD(bool, isFreeB1_);
        DEFINE_STUCT_FIELD(bool, enableSplitDk_);
        DEFINE_STUCT_FIELD(bool, needComputeFlag_);
        DEFINE_STUCT_FIELD(bool, hasBias_);
        DEFINE_STUCT_FIELD(bool, computeBiasOnce_);
        DEFINE_STUCT_FIELD(uint8_t, isFirstIter_);
        DEFINE_STUCT_FIELD(uint8_t, l0PingPongFlag_);
        DEFINE_STUCT_FIELD(uint8_t, enableL0PingPong_);
        DEFINE_STUCT_FIELD(uint8_t, a1HeadPreloaded_);
        DEFINE_STUCT_FIELD(uint8_t, b1HeadPreloaded_);
        DEFINE_STUCT_FIELD(uint8_t, xblkPreloadValid_);
        DEFINE_STUCT_FIELD(uint8_t, xblkAZeroInit_);
        DEFINE_STUCT_FIELD(uint8_t, xblkB1Ok_);
        DEFINE_STUCT_FIELD(uint64_t, xblkASrcOff_);
        DEFINE_STUCT_FIELD(uint64_t, xblkADstOff_);
        DEFINE_STUCT_FIELD(uint32_t, xblkCinSize_);
        DEFINE_STUCT_FIELD(uint32_t, xblkCoutSize_);
        // 跨块预取的下一块 A1 首窗搬运参数, 由 ArmCrossBlockPreload 计算后保存, CrossBlockPreloadA1
        // 据此发起搬运: NCDHW 为 Dn2Nz 参数(xblkDn2NzA_), NDHWC 为 Nd2Nz 参数(xblkNd2NzA_)
        DEFINE_STUCT_FIELD(AscendC::Dn2NzParams, xblkDn2NzA_);
        DEFINE_STUCT_FIELD(AscendC::Nd2NzParams, xblkNd2NzA_);
        DEFINE_STUCT_FIELD(LoadData2DParams, load2d_);
        using NDDMACopyParams = NdDmaParams<typename Intf::SrcBT, GROUP_NDDMA_DIM_NUM>;
        DEFINE_STUCT_FIELD(NDDMACopyParams, groupCopyParams_);

        using LoadData3DParamsV2SrcT = LoadData3DParamsV2<typename Intf::SrcAT>;
        using srcLocalTensorA = LocalTensor<typename Intf::SrcAT>;
        using srcLocalTensorB = LocalTensor<typename Intf::SrcBT>;
        // B1 跨块复用(matmul Hit模式): 同核连续块offsetB_相等(权重切片相同)时,
        // 后续块跳过B1重新装载, 直接复用L1保留的数据。b1KeepNext_由参数预计算处按offsetB_相等
        // 设置(供下一块), 块起始使用为b1KeepActive_; b1KeepHead_/b1KeepG2_记忆装载块
        // 两个ping-pong槽的句柄(FreeTensor后地址仍有效, 复用块无新Alloc覆盖)
        DEFINE_STUCT_FIELD(uint8_t, b1KeepNext_);
        DEFINE_STUCT_FIELD(uint8_t, b1KeepActive_);
        // 块内iterate是否为最后一个(M/N/Din三维全到尾): 跨块预取触发点仅在此iterate的
        // 最后K窗口起点发出, 保证预取EnQue后队列中不再有本块后续装载(否则预取slot会被
        // 块内下一iterate的DeQue错使用); InitFirstIterState/AdvanceIterIndices维护。
        DEFINE_STUCT_FIELD(uint8_t, isLastIter_);
        DEFINE_STUCT_FIELD(srcLocalTensorB, b1KeepHead_);
        DEFINE_STUCT_FIELD(srcLocalTensorB, b1KeepG2_);
        // b1KeepHead_/b1KeepG2_ 的记录有效标志: LocalTensor 默认构造不初始化底层地址,
        // GetPhyAddr()!=0 读到脏值可能对伪造 tensor FreeTensor; 且链终结块释放保留在 L1后
        // tensor 对象地址仍在, 需标志位同步失效防止下一条 keep 链二次 Free。
        // InitParams 置 0, 记录时置 1, 终结释放时清 0。
        DEFINE_STUCT_FIELD(uint8_t, b1KeepHeadValid_);
        DEFINE_STUCT_FIELD(uint8_t, b1KeepG2Valid_);
        // 跨块预取/b1Keep 特性资格位: InitParams 调用 IsCrossBlockPreloadEligible 一次判定
        // (启用条件全部为 Init 期不变量), 块循环以一次位测试替代每块的完整启用检查
        DEFINE_STUCT_FIELD(uint8_t, featuresActive_);
        // ENLARGE(AIV 组内转置)路由一次判定: enlarge/loadB1FractalZ 为 tiling 期
        // 不变量, Init 算一次, 频繁执行路径(ComputeL0B 每迭代)只读此 bool
        DEFINE_STUCT_FIELD(bool, vecGroupEnlarge_);
        DEFINE_STUCT_FIELD(srcLocalTensorA, cacheA1Buf_);
        DEFINE_STUCT_FIELD(srcLocalTensorB, cacheB1Buf_);
        using GlobalTensorA = GlobalTensor<typename Intf::SrcAT>;
        using GlobalTensorB = GlobalTensor<typename Intf::SrcBT>;
        DEFINE_STUCT_FIELD(GlobalTensorA, outBackPropGlobal_);
        DEFINE_STUCT_FIELD(GlobalTensorA, xblkOutBp_);
        DEFINE_STUCT_FIELD(GlobalTensorB, xblkWeightB_);
        DEFINE_STUCT_FIELD(GlobalTensorA, fmapGlobal_);
        DEFINE_STUCT_FIELD(GlobalTensorB, weightGlobal_);
        DEFINE_STUCT_FIELD(GlobalTensor<typename Intf::BiasT>, biasGlobal_);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::BiasT>, biasL1Buf_);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::L0cT>, biasBTBuf_);
        DEFINE_STUCT_FIELD(GlobalTensor<typename Intf::ScaleT0>, scale0Global_);
#ifdef DTYPE_Y1
        DEFINE_STUCT_FIELD(GlobalTensor<typename Intf::Scale1T>, scale1Global_);
#endif
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::ScaleT0>, scale0L1Buf_);
#ifdef DTYPE_Y1
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::Scale1T>, scale1L1Buf_);
        DEFINE_STUCT_FIELD(bool, hasSecondOutput_);
#endif
        DEFINE_STUCT_FIELD(GlobalTensor<float>, l0cOutGm_); // tmp workspace to store result data with fp32
        DEFINE_STUCT_FIELD(GlobalTensor<typename Intf::DstT>, l0cOutWorkspace_); // tmp workspace for kernel split
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) || __DAV_35_FAMILY__
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, b1UbPing_, TPosition::B1);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, b1UbPong_, TPosition::B1);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, vecBuf_, TPosition::VECIN);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, ndVecBuf_, TPosition::VECIN);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, nzVecBuf_, TPosition::VECOUT);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, idxVecBuf_, TPosition::VECCALC);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, idxVselrBuf_, TPosition::VECCALC);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, idxVscatterBuf_, TPosition::VECCALC);
        DEFINE_STUCT_TEMPLATE_FIELD(TBuf, maskVecBuf_, TPosition::VECCALC);
        using ubLocalTensor = LocalTensor<typename Intf::SrcBT>;
        DEFINE_STUCT_FIELD(ubLocalTensor, vecInBuf_);
        using ubDstLocalTensor = LocalTensor<typename Intf::DstT>;
        DEFINE_STUCT_FIELD(ubDstLocalTensor, vecOutBuf_);
        DEFINE_STUCT_FIELD(ubLocalTensor, ndVecTensor_);
        DEFINE_STUCT_FIELD(ubLocalTensor, nzVecTensor_);
        DEFINE_STUCT_FIELD(LocalTensor<float>, castVecTensor_);
        DEFINE_STUCT_FIELD(LocalTensor<typename Intf::IndexT>, idxVecTensor_);
        DEFINE_STUCT_FIELD(LocalTensor<uint32_t>, maskVecTensor_);
        DEFINE_STUCT_FIELD(uint64_t, dkHkWk_);
        DEFINE_STUCT_FIELD(uint64_t, hiWi_);
        DEFINE_STUCT_FIELD(uint64_t, diHiWi_);
        DEFINE_STUCT_FIELD(uint64_t, hoWo_);
        DEFINE_STUCT_FIELD(uint64_t, doHoWo_);
        DEFINE_STUCT_FIELD(uint32_t, dstB2Stride_);
        DEFINE_STUCT_FIELD(uint64_t, startAddrOffset_);
        DEFINE_STUCT_FIELD(uint32_t, headWi_);
        DEFINE_STUCT_FIELD(uint32_t, midHi_);
        DEFINE_STUCT_FIELD(uint32_t, tailWi_);
        DEFINE_STUCT_FIELD(uint64_t, c04LoadToB1IterIdx_);
        DEFINE_STUCT_FIELD(uint32_t, vecBlockN_);
        DEFINE_STUCT_FIELD(int32_t, curBackPropPadUp_);
        DEFINE_STUCT_FIELD(uint32_t, coutChannelSize_);
        DEFINE_STUCT_FIELD(uint64_t, curStepKa_);
        DEFINE_STUCT_FIELD(uint64_t, curStepKb_);
        DEFINE_STUCT_FIELD(uint32_t, kSCoutFullLoad_);
        DEFINE_STUCT_FIELD(uint32_t, kSUseWorkSpace_);
        DEFINE_STUCT_FIELD(uint32_t, l0aPingPongAddr_);
        DEFINE_STUCT_FIELD(uint32_t, l0bPingPongAddr_);
        DEFINE_STUCT_FIELD(uint32_t, realWoSize_);
        DEFINE_STUCT_FIELD(uint32_t, localWoStart_);
        DEFINE_STUCT_FIELD(uint32_t, localL1W_);
        DEFINE_STUCT_FIELD(uint32_t, localPadLeft_);
        DEFINE_STUCT_FIELD(uint32_t, localPadRight_);
        DEFINE_STUCT_FIELD(bool, isLocalW_);
#endif
    };
};

} // namespace Convolution3DBackprop

#endif
