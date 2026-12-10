/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
#define CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H

#include "../../../inc/macro.h"
#include "../../../common/arch35/conv_util.h"

namespace AscendC {

constexpr uint64_t CONV3D_DX_SMALL_DQ_SCALAR_QF_ONE = 0x37800000;
constexpr uint8_t EVENT_ID_MTE2_FIX = 3;
constexpr uint8_t EVENT_ID_M_MTE1_0 = 0;
constexpr uint8_t EVENT_ID_M_MTE1_1 = 1;
constexpr event_t EVENT_ID_A1_PING = static_cast<event_t>(0);
constexpr event_t EVENT_ID_A1_PONG = static_cast<event_t>(1);
// B1 非全载段流事件：小核模板实例内空闲 ID（全树 2/7 被 polyphase 常量占用，但 tilingKey 单选模板、
// 不同模板不共存于同一二进制，模板内无冲突；评审 C1 修正证据范围）。
constexpr event_t EVENT_ID_B1_PING = static_cast<event_t>(2);
constexpr event_t EVENT_ID_B1_PONG = static_cast<event_t>(6);
constexpr uint32_t SMALL_KERNEL_L0_AB_BUF_SIZE = 64 * 1024;
constexpr uint32_t SMALL_KERNEL_L0C_BUF_SIZE = 256 * 1024;
constexpr uint8_t SHIFT_VALUE_LEN = 58;
constexpr uint8_t FILTER_SIZE_BIT_SHIFT = 8;
constexpr uint8_t FILTER_SIZE_BIT_MASK = 0xFF;
constexpr uint8_t PAD_LIST_IDX_LEFT = 0;
constexpr uint8_t PAD_LIST_IDX_RIGHT = 1;
constexpr uint8_t PAD_LIST_IDX_UP = 2;
constexpr uint8_t PAD_LIST_IDX_DOWN = 3;
constexpr uint8_t LOAD3D_PAD_DOWN_VALUE = 255;
// bias 在 L1 中需按 64B 对齐存放：紧随其后的 scale 数据起始地址要求 64B 对齐，否则触发 AIC error。
// 32B（ONE_BLK_SIZE）对齐无法满足该约束，故 bias 区长度按 64B 向上取整。
constexpr uint32_t SMALL_KERNEL_BIAS_L1_ALIGN_BYTES = 64;
// L1 bank 分离 bank 数：bank0（A1-ping/B1 区/bias/scale 读工作集）与 bank1（A1-pong 预载写流）各占
// 半容量，与 host 侧 SMALL_KERNEL_L1_BANK_CNT 口径一致。
constexpr uint32_t SMALL_KERNEL_L1_BANK_CNT = 2;
// B1 分段双缓冲段数（ping + pong 两段），与 host 侧 B1 段区预算（DB_ON × 单段大小）口径一致。
constexpr uint32_t SMALL_KERNEL_B1_SEG_DB_CNT = 2;

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
          typename biasType, int biasFormat, uint8_t b2Condition, uint8_t kernelSplitMode,
          uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scale0Type = uint64_t,
          int scale0Format = FORMAT_MAX, typename y1Type = yType, typename scale1Type = scale0Type,
          int scale1Format = scale0Format>
class Conv3dDxSmallKernel {
public:
    using L0cT = typename Convolution3DBackprop::GetDstType<dedyType>::Type;

    // A16W8 fractal_z（dedy 2B + filter 1B + FZ）：B1 整 FZG 直搬，nIdx 为物理段号；
    // 其余组合保持原有实现（nIdx 恒 0，按 singleCoreCin 全量驻留）。
    static constexpr bool IS_A16W8_FZ = filterFormat == FORMAT_FRACTAL_Z && sizeof(dedyType) == sizeof(half) &&
                                        sizeof(filterType) == sizeof(int8_t);

    __aicore__ inline Conv3dDxSmallKernel() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
                                __tiling_data_ptr__ Conv3DBackpropInputArch35TilingData* tilingData,
                                GM_ADDR bias = nullptr, GM_ADDR scale0 = nullptr, GM_ADDR y1 = nullptr,
                                GM_ADDR scale1 = nullptr)
    {
        (void)workSpace;
        hasBias_ = bias != nullptr;
        tiling_ = tilingData;
        filterGm_.SetGlobalBuffer((__gm__ filterType*)filter);
        dedyGm_.SetGlobalBuffer((__gm__ dedyType*)dedy);
        yGm_.SetGlobalBuffer((__gm__ yType*)y);
        if (tilingData->dualOutput != 0 && y1 != nullptr) {
            y1Gm_.SetGlobalBuffer((__gm__ y1Type*)y1);
            hasSecondOutput_ = true;
        }
        if (unlikely(hasBias_)) {
            biasGm_.SetGlobalBuffer((__gm__ biasType*)bias);
        }
        if constexpr (GetScaleFormat(scale0Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            scale0Gm_.SetGlobalBuffer((__gm__ scale0Type*)scale0);
        }
        if constexpr (GetScaleFormat(scale1Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (scale1 != nullptr) {
                scale1Gm_.SetGlobalBuffer((__gm__ scale1Type*)scale1);
            }
        }
        ComputeScalarTiling();
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        if (GetAicBlockIdx() >= usedCoreNum_) {
            return;
        }

        CalSmallBlock();
    }

private:
#include "../convolution_3d_backprop/conv3d_bp_small_kernel_func.h"

    __tiling_data_ptr__ Conv3DBackpropInputArch35TilingData* tiling_ = nullptr;
    GlobalTensor<filterType> filterGm_;
    GlobalTensor<dedyType> dedyGm_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<y1Type> y1Gm_;
    GlobalTensor<biasType> biasGm_;
    GlobalTensor<scale0Type> scale0Gm_;
    GlobalTensor<scale1Type> scale1Gm_;

    bool hasBias_ = false;
    bool hasSecondOutput_ = false;
    uint64_t hiWi_ = 0;
    uint64_t diHiWi_ = 0;
    uint64_t doHoWo_ = 0;
    uint64_t hoExpand_ = 0;
    uint64_t woExpand_ = 0;
    uint64_t hkWk_ = 0;
    uint64_t mCnt_ = 0;
    uint64_t nCnt_ = 0;
    uint64_t usedCoreNum_ = 0;
    uint64_t calRound_ = 0;
    uint64_t tailCnt_ = 0;
    uint32_t coutAlign_ = 0;
    uint32_t kTotal_ = 0;
    uint32_t kIter_ = 0;
    uint32_t segCout_ = 0;
    uint32_t segCin_ = 0;
    uint32_t segElemCount_ = 0;
    uint32_t a1ElemCount_ = 0;
    uint32_t a1BufBytes_ = 0;
    uint32_t a1Pbuffer_ = 1;
    uint32_t a1PongOffBytes_ = 0;
    uint32_t b1OffBytes_ = 0;
    uint32_t b1ElemCount_ = 0;
    uint32_t al0BufBytes_ = 0;
    uint32_t bl0BufBytes_ = 0;
    uint32_t l0Pbuffer_ = 1;
    // B1 非全载（L1B 分段）状态：契约仅由 kValueSegment 驱动（host 唯一生产者；0=全载；
    // 与 polyphase 同字段先例语义一致"B1 驻留 K 段大小"）。
    uint32_t b1CinAlign_ = 0;
    uint32_t b1SegK_ = 0;
    uint32_t b1SegD1_ = 0;
    uint32_t b1SegCnt_ = 1;
    uint32_t b1SegElemCount_ = 0;
    uint32_t b1SegBufBytes_ = 0;
    uint32_t b1TotalGseg_ = 0;

    __aicore__ inline void ComputeScalarTiling()
    {
        hiWi_ = static_cast<uint64_t>(tiling_->hi) * tiling_->wi;
        diHiWi_ = static_cast<uint64_t>(tiling_->di) * hiWi_;
        uint64_t hoWo = static_cast<uint64_t>(tiling_->ho) * tiling_->wo;
        doHoWo_ = static_cast<uint64_t>(tiling_->dout) * hoWo;
        hoExpand_ = (static_cast<uint64_t>(tiling_->ho) - 1) * tiling_->strideH + 1;
        woExpand_ = (static_cast<uint64_t>(tiling_->wo) - 1) * tiling_->strideW + 1;
        hkWk_ = static_cast<uint64_t>(tiling_->hk) * tiling_->wk;
        if constexpr (IS_A16W8_FZ) {
            segCout_ = static_cast<uint32_t>(AlignUp(tiling_->coutG, tiling_->c0));
            segCin_ = Convolution3DBackpropFunc::AlignUp16(tiling_->cinG);
            segElemCount_ = static_cast<uint32_t>(static_cast<uint64_t>(segCout_) * hkWk_ * segCin_);
            coutAlign_ = segCout_;
            kTotal_ = static_cast<uint32_t>(static_cast<uint64_t>(segCout_) * tiling_->hk * tiling_->wk);
        } else {
            coutAlign_ = static_cast<uint32_t>(
                DivCeil(static_cast<uint64_t>(tiling_->cout), static_cast<uint64_t>(tiling_->c0)) * tiling_->c0);
            kTotal_ = static_cast<uint32_t>(static_cast<uint64_t>(coutAlign_) * tiling_->hk * tiling_->wk);
        }
        kIter_ = static_cast<uint32_t>(DivCeil(static_cast<uint64_t>(kTotal_), static_cast<uint64_t>(tiling_->baseK)));
        mCnt_ = DivCeil(hiWi_, tiling_->singleCoreM);
        // A16W8 fractal_z 多组时 singleCoreCin 为段宽，nCnt_ 即 Gopt；其余恒 1。
        nCnt_ = DivCeil(static_cast<uint64_t>(tiling_->cin), static_cast<uint64_t>(tiling_->singleCoreCin));
        uint64_t smallTotalCnt = static_cast<uint64_t>(tiling_->batch) * mCnt_ * nCnt_;
        usedCoreNum_ = min(smallTotalCnt, tiling_->coreNum);
        calRound_ = usedCoreNum_ == 0 ? 0 : smallTotalCnt / usedCoreNum_;
        tailCnt_ = usedCoreNum_ == 0 ? 0 : smallTotalCnt - calRound_ * usedCoreNum_;
        uint64_t localHoExpand = CalSmallKernelLocalHo(tiling_->baseM, tiling_->wi, tiling_->hk, tiling_->dilationH,
                                                       hoExpand_);
        a1ElemCount_ = static_cast<uint32_t>(localHoExpand * woExpand_ * coutAlign_);
        a1Pbuffer_ = tiling_->al1Pbuffer == 0 ? 1 : tiling_->al1Pbuffer;
        a1BufBytes_ = a1ElemCount_ * sizeof(dedyType);
        // bank 分离布局（与大核 InitTqueBankSeparated 同理念），偏移 ONE_BLK_SIZE 对齐
        // （bias 起始例外，按 64B 对齐，见 GetBiasL1OffBytes）：
        //   bank0: A1-ping | B1 区 | bias | scale0/scale1（读工作集）；bank1: A1-pong（MTE2 预载写流）
        // B1 区（含分段双缓冲）紧随 A1-ping 之后驻留 bank0，不再排在 A1-pong 后面，使乒乓并发访问错开 bank
        b1OffBytes_ = (a1BufBytes_ + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
        if constexpr (IS_A16W8_FZ) {
            b1ElemCount_ = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->group) * segElemCount_);
        } else {
            b1ElemCount_ = static_cast<uint32_t>(hkWk_ * coutAlign_ *
                                                 Convolution3DBackpropFunc::AlignUp16(tiling_->singleCoreCin));
        }
        l0Pbuffer_ = min(tiling_->al0Pbuffer, tiling_->bl0Pbuffer);
        if (l0Pbuffer_ == 0) {
            l0Pbuffer_ = 1;
        }
        al0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / l0Pbuffer_;
        bl0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / l0Pbuffer_;
        // B1 非全载段几何（复审检查点②：模式谓词守卫——kValueSegment==0/FZ 时直接保持 b1SegCnt_=1，
        // 跳过全部段几何计算，不做 DivCeil(totalD1, 0) 除零）。
        // 全载默认 b1SegK_=kTotal_：段循环退化为单段 [0, kTotal_)；若保持 0 则 segEndK=min(0,kTotal_)=0，
        // k 循环零迭代不计算（板端全载 case 实测发现）。
        // 契约仅由 kValueSegment 驱动（host 唯一生产者，恒为 segD1*k0*hk*wk，天然 hkWk*c0 对齐）；
        // kValueSegment 超 kTotal_ 时 DivCeil(totalD1, segD1)=1 退化为全载，segEndK 的 min() 钳制保证安全。
        // D 轴恒等于 1（小核固有准入）：K 轴 = cout×hk×wk，不含 kd；GM 滤波 NDHWC 步长 = hkWk*cin。
        b1CinAlign_ = Convolution3DBackpropFunc::AlignUp16(tiling_->singleCoreCin);
        b1SegK_ = kTotal_;
        if constexpr (filterFormat != FORMAT_FRACTAL_Z) {
            if (tiling_->kValueSegment != 0) {
                b1SegK_ = static_cast<uint32_t>(tiling_->kValueSegment);
                b1SegD1_ = b1SegK_ / (static_cast<uint32_t>(hkWk_) * tiling_->c0);
                uint32_t totalD1 = coutAlign_ / tiling_->c0;
                b1SegCnt_ = static_cast<uint32_t>(
                    DivCeil(static_cast<uint64_t>(totalD1), static_cast<uint64_t>(b1SegD1_)));
                b1SegElemCount_ = b1SegD1_ * static_cast<uint32_t>(hkWk_) * tiling_->c0 * b1CinAlign_;
                b1SegBufBytes_ = b1SegElemCount_ * sizeof(filterType);
            }
        }
        // A1-pong 驻留 bank1：默认置于 L1 半容量处；B1/bias/scale 溢出 bank0 时 pong 区顺延，避免覆盖。
        // 依赖上方 B1 段几何（GetB1RegionBytes 分段形态），故置于 ComputeScalarTiling 末尾。
        constexpr uint32_t halfL1Size = TOTAL_L1_SIZE / SMALL_KERNEL_L1_BANK_CNT;
        uint32_t bank0EndBytes = GetBank0EndBytes();
        a1PongOffBytes_ = bank0EndBytes > halfL1Size ? bank0EndBytes : halfL1Size;
    }

    __aicore__ inline static uint64_t CalSmallKernelLocalHo(uint64_t maxM, uint64_t wi, uint64_t hk, uint64_t dilationH,
                                                            uint64_t hoExpand)
    {
        uint64_t hiCount = DivCeil(maxM + wi - 1, wi);
        uint64_t receptiveHo = hiCount + (hk - 1) * dilationH;
        return min(receptiveHo, hoExpand);
    }

    __aicore__ inline uint32_t GetB1RegionBytes() const
    {
        // 分段模式 B1 区为双缓冲（ping + pong 两段）；全载为整块（b1ElemCount_）
        return b1SegCnt_ > 1 ? SMALL_KERNEL_B1_SEG_DB_CNT * b1SegBufBytes_ : b1ElemCount_ * sizeof(filterType);
    }

    __aicore__ inline uint32_t GetBiasL1OffBytes() const
    {
        // bias 起始地址须按 64B 对齐：b1OffBytes_ 仅保证 32B（ONE_BLK_SIZE）对齐，当 a1BufBytes_
        // （单缓冲）或 B1 段区 2×b1SegBufBytes_（分段双缓冲）为奇数个 32B 时，按 32B 对齐会使
        // bias 与紧随其后的 scale0 起始地址失去 64B 对齐，触发 AIC error；bias 区长度已按 64B
        // 取整（GetBiasL1SizeBytes），起始地址再按 64B 对齐后 scale0 起始地址即结构性满足约束，
        // 单/双缓冲、全载/分段路径一并覆盖。
        uint32_t afterB1 = b1OffBytes_ + GetB1RegionBytes();
        return DivCeil(afterB1, SMALL_KERNEL_BIAS_L1_ALIGN_BYTES) * SMALL_KERNEL_BIAS_L1_ALIGN_BYTES;
    }

    __aicore__ inline uint32_t GetBiasL1SizeBytes() const
    {
        // bias 区按 64B 对齐，保证后续 scale 起始地址 64B 对齐，避免 AIC error。
        if constexpr (IS_A16W8_FZ) {
            return DivCeil(tiling_->cin * sizeof(biasType), SMALL_KERNEL_BIAS_L1_ALIGN_BYTES) *
                   SMALL_KERNEL_BIAS_L1_ALIGN_BYTES;
        }
        return DivCeil(tiling_->singleCoreCin * sizeof(biasType), SMALL_KERNEL_BIAS_L1_ALIGN_BYTES) *
               SMALL_KERNEL_BIAS_L1_ALIGN_BYTES;
    }

    __aicore__ inline uint32_t GetBiasL1ElemCount() const { return GetBiasL1SizeBytes() / sizeof(biasType); }

    __aicore__ inline uint32_t GetScale0L1OffBytes() const
    {
        uint32_t biasL1OffBytes = GetBiasL1OffBytes();
        uint32_t afterBias = hasBias_ ? biasL1OffBytes + GetBiasL1SizeBytes() : biasL1OffBytes;
        return (afterBias + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline uint32_t GetScale1L1OffBytes() const
    {
        uint32_t afterScale0 = GetScale0L1OffBytes();
        if constexpr (GetScaleFormat(scale0Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                afterScale0 += (IS_A16W8_FZ ? tiling_->cin : tiling_->singleCoreCin) * sizeof(scale0Type);
            }
        }
        return (afterScale0 + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    // scale1 在 L1 中的驻留大小，与 LoadBiasScaleL1/CopyOut 中 scale1L1 的元素数保持一致
    __aicore__ inline uint32_t GetScale1L1SizeBytes() const
    {
        if constexpr (GetScaleFormat(scale1Format) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (hasSecondOutput_ &&
                tiling_->quantMode1 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                return (IS_A16W8_FZ ? tiling_->cin : tiling_->singleCoreCin) * sizeof(scale1Type);
            }
        }
        return 0;
    }

    // bank0 驻留区（A1-ping | B1 区 | bias | scale0 | scale1）末尾，供 bank1 起点顺延判断
    __aicore__ inline uint32_t GetBank0EndBytes() const
    {
        uint32_t endBytes = GetScale1L1OffBytes() + GetScale1L1SizeBytes();
        return (endBytes + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    // A1 乒乓偏移：ping 驻留 bank0 起始，pong 驻留 bank1
    __aicore__ inline uint32_t GetA1OffBytes(uint32_t a1Buf) const { return a1Buf == 0 ? 0 : a1PongOffBytes_; }

    __aicore__ inline void InitStaticL1(uint32_t nIdx)
    {
        if constexpr (IS_A16W8_FZ) {
            // Load B1 fractal_z full load + bias/scale full load cin
            LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
            LoadWeightL1(b1, 0, tiling_->cin, Convolution3DBackpropFunc::AlignUp16(tiling_->cin));
            LoadBiasScaleL1(0, tiling_->cin);
        } else {
            uint32_t nStart = nIdx * tiling_->singleCoreCin;
            uint32_t curN = tiling_->singleCoreCin;
            if (nStart + curN > tiling_->cin) {
                curN = tiling_->cin - nStart;
            }
            if (b1SegCnt_ == 1) {
                // 全载：整块 B1 一次驻留；分段模式 B1 由段流装载（LoadB1SegFirst/PreloadB1Seg），此处跳过
                LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
                LoadWeightL1(b1, nStart, curN, Convolution3DBackpropFunc::AlignUp16(curN));
            }
            LoadBiasScaleL1(nStart, curN);
        }
    }

    __aicore__ inline void PreloadSmallBlockA1(uint32_t batchIdx, uint32_t mIdx, uint32_t nIdx, uint32_t a1Buf)
    {
        uint32_t mStart = mIdx * tiling_->singleCoreM;
        uint32_t curM = tiling_->singleCoreM;
        if (mStart + curM > hiWi_) {
            curM = hiWi_ - mStart;
        }
        uint32_t curMAlign = Convolution3DBackpropFunc::AlignUp16(curM);
        uint32_t localHoStart = 0;
        uint32_t localHoSize = 0;
        uint32_t localPadUp = 0;
        uint32_t localMStart = 0;
        CalcLocalA1Params(mStart, curMAlign, localHoStart, localHoSize, localPadUp, localMStart);
        LocalTensor<dedyType> a1(TPosition::A1, GetA1OffBytes(a1Buf), a1ElemCount_);
        LoadDedyL1(a1, batchIdx, nIdx, localHoStart, localHoSize);
    }

    __aicore__ inline event_t GetA1EventId(uint32_t a1Buf) const
    {
        return a1Buf == 0 ? EVENT_ID_A1_PING : EVENT_ID_A1_PONG;
    }

    __aicore__ inline event_t GetB1EventId(uint32_t b1Buf) const
    {
        return b1Buf == 0 ? EVENT_ID_B1_PING : EVENT_ID_B1_PONG;
    }

    __aicore__ inline void PreloadB1Seg(uint32_t gseg, uint32_t b1Buf, uint32_t nIdx, uint32_t curN, uint32_t curNAlign)
    {
        // B1 段流装载（镜像 A1 预载三段式：Wait 释放 → MTE2 装载 → Set 就绪）。
        // 评审 B-1：段缓冲显式 (offset, size) 构造，禁止父张量 operator[] 切片（dataLen-=offset 语义）。
        event_t eventId = GetB1EventId(b1Buf);
        WaitFlag<HardEvent::MTE1_MTE2>(eventId);
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_ + b1Buf * b1SegBufBytes_, b1SegElemCount_);
        uint32_t segIdx = gseg % b1SegCnt_;
        uint32_t coutStart = segIdx * b1SegD1_ * tiling_->c0;
        uint32_t segCout = b1SegD1_ * tiling_->c0;
        LoadWeightL1Seg(b1, nIdx * tiling_->singleCoreCin, curN, curNAlign, coutStart, segCout);
        SetFlag<HardEvent::MTE2_MTE1>(eventId);
    }

    __aicore__ inline void CalSmallBlockSingleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                     uint32_t mIdx, uint32_t nIdx)
    {
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            bool needReuseA1 = roundIdx + 1 < curRound;
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
            PreloadSmallBlockA1(batchIdx, mIdx, nIdx, 0);
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_A1_PING);
            CalSmallBlockCore(batchIdx, mIdx, nIdx, 0, needReuseA1, static_cast<uint32_t>(roundIdx) * b1SegCnt_);
            if (needReuseA1) {
                basicIdx += usedCoreNum_;
                CalSmallBlockIdx(basicIdx, batchIdx, mIdx, nIdx);
            }
        }
    }

    __aicore__ inline void CalSmallBlockDoubleBuffer(uint64_t curRound, uint64_t basicIdx, uint32_t batchIdx,
                                                     uint32_t mIdx, uint32_t nIdx)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
        PreloadSmallBlockA1(batchIdx, mIdx, nIdx, 0);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_A1_PING);
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t curA1Buf = static_cast<uint32_t>(roundIdx & 1U);
            bool hasNext = roundIdx + 1 < curRound;
            bool needReuseA1 = roundIdx + 2 < curRound;
            uint32_t nextBatchIdx = 0;
            uint32_t nextMIdx = 0;
            uint32_t nextNIdx = 0;
            if (hasNext) {
                basicIdx += usedCoreNum_;
                CalSmallBlockIdx(basicIdx, nextBatchIdx, nextMIdx, nextNIdx);
                event_t nextA1EventId = GetA1EventId(curA1Buf ^ 1U);
                WaitFlag<HardEvent::MTE1_MTE2>(nextA1EventId);
                PreloadSmallBlockA1(nextBatchIdx, nextMIdx, nextNIdx, curA1Buf ^ 1U);
                SetFlag<HardEvent::MTE2_MTE1>(nextA1EventId);
            }
            CalSmallBlockCore(batchIdx, mIdx, nIdx, curA1Buf, needReuseA1, static_cast<uint32_t>(roundIdx) * b1SegCnt_);
            if (hasNext) {
                batchIdx = nextBatchIdx;
                mIdx = nextMIdx;
                nIdx = nextNIdx;
            }
        }
    }

    __aicore__ inline void CalSmallBlock()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        uint64_t curRound = calRound_ + (blockIdx < tailCnt_ ? 1 : 0);
        uint32_t batchIdx = 0;
        uint32_t mIdx = 0;
        uint32_t nIdx = 0;
        CalSmallBlockIdx(blockIdx, batchIdx, mIdx, nIdx);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
        if (a1Pbuffer_ > 1 && curRound > 1) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PONG);
        }
        if (b1SegCnt_ > 1) {
            // B1 段流启动（镜像 A1 预置臂 + prime）：gseg0 装载入 ping，Wait 由预置臂直通；
            // MTE2 与 bias/scale 同 pipe 顺序执行，就绪由消费门 Wait<MTE2_MTE1> 独立配对。
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_B1_PING);
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_B1_PONG);
            uint32_t segNStart = nIdx * tiling_->singleCoreCin;
            uint32_t segCurN = tiling_->singleCoreCin;
            if (segNStart + segCurN > tiling_->cin) {
                segCurN = tiling_->cin - segNStart;
            }
            b1TotalGseg_ = static_cast<uint32_t>(curRound) * b1SegCnt_;
            PreloadB1Seg(0, 0, nIdx, segCurN, Convolution3DBackpropFunc::AlignUp16(segCurN));
        }
        InitStaticL1(nIdx);
        if (a1Pbuffer_ == 1) {
            CalSmallBlockSingleBuffer(curRound, blockIdx, batchIdx, mIdx, nIdx);
        } else {
            CalSmallBlockDoubleBuffer(curRound, blockIdx, batchIdx, mIdx, nIdx);
        }
    }

    __aicore__ inline void CalSmallBlockIdx(uint64_t basicBlockIdx, uint32_t& batchIdx, uint32_t& mIdx, uint32_t& nIdx)
    {
        uint64_t mnCnt = mCnt_ * nCnt_;
        batchIdx = static_cast<uint32_t>(basicBlockIdx / mnCnt);
        basicBlockIdx -= static_cast<uint64_t>(batchIdx) * mnCnt;
        mIdx = basicBlockIdx / nCnt_;
        basicBlockIdx -= static_cast<uint64_t>(mIdx) * nCnt_;
        nIdx = basicBlockIdx;
    }

    __aicore__ inline bool GetSmallBlockRange(uint32_t mIdx, uint32_t nIdx, uint32_t& mStart, uint32_t& nStart,
                                              uint32_t& curM, uint32_t& curN) const
    {
        mStart = mIdx * tiling_->singleCoreM;
        nStart = nIdx * tiling_->singleCoreCin;
        if (mStart >= hiWi_ || nStart >= tiling_->cin) {
            return false;
        }
        curM = static_cast<uint32_t>(tiling_->singleCoreM);
        if (mStart + curM > hiWi_) {
            curM = static_cast<uint32_t>(hiWi_ - mStart);
        }
        curN = static_cast<uint32_t>(tiling_->singleCoreCin);
        if (nStart + curN > tiling_->cin) {
            curN = tiling_->cin - nStart;
        }
        return true;
    }

    __aicore__ inline void PrepareSmallBlockChannelWise(uint32_t curN, uint32_t nStart)
    {
        if (hasBias_) {
            LoadBiasToBT(curN, nStart);
        }
    }

    __aicore__ inline void CalSmallBlockMmad(const LocalTensor<dedyType>& a1, const LocalTensor<filterType>& b1,
                                             LocalTensor<L0cT>& c0, uint32_t localHoSize, uint32_t localPadUp,
                                             uint32_t localMStart, uint32_t curMAlign, uint32_t curNAlign,
                                             uint32_t curN, uint32_t nIdx, event_t a1EventId, bool needReuseA1,
                                             uint32_t b1SegBase)
    {
        // FZ 全载分段寻址基址（现网句不变）；分段模式不使用（b1SegCnt_>1 时走显式构造的段缓冲）
        const LocalTensor<filterType> b1FzSeg = b1[IS_A16W8_FZ ? static_cast<uint32_t>(nIdx) * segElemCount_ : 0];
        MmadParams mmCommand;
        mmCommand.m = curMAlign;
        mmCommand.n = curNAlign;
        bool firstMmad = true;
#if __FIXED_POINT_ONLY_CUBE_TO_L0C__
        if constexpr (std::is_same<dedyType, half>::value) {
            mmCommand.fixShiftVal = tiling_->fixedShiftVal;
        }
#endif
        // L0 乒乓计数：round 内跨段连续、每 round 重置（与原 kIter 语义严格一致）；
        // B1 段流（gseg）与 L0 乒乓（kIterAbs）相互解耦（评审 C3）。
        uint32_t kIterAbs = 0;
        for (uint32_t seg = 0; seg < b1SegCnt_; ++seg) {
            uint32_t gseg = b1SegBase + seg;
            uint32_t b1Buf = b1SegCnt_ > 1 ? (gseg & 1U) : 0;
            // 评审 B-1：分段模式段缓冲显式 (offset, size) 构造；全载沿用 b1FzSeg（现网句）
            LocalTensor<filterType> b1Cur = (b1SegCnt_ > 1) ? LocalTensor<filterType>(
                                                                  TPosition::B1, b1OffBytes_ + b1Buf * b1SegBufBytes_,
                                                                  b1SegElemCount_) :
                                                              b1FzSeg;
            uint32_t segStartK = seg * b1SegK_;
            uint32_t segEndK = min(segStartK + b1SegK_, kTotal_);
            if (b1SegCnt_ > 1 && gseg + 1 < b1TotalGseg_) {
                // 预载下一段（跨 round 连续段流：本 round 末段预载下一 round 段 0），与当前段计算重叠
                PreloadB1Seg(gseg + 1, b1Buf ^ 1U, nIdx, curN, curNAlign);
            }
            bool lastSeg = (seg + 1 == b1SegCnt_);
            for (uint32_t kOff = segStartK; kOff < segEndK; kOff += tiling_->baseK, ++kIterAbs) {
                uint32_t curK = min(tiling_->baseK, segEndK - kOff);
                uint32_t buf = l0Pbuffer_ == 1 ? 0 : (kIterAbs & 1);
                event_t eventId = static_cast<event_t>(buf);
                LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
                LocalTensor<filterType> b0(TPosition::B2, buf * bl0BufBytes_, bl0BufBytes_ / sizeof(filterType));
                WaitFlag<HardEvent::M_MTE1>(eventId);
                LoadAL0(a0, a1, localHoSize, localPadUp, localMStart, curMAlign, kOff, curK);
                // B1 段数据只需在 B(L1->L0) 装载前到位：把段就绪等待下沉到首个 k 块，
                // 使 A 装载不被 B1 段搬运阻塞（L1 ping 到位即可继续，无需等整段之外的额外同步）。
                if (b1SegCnt_ > 1 && kOff == segStartK) {
                    WaitFlag<HardEvent::MTE2_MTE1>(GetB1EventId(b1Buf));
                }
                LoadBL0(b0, b1Cur, kOff - segStartK, curK, curNAlign);
                SetFlag<HardEvent::MTE1_M>(eventId);
                WaitFlag<HardEvent::MTE1_M>(eventId);
                bool segLastK = kOff + tiling_->baseK >= segEndK;
                if (b1SegCnt_ > 1 && segLastK && gseg + SMALL_KERNEL_B1_SEG_DB_CNT < b1TotalGseg_) {
                    // 本段 buffer 将被 gseg+2 装载覆写才需释放（镜像 A1 的 needReuseA1 同构判定）
                    SetFlag<HardEvent::MTE1_MTE2>(GetB1EventId(b1Buf));
                }
                if (lastSeg && segLastK && needReuseA1) {
                    SetFlag<HardEvent::MTE1_MTE2>(a1EventId);
                }
                mmCommand.k = curK;
                // unitFlag：C0（L0C）读写状态交硬件管理——非末次累加 ENABLE_ONLY（写后仍可写），
                // 末次累加 WITH_FLIP（写后翻为 FIX 可读，fixpipe 硬件等待该翻转）。
                // isLastMmad 同时覆盖全载（b1SegCnt_==1）与 B1 分段（lastSeg 末段）形态。
                bool isLastMmad = lastSeg && segLastK;
                mmCommand.unitFlag = isLastMmad ? conv::UNIT_FLAG_ENABLE_WITH_FLIP : conv::UNIT_FLAG_ENABLE_ONLY;
                if (firstMmad && hasBias_) {
                    LocalTensor<L0cT> biasBT(TPosition::C2, 0, Convolution3DBackpropFunc::AlignUp16(curN));
                    mmCommand.cmatrixInitVal = false;
                    mmCommand.cmatrixSource = true;
                    mmCommand.isBias = true;
                    Mmad(c0, a0, b0, biasBT, mmCommand);
                } else {
                    mmCommand.cmatrixInitVal = firstMmad;
                    mmCommand.cmatrixSource = false;
                    mmCommand.isBias = false;
                    Mmad(c0, a0, b0, mmCommand);
                }
                firstMmad = false;
                SetFlag<HardEvent::M_MTE1>(eventId);
            }
        }
        // MTE2→FIX 同步（对应 MTE2 pingpong 流）：置位随本块 MTE2 流尾入队——覆盖本块发射窗内的
        // A1 ping/pong 预载、B1 段 ping/pong 预载以及 bias/scale 静态装载；与 CalSmallBlockCore 中
        // CopyOut 前的 WaitFlag<MTE2_FIX> 配对，把 Fixpipe 发射点约束在 MTE2 pingpong 流之后
        // （fixpipe 的 L1 读源 scale 已落位，仿真口径下 Fixpipe 不越过 MTE2 流过早发射）。
        SetFlag<HardEvent::MTE2_FIX>(EVENT_ID_MTE2_FIX);
    }

    __aicore__ inline void CalSmallBlockCore(uint32_t batchIdx, uint32_t mIdx, uint32_t nIdx, uint32_t a1Buf,
                                             bool needReuseA1, uint32_t b1SegBase)
    {
        uint32_t mStart = 0;
        uint32_t nStart = 0;
        uint32_t curM = 0;
        uint32_t curN = 0;
        if (!GetSmallBlockRange(mIdx, nIdx, mStart, nStart, curM, curN)) {
            return;
        }

        LocalTensor<dedyType> a1(TPosition::A1, GetA1OffBytes(a1Buf), a1ElemCount_);
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, SMALL_KERNEL_L0C_BUF_SIZE / sizeof(L0cT));
        uint32_t curMAlign = Convolution3DBackpropFunc::AlignUp16(curM);
        uint32_t curNAlign = Convolution3DBackpropFunc::AlignUp16(curN);
        event_t a1EventId = GetA1EventId(a1Buf);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);
        uint32_t localHoStart = 0;
        uint32_t localHoSize = 0;
        uint32_t localPadUp = 0;
        uint32_t localMStart = 0;
        CalcLocalA1Params(mStart, curMAlign, localHoStart, localHoSize, localPadUp, localMStart);
        WaitFlag<HardEvent::MTE2_MTE1>(a1EventId);
        PrepareSmallBlockChannelWise(curN, nStart);

        CalSmallBlockMmad(a1, b1, c0, localHoSize, localPadUp, localMStart, curMAlign, curNAlign, curN, nIdx, a1EventId,
                          needReuseA1, b1SegBase);

        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);

        // MTE2→FIX：Fixpipe 发射前等待 MTE2 pingpong 流排空至本块流尾（置位点为 CalSmallBlockMmad
        // 末尾），与上述 SetFlag<MTE2_FIX> 逐块配对；C0 数据就绪仍由 unitFlag 硬件状态机保证。
        WaitFlag<HardEvent::MTE2_FIX>(EVENT_ID_MTE2_FIX);

        // unitFlag 硬件同步已接管 M→FIX / FIX→M 两个方向（末次 mmad WITH_FLIP 写后翻为 FIX 可读、
        // fixpipe WITH_FLIP 读后翻回 MAD 可写），原 SetFlag/WaitFlag<HardEvent::M_FIX>/<FIX_M> 软件同步对删除
        // （镜像 conv2d_small_kernel；收尾依赖 kernel 结束硬件排空 FIX 队列）。
        CopyOut(c0, batchIdx, mStart, nStart, curM, curMAlign, curN);
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
