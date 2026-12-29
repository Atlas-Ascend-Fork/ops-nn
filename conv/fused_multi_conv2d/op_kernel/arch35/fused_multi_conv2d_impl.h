/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_IMPL_H
#define FUSED_MULTI_CONV2D_IMPL_H

#include <cstdint>

#ifndef FC2D_FIXED_EVID
#define FC2D_FIXED_EVID 0
#endif

#include "fused_multi_conv2d_tensorutils.h"
#include "fused_multi_conv2d_geometry.h"
#include "fused_multi_conv2d_common.h"
#include "../fused_multi_conv2d_tiling_key.h"

// GET_TILING_DATA 生成的主机 tiling 结构（构建系统按 tiling.h 生成、强制包含进入口 cpp）。
// 此处仅前置声明，为模板参数 TilingT 提供缺省类型——类模板参数在有默认值的参数之后必须
// 全部带默认值；实际类型始终由入口实参推导绑定，缺省值不参与实例化。
struct FusedMultiConv2dTilingData;

namespace FusedMultiConv2d {

namespace S = FusedMultiConv2dShape;

#ifndef DTYPE_X
#define DTYPE_X half
#endif

#ifndef DTYPE_FILTER1
#ifdef ORIG_DTYPE_FILTERS
template <int Code>
struct FilterTypeOf;
template <>
struct FilterTypeOf<DT_FLOAT16> {
    using T = half;
};
template <>
struct FilterTypeOf<DT_INT8> {
    using T = int8_t;
};
template <int Code>
using FilterTypeOfT = typename FilterTypeOf<Code>::T;
#define DTYPE_FILTER1 FilterTypeOfT<ORIG_DTYPE_FILTERS>
#else

#define DTYPE_FILTER1 DTYPE_X
#endif
#endif
#ifndef DTYPE_FILTER2
#define DTYPE_FILTER2 DTYPE_FILTER1
#endif
#ifndef DTYPE_Y
#define DTYPE_Y DTYPE_X
#endif

namespace geom_detail {
template <typename A, typename B>
struct SameT {
    static constexpr bool value = false; // 两个类型是否相同。
};
template <typename A>
struct SameT<A, A> {
    static constexpr bool value = true; // 两个类型是否相同。
};
template <bool C, typename T, typename F>
struct Choose {
    using type = T;
};
template <typename T, typename F>
struct Choose<false, T, F> {
    using type = F;
};
} // namespace geom_detail

template <typename X_, typename W_, typename Mid_, typename Y_>
struct Cfg {
    using XT = X_;
    using FmT = X_;
    using WtT = W_;
    using MidT = Mid_;
    using OutT = Y_;
    using AccT = int32_t;

    static constexpr bool INPUT_IS_FP16 = geom_detail::SameT<X_, half>::value;  // 输入是否为半精度。
    static constexpr bool WEIGHT_IS_FP16 = geom_detail::SameT<W_, half>::value; // 权重是否为半精度。
    static constexpr bool MID_IS_FP16 = geom_detail::SameT<Mid_, half>::value;  // 中间结果是否为半精度。

    static constexpr bool BIAS_IS_FP16 = INPUT_IS_FP16 && WEIGHT_IS_FP16 && MID_IS_FP16; // 偏置是否使用半精度。

    using BiasT = typename geom_detail::Choose<BIAS_IS_FP16, half, int32_t>::type;

    static constexpr int ELEM_BYTES = (int)sizeof(X_);                         // 输入元素字节数。
    static constexpr int WEIGHT_ELEM_BYTES = (int)sizeof(W_);                  // 权重元素字节数。
    static constexpr int MID_ELEM_BYTES = (int)sizeof(Mid_);                   // 中间元素字节数。
    static constexpr int BIAS_ELEM_BYTES = (int)sizeof(BiasT);                 // 偏置元素字节数。
    static constexpr int L0A1_SLOT_ELEMS = S::L0A_SLOT_BYTES / ELEM_BYTES;     // 第一层单个 L0A 槽元素数。
    static constexpr int L0A2_SLOT_ELEMS = S::L0A_SLOT_BYTES / MID_ELEM_BYTES; // 第二层单个 L0A 槽元素数。

    static constexpr bool OUT_IS_FP16 = geom_detail::SameT<Y_, half>::value; // 输出是否为半精度。
    static constexpr bool NEEDS_Q1_TABLE = !MID_IS_FP16;                     // 第一层是否读取重量化表。
    static constexpr bool NEEDS_Q2_TABLE = !OUT_IS_FP16;                     // 第二层是否读取重量化表。

    static constexpr bool NEEDS_DEQ_TABLE = OUT_IS_FP16 && !MID_IS_FP16; // 第二层是否读取反量化表。
    static constexpr bool CONV1_USES_FIX_SHIFT = INPUT_IS_FP16;          // 第一层是否使用矩阵乘定标。
    static constexpr bool CONV2_USES_FIX_SHIFT = MID_IS_FP16;            // 第二层是否使用矩阵乘定标。
};

using DefaultCfg = Cfg<DTYPE_X, DTYPE_FILTER1, DTYPE_FILTER2, DTYPE_Y>;

using XT = DefaultCfg::XT;
using FmT = DefaultCfg::FmT;
using WtT = DefaultCfg::WtT;
using MidT = DefaultCfg::MidT;
using OutT = DefaultCfg::OutT;
using AccT = DefaultCfg::AccT;

using S::FIX_SHIFT_LEN_A16W16;

constexpr int L0A_BYTES = S::L0A_BYTES;
constexpr int BT_BYTES = S::BT_BYTES;

constexpr int L0A_SLOT_BYTES = S::L0A_SLOT_BYTES;
constexpr int L0A_SLOT_ELEMS = DefaultCfg::L0A1_SLOT_ELEMS;
constexpr int L0A_S0_ADDR = 0;
constexpr int L0A_S1_ADDR = L0A_S0_ADDR + L0A_SLOT_BYTES;
constexpr int L0B_ADDR = 0;
constexpr int L0C_ADDR = 0;

constexpr int BT_SLOT_ELEMS = S::BT_SLOT_ELEMS;
constexpr int BT_S0_ADDR = 0;
constexpr int BT_S1_ADDR = BT_S0_ADDR + S::BT_SLOT1_BYTE_OFF;

// 保存同一核跨分块复用的数据；C 选择数据通路，PROFILE 固定权重分段与 L0C 策略（-1 为
// 通用路径），W1_RING/W2_RING/CO_LOAD 编译期固化两层权重是否环形不全载（wStage≠0）与
// L0B 共载（key bit4/5/6，参考 conv2d_v2 SmallKernel 的场景模板拆分），TilingT 为主机
// tiling 结构（GET_TILING_DATA 生成的类型）——以 const 引用整链携带，不拷贝为 KernelArgs，
// 配合 FORCE_TILING_CONST_PROPAGATION 使 tiling 字段可实例化为编译期常量（conv2d_v2 同款）。
// 注意：场景差异一律经模板参数 + if constexpr 在本类内折叠（单类方案，同 conv2d_v2）；
// 禁止子类 shadow 钩子——基类流水内的非限定调用静态绑定到基类版本，子类覆写不可达。
template <typename C, int PROFILE = -1, bool CO_LOAD = false, bool W1_RING = false, bool W2_RING = false,
          typename TilingT = FusedMultiConv2dTilingData>
class KernelExecutor {
    using XT = typename C::XT;
    using FmT = typename C::FmT;
    using WtT = typename C::WtT;
    using MidT = typename C::MidT;
    using OutT = typename C::OutT;
    using AccT = typename C::AccT;
    using BiasT = typename C::BiasT;
    static constexpr bool MID_IS_FP16 = C::MID_IS_FP16;       // 中间结果是否为半精度。
    static constexpr int WEIGHT_BYTES = C::WEIGHT_ELEM_BYTES; // 权重元素字节数。
    static constexpr bool SPECIALIZED = PROFILE >= 0;         // 是否使用整宽专用路径。
    static constexpr bool FIRST_SEGMENTED = (PROFILE & FusedMultiConv2dTilingKey::FIRST_SEGMENTED) != 0; // 第一层分段。
    static constexpr bool SECOND_SEGMENTED = (PROFILE & FusedMultiConv2dTilingKey::SECOND_SEGMENTED) !=
                                             0;                                                    // 第二层分段。
    static constexpr bool FIRST_L0C_PP = (PROFILE & FusedMultiConv2dTilingKey::FIRST_L0C_PP) != 0; // 第一层 L0C 双槽。
    static constexpr bool SECOND_L0C_PP = (PROFILE & FusedMultiConv2dTilingKey::SECOND_L0C_PP) !=
                                          0; // 第二层 L0C 双槽。
    // 共载场景常量：key bit6 编译期固化，K 循环内共载分支经此折叠（host 按
    // 两层分段+双槽+段内单块选择 key）。
    static constexpr bool CO_LOAD_ON = CO_LOAD;

    // 判断该层是否使用 L1 环形权重区：专用实例（SPECIALIZED）由 key 位（W1_RING/W2_RING）
    // 编译期折叠为常量、分支死代码消除；GENERAL 实例（key 0，含切列+ring 组合）运行时按
    // wStage 兜底——与旧版 GENERAL 语义一致，避免 ring 用例误走 landed 平铺读（越界）。
    __aicore__ inline bool FirstWeightStreamed() const
    {
        if constexpr (SPECIALIZED) {
            return W1_RING;
        }
        return tiling.w1Stage != 0;
    }

    // 判断第二层是否使用 L1 环形权重区；折叠/兜底语义同上。
    __aicore__ inline bool SecondWeightStreamed() const
    {
        if constexpr (SPECIALIZED) {
            return W2_RING;
        }
        return tiling.w2Stage != 0;
    }

    struct MatrixTile {
        int tileIndex;                 // 当前 M 块索引。
        int weightSlotParity;          // 当前 M 块首个权重段的 L0B 槽奇偶。
        int positionStart;             // 当前 M 块在展开平面的起点。
        int positionCount;             // 当前 M 块的有效位置数。
        LocalTensor<AccT> accumulator; // 当前 M 块的 L0C 视图。
    };
    TPipe pipeline;        // 当前核流水事件分配器，早于事件成员构造。
    const TilingT& tiling; // 主机 tiling 结构（const 整链携带，支持常量实例化）。

public:
    // 建立张量视图；inputAddress 为输入，weight1Address/weight2Address 为权重，bias1Address/bias2Address 为偏置，
    // dequant2Address/quant1Address/quant2Address 为定标表，outputAddress 为输出，args 为执行参数。
    __aicore__ inline KernelExecutor(GM_ADDR inputAddress, GM_ADDR weight1Address, GM_ADDR bias1Address,
                                     GM_ADDR weight2Address, GM_ADDR bias2Address, GM_ADDR dequant2Address,
                                     GM_ADDR quant1Address, GM_ADDR quant2Address, GM_ADDR outputAddress,
                                     const TilingT& tilingData)
        : tiling(tilingData)
    {
        InitGeometry();
        PreloadBootstrap(inputAddress, weight1Address, bias1Address, bias2Address, dequant2Address, quant1Address,
                         quant2Address);
        InitGlobalTensors(weight2Address, outputAddress);
        InitLocalTensors();
    }

    // 执行单个 band 的完整流水；FIRST/LAST 在编译期折叠首/末 band 专属分支
    // （初始输入装载与表落位、末 band 预取终止等），稳态 band 路径无这些判断。
    // 返回 false 表示退化窗口，终止本核任务循环。
    template <bool FIRST, bool LAST>
    __aicore__ inline bool RunBand()
    {
        if (!BeginBand<FIRST, LAST>()) {
            return false;
        }
        PrepareFirstLayer<FIRST>();
        ComputeFirstLayer<FIRST>();
        PrefetchNextInput();
        PrepareSecondLayer<FIRST>();
        ComputeSecondLayer();
        FinishBand();
        return true;
    }

    // 执行本核连续输出块，并在退出前归还预置事件许可；无参数。
    // band 循环按 首/中/末 拆分调用：一次性工作只在首 band 实例中存在，
    // 中段循环体为纯净的稳态流水（band 切换 scalar 优化）。
    __aicore__ inline void Run()
    {
        if (taskBegin >= taskEnd) {
            initialL1Free.set();
            return;
        }
        const int lastTask = taskEnd - 1;
        taskIndex = taskBegin;
        if (taskBegin == lastTask) {
            RunBand<true, true>();
        } else if (RunBand<true, false>()) {
            bool alive = true;
            for (taskIndex = taskBegin + 1; taskIndex < lastTask; ++taskIndex) {
                if (!RunBand<false, false>()) {
                    alive = false;
                    break;
                }
            }
            if (alive) {
                taskIndex = lastTask;
                RunBand<false, true>();
            }
        }
        initialL1Free.set();
    }

protected:
    // 两层槽地址与事件保持一致时，允许上一 band 尾部 Fixpipe 与下一 band 的矩阵乘重叠；无参数。
    __aicore__ inline bool UsesSharedAccumulatorSlots() const
    {
        return tiling.l0cStride != 0 && tiling.l0cStride == tiling.l0cStride2;
    }

    // 判断当前层权重是否整套驻留 L0B；专用路径由 key 固定结果，无参数。
    __aicore__ inline bool FirstWeightResident() const
    {
        if constexpr (SPECIALIZED) {
            return !FIRST_SEGMENTED;
        }
        return tiling.l0bChunks1 == 1;
    }

    // 判断第二层权重是否整套驻留 L0B；无参数。
    __aicore__ inline bool SecondWeightResident() const
    {
        if constexpr (SPECIALIZED) {
            return !SECOND_SEGMENTED;
        }
        return tiling.l0bChunks2 == 1;
    }

    // 是否启用 L0B 共载路径（编译期，由 tiling key 的 CO_LOAD 位固化；host SelectKey 按
    // 两层均分段、L0B 双槽且段内单块选择）。K>1（段内多块）的扁平共载路径两组板上
    // 用例均 trap（原因待定位），key 位即已排除。
    __aicore__ inline bool UseCoLoadL0b() const { return CO_LOAD_ON; }

    // 绑定 GM 地址；inputAddress 为输入，weight1Address/weight2Address 为权重，bias1Address/bias2Address 为偏置，
    // dequant2Address/quant1Address/quant2Address 为定标表，outputAddress 为输出。
    __aicore__ inline void InitGlobalTensors(GM_ADDR weight2Address, GM_ADDR outputAddress)
    {
        weight2Global.SetGlobalBuffer((__gm__ WtT*)weight2Address);
        outputGlobal.SetGlobalBuffer((__gm__ OutT*)outputAddress);
    }

    // 保存对齐尺寸和定标参数；无参数。
    __aicore__ inline void InitGeometry()
    {
        landFirstWeightsInPieces = !FirstWeightStreamed() && !FirstWeightResident();
        // 2.6：共载 landed 模式下 w1 不在 Bootstrap 落位（否则排在首块 fmap 装载之前拖慢 conv1 起跑），
        // 改为首个 Load3D 之后落位，与 fmap 装载和 A 装载错峰；B 装载前等 w1L1Ready。
        landW1AfterInput = UseCoLoadL0b() && !FirstWeightStreamed();
        if (landW1AfterInput) {
            landFirstWeightsInPieces = false;
        }
        fixShiftIn1 = C::CONV1_USES_FIX_SHIFT ? (uint8_t)tiling.fixedShift1 : 0;
        fixShiftIn2 = C::CONV2_USES_FIX_SHIFT ? (uint8_t)tiling.fixedShift2 : 0;

        fixShiftOut1 = C::MID_IS_FP16 ? (uint8_t)(FIX_SHIFT_LEN_A16W16 - (int)tiling.fixedShift1) : 0;
        fixShiftOut2 = C::CONV2_USES_FIX_SHIFT ? (uint8_t)(FIX_SHIFT_LEN_A16W16 - (int)tiling.fixedShift2) : 0;
        biasShift1 = C::BIAS_IS_FP16 ? fixShiftOut1 : 0;
        biasShift2 = C::BIAS_IS_FP16 ? fixShiftOut2 : 0;
    }

    // 按主机分配的字节地址建立 L1/L0/BT 视图；两层 L0A 共用 ping/pong 地址，无参数。
    __aicore__ inline void InitLocalTensors()
    {
        intermediateL1 = TensorAt<TPosition::A1, MidT>(tiling.midAddr, tiling.midElems);
        weight2L1 = TensorAt<TPosition::A1, WtT>(tiling.w2Addr, tiling.w2Elems);

        inputL0A.InitAt(L0A_S0_ADDR, C::L0A1_SLOT_ELEMS);
        intermediateL0A.InitAt(L0A_S0_ADDR, C::L0A2_SLOT_ELEMS);
        accumulatorL0C = TensorAt<TPosition::CO1, AccT>(L0C_ADDR, tiling.l0cElems);
    }

    // 解码本核起始分块，并使 L0C 事件许可数与物理缓存槽数一致；无参数。
    __aicore__ inline void InitTaskRange()
    {
        taskBegin = tiling.chunksPerCore * (int)GetBlockIdx();
        taskEnd = Min(tiling.chunkTotal, tiling.chunksPerCore * ((int)GetBlockIdx() + 1));

        const int tasksPerBatch = tiling.nchunk * tiling.nwseg;
        batchIndex = (tasksPerBatch > 0) ? (taskBegin / tasksPerBatch) : 0;
        int batchTaskOffset = taskBegin - batchIndex * tasksPerBatch;
        if (tiling.nwseg == 1) {
            rowBandIndex = batchTaskOffset;
            columnSegmentIndex = 0;
        } else {
            rowBandIndex = batchTaskOffset / tiling.nwseg;
            columnSegmentIndex = batchTaskOffset - rowBandIndex * tiling.nwseg;
        }

        accumulatorSlotCount = (tiling.l0cStride == 0) ? 1 : 2;
    }

    // 预载常驻权重、偏置与定标表，并将两层偏置写入各自 BT 区域；无参数。
    __aicore__ inline void PreloadBootstrap(GM_ADDR inputAddress, GM_ADDR weight1Address, GM_ADDR bias1Address,
                                            GM_ADDR bias2Address, GM_ADDR dequant2Address, GM_ADDR quant1Address,
                                            GM_ADDR quant2Address)
    {
        firstBandPreloaded = true;
        inputGlobal.SetGlobalBuffer((__gm__ XT*)inputAddress);
        weight1Global.SetGlobalBuffer((__gm__ WtT*)weight1Address);
        inputL1 = TensorAt<TPosition::A1, FmT>(tiling.fmAddr, tiling.fmElems);
        weight1L1 = TensorAt<TPosition::A1, WtT>(tiling.w1Addr, tiling.w1Elems);
        weightL0B = TensorAt<TPosition::B2, WtT>(L0B_ADDR, tiling.l0bElems);

        const bool preloadW1 = !FirstWeightStreamed() && !landFirstWeightsInPieces && !landW1AfterInput;
        initialL1Free.wait();
        if (preloadW1) {
            GM2L1(weight1L1, weight1Global, 1, tiling.w1Elems * WEIGHT_BYTES / 32, 0, 0);
            w1L1Ready.set();
        }
        InitTaskRange();
        if (taskBegin < taskEnd) {
            taskIndex = taskBegin;
            MakeCurrentBand();
            if (currentBand.conv1Tile.n != 0) {
                inputBatchOffset = batchIndex * tiling.xPlane;
                outputBatchOffset = batchIndex * tiling.yPlane;
                intermediatePositions = currentBand.conv1MPerBand;
                initialInputRows = 0;
                inputL1Free.wait();
                inputLoadSpec = S::MakeFmLoadSpec(tiling.cin, tiling.c0, tiling.tileK1, tiling.l0bChunks1, tiling.nwseg,
                                                  currentBand.conv1Tile.n);
                splitFirstInputLoad = inputLoadSpec.n == 2;
                LoadInitialInput();
                inputL1Ready.set();
                if (taskIndex + 1 < taskEnd) {
                    PrepareNextInputWindow<false>();
                } else {
                    PrepareNextInputWindow<true>();
                }
            } else {
                firstBandEmpty = true;
            }
        } else {
            firstBandEmpty = true;
        }

        bias1Global.SetGlobalBuffer((__gm__ BiasT*)bias1Address);
        bias2Global.SetGlobalBuffer((__gm__ BiasT*)bias2Address);
        dequant2Global.SetGlobalBuffer((__gm__ uint64_t*)dequant2Address);
        quant1Global.SetGlobalBuffer((__gm__ uint64_t*)quant1Address);
        quant2Global.SetGlobalBuffer((__gm__ uint64_t*)quant2Address);
        constexpr int SEG_TENSOR_ALIGN = 64;
        const int bias1Elements = S::Align(tiling.cout1 * (int)sizeof(BiasT), SEG_TENSOR_ALIGN) / (int)sizeof(BiasT);
        const int bias2Elements = S::Align(tiling.cout2 * (int)sizeof(BiasT), SEG_TENSOR_ALIGN) / (int)sizeof(BiasT);
        const int dequant2Elements = S::Align(tiling.cout2 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) /
                                     (int)sizeof(uint64_t);
        const int quant1Elements = S::Align(tiling.cout1 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) /
                                   (int)sizeof(uint64_t);
        const int quant2Elements = S::Align(tiling.cout2 * (int)sizeof(uint64_t), SEG_TENSOR_ALIGN) /
                                   (int)sizeof(uint64_t);
        bias1L1 = TensorAt<TPosition::A1, BiasT>(tiling.b1Addr, bias1Elements);
        bias2L1 = TensorAt<TPosition::A1, BiasT>(tiling.b2Addr, bias2Elements);
        dequant2L1 = TensorAt<TPosition::A1, uint64_t>(tiling.dq2Addr, dequant2Elements);
        quant1L1 = TensorAt<TPosition::A1, uint64_t>(tiling.q1Addr, quant1Elements);
        quant2L1 = TensorAt<TPosition::A1, uint64_t>(tiling.q2Addr, quant2Elements);
        biasTable.InitAt(BT_S0_ADDR, BT_SLOT_ELEMS);

        if (tiling.hasBias1 != 0) {
            GM2L1(bias1L1, bias1Global, 1, tiling.cout1 * (int)sizeof(BiasT) / 32, 0, 0);
        }

        if (tiling.hasBias2 != 0) {
            GM2L1PAD(bias2L1, bias2Global, 1, tiling.cout2 * (int)sizeof(BiasT), 0, 0);
        }

        if constexpr (C::NEEDS_DEQ_TABLE) {
            GM2L1PAD(dequant2L1, dequant2Global, 1, tiling.cout2 * (int)sizeof(uint64_t), 0, 0);
        }
        if constexpr (C::NEEDS_Q1_TABLE) {
            GM2L1PAD(quant1L1, quant1Global, 1, tiling.cout1 * (int)sizeof(uint64_t), 0, 0);
        }
        if constexpr (C::NEEDS_Q2_TABLE) {
            GM2L1PAD(quant2L1, quant2Global, 1, tiling.cout2 * (int)sizeof(uint64_t), 0, 0);
        }
        initialL1Ready.set();

        if (preloadW1 && FirstWeightResident()) {
            firstWeightL0BPreloaded = true;
            weightL0BFree.wait();
            w1L1Ready.wait();
            L0NZ2NZ(weightL0B, weight1L1, tiling.alignedCout1, tiling.k1, tiling.alignedCout1, tiling.k1);
            weightL0BReady.set();
            weightL0BReady.wait();
        }
        initialL1Ready.wait();

        if (tiling.hasBias1 != 0) {
            L1_TO_BT(biasTable.get(0), bias1L1, tiling.cout1, biasShift1);
        }
        if (tiling.hasBias2 != 0) {
            L1_TO_BT(biasTable.get(1), bias2L1, tiling.cout2, biasShift2);
        }
        biasTableReady.set();
        biasTableReady.wait();
    }

    // 推导当前窗口和 M 分块；整宽专用路径的第二层分块由固定尺寸直接生成，无参数。
    __aicore__ inline void MakeCurrentBand()
    {
        if constexpr (SPECIALIZED) {
            S::MakeBandWindow(tiling, rowBandIndex, 0, currentBand);
            currentBand.conv1Tile = S::MakeTileSpec(currentBand.conv1MPerBand, tiling.mMax1, 1);
            // 整宽路径只有一组连续输出，第二层 M 划分仅由 tiling 值决定。
            // 整宽路径只有一组连续输出，第二层 M 划分仅由 tiling 值决定（host 预生成，
            // §3.2 B4）；第一层 conv1Tile 仍随 band 窗口现算（B3 表化未迁）。
            currentBand.rowsPerRun = tiling.rowsPerRun;
            currentBand.mRun = tiling.mRun;
            currentBand.nRun = tiling.nRun;
            currentBand.conv2Tile.n = tiling.conv2TileN;
            currentBand.conv2Tile.base = tiling.conv2TileBase;
            currentBand.conv2Tile.extra = tiling.conv2TileExtra;
            currentBand.conv2Tile.gran = 1;
        } else {
            S::MakeBandLite(tiling, rowBandIndex, columnSegmentIndex, currentBand);
        }
    }

    // 计算当前窗口并等候输入就绪；FIRST/LAST 折叠首 band 初始装载与末 band 预取终止，
    // 稳态 band 无 band 位置判断。
    template <bool FIRST, bool LAST>
    __aicore__ inline bool BeginBand()
    {
        if (taskIndex == taskBegin && firstBandPreloaded) {
            if (firstBandEmpty) {
                return false;
            }
            inputL1Ready.wait();
            return true;
        }

        MakeCurrentBand();
        if (currentBand.conv1Tile.n == 0) {
            return false;
        }
        inputBatchOffset = batchIndex * tiling.xPlane;
        outputBatchOffset = batchIndex * tiling.yPlane;

        intermediatePositions = currentBand.conv1MPerBand;
        PrepareNextInputWindow<LAST>();

        splitFirstInputLoad = false;
        initialInputRows = 0;
        inputLoadSpec = {1, (int)tiling.cin};
        if constexpr (FIRST) {
            inputL1Free.wait();
            inputLoadSpec = S::MakeFmLoadSpec(tiling.cin, tiling.c0, tiling.tileK1, tiling.l0bChunks1, tiling.nwseg,
                                              currentBand.conv1Tile.n);
            splitFirstInputLoad = inputLoadSpec.n == 2;
            LoadInitialInput();
            inputL1Ready.set();
        }

        inputL1Ready.wait();

        return true;
    }

    // 保存下一块输入窗口和已预取行数，供中途预取及尾部补齐共用；LAST 折叠末 band
    // 的预取终止判断（稳态 band 无 taskIndex+1>=taskEnd 检查）。
    template <bool LAST>
    __aicore__ inline void PrepareNextInputWindow()
    {
        nextInputPrefixRows = 0;
        hasNextInput = false;
        if constexpr (LAST) {
            return;
        }
        int nextBatch = batchIndex;
        int nextRowBand = rowBandIndex;
        int nextColumnSegment = columnSegmentIndex;
        AdvanceChunk(tiling.nchunk, tiling.nwseg, nextBatch, nextRowBand, nextColumnSegment);
        S::MakeBandWindow(tiling, nextRowBand, SPECIALIZED ? 0 : nextColumnSegment, nextInputBand);
        nextInputBatchOffset = nextBatch * tiling.xPlane;
        hasNextInput = tiling.mMax1 > 0 && nextInputBand.conv1MPerBand > 0 &&
                       nextInputBand.conv1MPerBand <= tiling.mMax1 * S::MAX_M_TILES;
    }

    // 首块先搬首个 M 块所需的输入行，其余行由首次 Load3D 启动后补齐；无参数。
    __aicore__ inline void LoadInitialInput()
    {
        if constexpr (SPECIALIZED) {
            if (currentBand.conv1Tile.n > 1 && currentBand.wIn == tiling.win) {
                const int lastOutputRow = (S::TileRows(currentBand.conv1Tile, 0) - 1) / currentBand.wSub;
                // 首个 M 块的最后一个输出行需要读取到 stride×行号-pad+kernel 的位置。
                const int requiredRows = tiling.stride1 * lastOutputRow - currentBand.padT1 + tiling.kh1;
                if (requiredRows > 0 && requiredRows < currentBand.xRows) {
                    initialInputRows = requiredRows;
                    LoadFmRows(inputL1, inputGlobal, inputBatchOffset, currentBand, tiling.hin, tiling.win, tiling.c0,
                               tiling.cin, 0, initialInputRows);
                    return;
                }
            }
        }
        LoadFmChannels(inputL1, inputGlobal, inputBatchOffset, currentBand, tiling.hin, tiling.win, tiling.c0, 0,
                       inputLoadSpec.firstC);
    }

    // 逐段补齐路径先搬两段到独立 L1 地址，后续段随消费继续补齐；无参数。
    __aicore__ inline void PrimeFirstWeights()
    {
        if (landFirstWeightsInPieces && weight1LandingSent == 0) {
            for (; weight1LandingSent < 2; ++weight1LandingSent) {
                weightSegmentFree.wait();
                GM2L1(weight1L1[weight1LandingSent * tiling.w1SegElems],
                      weight1Global[weight1LandingSent * tiling.w1SegElems], 1, tiling.w1SegElems * WEIGHT_BYTES / 32,
                      0, 0);
                weightSegmentReady.set();
            }
        }
    }

    // 切换当前层 L0C 槽数；slotCount 为单槽或双槽。2.7 起 L0C 读写由 unit flag 硬件同步，
    // 无软件许可需要平衡；目标为单槽时槽序奇偶不影响基址选择，仅保留记账。
    __aicore__ inline void SwitchAccumulatorSlots(int slotCount) { accumulatorSlotCount = slotCount; }

    // 准备第一层 Load3D 和中间结果写区；FIRST 折叠首 band 的一次性标志设置。
    template <bool FIRST>
    __aicore__ inline void PrepareFirstLayer()
    {
        //
        // 两层 L0B 布局可能相互覆盖，需等旧 MMAD 读完权重；不等待尾部 Fixpipe。
        bandComputeDone.wait();
        if constexpr (!SPECIALIZED) {
            SwitchAccumulatorSlots(tiling.l0cStride == 0 ? 1 : 2);
        }
        PrimeFirstWeights();
        inputChannelsPending = false;
        inputChunkStage = 0;
        inputChunkBTile = 0;

        // 2.6：w2 整套落位不再提前到 PrepareFirstLayer（与层 1 的 ring 补装/fmap 搬运抢 MTE2 带宽），
        // 改到第一层末尾（ComputeFirstLayer 尾）发射；w1 延迟落位的装载/等待标志在此置位。
        w1L1LoadPending = w1L1WaitPending = FIRST && landW1AfterInput;

        intermediateFree.wait();

        LOAD3D_BEGIN<FmT>(load3dCtx1, currentBand.xRows, currentBand.wIn, tiling.cin, tiling.kh1, tiling.kw1,
                          currentBand.padL1, currentBand.padR1, currentBand.padT1, currentBand.padB1, tiling.stride1,
                          tiling.stride1, 1, 1, tiling.offsetX1);
        PrimeFirstWeightStream();
    }

    // 逐个 M 块累计第一层全部 K 段，并立即将完成块写入 L1；FIRST 折叠首 band 的
    // w2 整套落位（2.6：延迟到第一层末尾，避开层 1 关键路径的 MTE2 带宽）。
    template <bool FIRST>
    __aicore__ inline void ComputeFirstLayer()
    {
        int segmentBase = 0;
        for (int tileIdx = 0; tileIdx < currentBand.conv1Tile.n; ++tileIdx) {
            MatrixTile tile;
            tile.tileIndex = tileIdx;
            tile.weightSlotParity = segmentBase & 1;
            segmentBase += tiling.l0bChunks1;
            tile.positionStart = S::TileRow0(currentBand.conv1Tile, tileIdx);
            tile.positionCount = S::TileRows(currentBand.conv1Tile, tileIdx);
            if constexpr (SPECIALIZED && !FIRST_L0C_PP) {
                tile.accumulator = accumulatorL0C[0]; // 单槽：槽序仅记账（M1 折叠）。
            } else {
                tile.accumulator = accumulatorL0C[(accumulatorSlotSequence & 1) * tiling.l0cStride];
            }
            ComputeFirstTile(tile);
            StoreIntermediate(tile);
            PrefetchNextInputPrefix(tileIdx + 1);
        }
        if (weight1Resident) {
            weightL0BFree.set();
        }
        // 2.6：w2 整套落位延迟到第一层末尾——排在全部 ring 补装/延迟搬运之后，不再与
        // 层 1 关键路径抢 MTE2 带宽；仍与末块 StoreIntermediate 及中间结果屏障重叠，
        // 层 2 首个 B 装载经 EVID_L1READYW2 等待真正完成。仅首块装载一次，后续块复用 L1。
        if constexpr (FIRST) {
            if (!SecondWeightStreamed()) {
                GM2L1(weight2L1, weight2Global, 1, tiling.w2Elems * WEIGHT_BYTES / 32, 0, 0);
                SetFlag<HardEvent::MTE2_MTE1>((event_t)EVID_L1READYW2);
            }
        }
    }

    // 累计一个 M 块；tile 为块的位置、长度、L0B 起始槽和 L0C 视图。
    __aicore__ inline void ComputeFirstTile(const MatrixTile& tile)
    {
        LOAD3D_PREPARE<FmT>(load3dCtx1, tile.positionStart, tiling.tileK1, tile.positionCount);
        if (UseCoLoadL0b()) {
            ComputeFirstCoLoadTile(tile);
            return;
        }
        if constexpr (SPECIALIZED) {
            if constexpr (FIRST_SEGMENTED) {
                ComputeFirstPingPongTile(tile);
            } else {
                ComputeFirstSegment<true>(tile, 0);
            }
            return;
        }
        const int weightLoadAhead = tiling.l0bPP1 != 0 ? 1 : 0;
        const bool singleWeightSlot = tiling.l0bPP1 == 0 && !weight1Resident;
        if (singleWeightSlot) {
            weightL0BFree.wait();
        }
        if (weightLoadAhead != 0) {
            // 2.1（补）：A 装载先行。B(i) 预装改到 compute(i-1) 之后入队，不再插在本段 A
            // 之前（原队首连装 B(0)+B(1) 两块、且每段 A 排在下一段 B 后面，MMAD 等 A 被
            // B 阻塞，MTE1 与 M 串行）；现在 B(i) 与上段 MMAD 重叠，队首仅剩 B(0)。
            if (!weight1Resident && tiling.l0bChunks1 > 0) {
                LoadFirstWeightSegment(0, tile.weightSlotParity, weightLoadAhead);
            }
            for (int loadSegmentIndex = 1; loadSegmentIndex < tiling.l0bChunks1 + weightLoadAhead; ++loadSegmentIndex) {
                if (!weight1Resident) {
                    weightL0BReady.wait();
                }
                const int weightSegmentIndex = loadSegmentIndex - weightLoadAhead;
                if (weightSegmentIndex == 0) {
                    ComputeFirstSegment<true>(tile, weightSegmentIndex);
                } else {
                    ComputeFirstSegment<false>(tile, weightSegmentIndex);
                }
                if (!weight1Resident) {
                    weightL0BFree.set();
                    if (loadSegmentIndex < tiling.l0bChunks1) {
                        LoadFirstWeightSegment(loadSegmentIndex, tile.weightSlotParity, weightLoadAhead);
                    }
                }
            }
        } else {
            // 单槽串行：B(i) 与 compute(i) 逐段交替，B 为本段真依赖、无可再前移的预装。
            for (int loadSegmentIndex = 0; loadSegmentIndex < tiling.l0bChunks1; ++loadSegmentIndex) {
                if (!weight1Resident) {
                    LoadFirstWeightSegment(loadSegmentIndex, tile.weightSlotParity, weightLoadAhead);
                }
                if (loadSegmentIndex == 0) {
                    ComputeFirstSegment<true>(tile, loadSegmentIndex);
                } else {
                    ComputeFirstSegment<false>(tile, loadSegmentIndex);
                }
                if (!weight1Resident) {
                    weightL0BFree.set();
                }
            }
        }
        if (singleWeightSlot) {
            weightL0BFree.set();
        }
    }

    // ---- 场景钩子（单类分支折叠：landed 全载 / ring 环形不全载；专用实例经
    // FirstWeightStreamed()/SecondWeightStreamed() 编译期折叠，GENERAL 运行时兜底）----
    // 第一层权重预填：ring 预填两段环形 L1 并置 firstLoad3D；landed 仅初始化环形计数
    // （无环形流），resident 时整套直装 L0B 一次。
    __aicore__ inline void PrimeFirstWeightStream()
    {
        if (FirstWeightStreamed()) {
            // ring 必然分段（无 resident 整装路径）。
            weight1StreamTotal = currentBand.conv1Tile.n * tiling.l0bChunks1;
            weight1StreamSent = 0;
            weight1StreamConsumed = 0;
            weight1StreamSegment = 0;
            for (; weight1StreamSent < 2 && weight1StreamSent < weight1StreamTotal; ++weight1StreamSent) {
                weightSegmentFree.wait();
                GM2L1(weight1L1[(weight1StreamSent & 1) * tiling.w1SegElems],
                      weight1Global[weight1StreamSegment * tiling.w1SegElems], 1, tiling.w1SegElems * WEIGHT_BYTES / 32,
                      0, 0);
                weightSegmentReady.set();
                if (++weight1StreamSegment == tiling.l0bChunks1) {
                    weight1StreamSegment = 0;
                }
            }
            weight1Resident = false;
        } else {
            weight1StreamTotal = 0;
            weight1StreamSent = 0;
            weight1StreamConsumed = 0;
            weight1StreamSegment = 0;

            weight1Resident = FirstWeightResident();
            if (weight1Resident && !(taskIndex == taskBegin && firstWeightL0BPreloaded)) {
                weightL0BFree.wait();
                L0NZ2NZ(weightL0B, weight1L1, tiling.alignedCout1, tiling.k1, tiling.alignedCout1, tiling.k1);
                weightL0BReady.set();
                weightL0BReady.wait();
            }
        }
        firstLoad3D = true;
    }

    // 第二层权重预填：ring 预填两段；landed 仅初始化环形计数（无环形流）。
    __aicore__ inline void PrimeSecondWeightStream()
    {
        if (SecondWeightStreamed()) {
            weight2StreamTotal = currentBand.nRun * currentBand.conv2Tile.n * tiling.l0bChunks2;
            weight2StreamSent = 0;
            weight2StreamConsumed = 0;
            weight2StreamSegment = 0;
            for (; weight2StreamSent < 2 && weight2StreamSent < weight2StreamTotal; ++weight2StreamSent) {
                weightSegmentFree.wait();
                GM2L1(weight2L1[(weight2StreamSent & 1) * tiling.w2SegElems],
                      weight2Global[weight2StreamSegment * tiling.w2SegElems], 1, tiling.w2SegElems * WEIGHT_BYTES / 32,
                      0, 0);
                weightSegmentReady.set();
                if (++weight2StreamSegment == tiling.l0bChunks2) {
                    weight2StreamSegment = 0;
                }
            }
        } else {
            weight2StreamTotal = 0;
            weight2StreamSent = 0;
            weight2StreamConsumed = 0;
            weight2StreamSegment = 0;
        }
    }

    // 读取已落入完整 L1 区的第一层权重；loadSegmentIndex 为 K 段号，weightSlotParity 为
    // 当前 M 块的 L0B 首槽。逐段补齐路径（landFirstWeightsInPieces）带就绪/补装握手。
    __aicore__ inline void LoadFirstLandedSegment(int loadSegmentIndex, int weightSlotParity)
    {
        const bool landing = landFirstWeightsInPieces && (weight1LandingConsumed < tiling.l0bChunks1);
        if (landing) {
            weightSegmentReady.wait();
            ++weight1LandingConsumed;
        }
        L0NZ2NZ(weightL0B[((loadSegmentIndex + weightSlotParity) & 1) * tiling.l0bSlot1Elems],
                weight1L1[loadSegmentIndex * tiling.w1SegElems], tiling.alignedCout1, tiling.l0bChunkK1,
                tiling.alignedCout1, tiling.l0bChunkK1);
        if (landing) {
            weightSegmentFree.set();
            if (weight1LandingSent < tiling.l0bChunks1) {
                weightSegmentFree.wait();
                GM2L1(weight1L1[weight1LandingSent * tiling.w1SegElems],
                      weight1Global[weight1LandingSent * tiling.w1SegElems], 1, tiling.w1SegElems * WEIGHT_BYTES / 32,
                      0, 0);
                weightSegmentReady.set();
                ++weight1LandingSent;
            }
        }
    }

    // 搬入第一层下一 L0B 权重段（完整 L1 区直读）；loadSegmentIndex 为段号，
    // weightSlotParity 为首槽，weightLoadAhead 表示是否提前装载。
    __aicore__ inline void LoadFirstWeightSegment(int loadSegmentIndex, int weightSlotParity, int weightLoadAhead)
    {
        weightL0BFree.wait();
        if (FirstWeightStreamed()) {
            // 环形槽读 + 消费推进 + 槽补装。
            weightSegmentReady.wait();
            L0NZ2NZ(weightL0B[((loadSegmentIndex + weightSlotParity) & 1) * tiling.l0bSlot1Elems],
                    weight1L1[(weight1StreamConsumed & 1) * tiling.w1SegElems], tiling.alignedCout1, tiling.l0bChunkK1,
                    tiling.alignedCout1, tiling.l0bChunkK1);
            weightSegmentFree.set();
            ++weight1StreamConsumed;
            weightL0BReady.set();
            if (weightLoadAhead == 0) {
                weightL0BReady.wait();
            }
            RefillFirstRingSlot();
        } else {
            LoadFirstLandedSegment(loadSegmentIndex, weightSlotParity);
            weightL0BReady.set();
            if (weightLoadAhead == 0) {
                weightL0BReady.wait();
            }
        }
    }

    // 搬入第二层下一 L0B 权重段（完整 L1 区直读）；参数语义同第一层。
    __aicore__ inline void LoadSecondWeightSegment(int loadSegmentIndex, int weightSlotParity, int weightLoadAhead)
    {
        weightL0BFree.wait();
        if (SecondWeightStreamed()) {
            weightSegmentReady.wait();
            L0NZ2NZ(weightL0B[((loadSegmentIndex + weightSlotParity) & 1) * tiling.l0bSlot2Elems],
                    weight2L1[(weight2StreamConsumed & 1) * tiling.w2SegElems], tiling.alignedCout2, tiling.l0bChunkK2,
                    tiling.alignedCout2, tiling.l0bChunkK2);
            weightSegmentFree.set();
            ++weight2StreamConsumed;
            weightL0BReady.set();
            if (weightLoadAhead == 0) {
                weightL0BReady.wait();
            }
            RefillSecondRingSlot();
        } else {
            L0NZ2NZ(weightL0B[((loadSegmentIndex + weightSlotParity) & 1) * tiling.l0bSlot2Elems],
                    weight2L1[loadSegmentIndex * tiling.w2SegElems], tiling.alignedCout2, tiling.l0bChunkK2,
                    tiling.alignedCout2, tiling.l0bChunkK2);
            weightL0BReady.set();
            if (weightLoadAhead == 0) {
                weightL0BReady.wait();
            }
        }
    }

    // 共载路径第一层 B 权重装载（2.2：与 l0a 同步按 MMAD 粒度装 tileK 宽度）；
    // landed 从整套 L1 区按扁平 K 偏移平铺读取，ring 段首等环形槽就绪、段末释放。
    // flatK 为块内扁平 K 序号，slot 为统一槽位。
    __aicore__ inline void LoadFirstCoLoadWeight(int flatK, int slot)
    {
        if (FirstWeightStreamed()) {
            // 共载 key 门禁保证 tilesPerChunk1==1（段内单块）：每块即一段——段首等
            // 环形槽就绪、段末释放供 GM→L1 补装，kInSegment 模运算/分支折叠（K4）。
            weightSegmentReady.wait();
            L0NZ2NZ(weightL0B[slot * tiling.l0bSlot1Elems], weight1L1[(weight1StreamConsumed & 1) * tiling.w1SegElems],
                    tiling.alignedCout1, tiling.tileK1, tiling.alignedCout1, tiling.tileK1);
            weightSegmentFree.set();
            ++weight1StreamConsumed;
        } else {
            L0NZ2NZ(weightL0B[slot * tiling.l0bSlot1Elems], weight1L1[flatK * tiling.tileK1 * tiling.alignedCout1],
                    tiling.alignedCout1, tiling.tileK1, tiling.alignedCout1, tiling.tileK1);
        }
    }

    // 共载路径第二层 B 权重装载；参数语义同第一层。
    __aicore__ inline void LoadSecondCoLoadWeight(int flatK, int slot)
    {
        if (SecondWeightStreamed()) {
            // 同第一层：共载门禁保证 tilesPerChunk2==1，段内单块直取（K4 折叠）。
            weightSegmentReady.wait();
            L0NZ2NZ(weightL0B[slot * tiling.l0bSlot2Elems], weight2L1[(weight2StreamConsumed & 1) * tiling.w2SegElems],
                    tiling.alignedCout2, tiling.tileK2, tiling.alignedCout2, tiling.tileK2);
            weightSegmentFree.set();
            ++weight2StreamConsumed;
        } else {
            L0NZ2NZ(weightL0B[slot * tiling.l0bSlot2Elems], weight2L1[flatK * tiling.tileK2 * tiling.alignedCout2],
                    tiling.alignedCout2, tiling.tileK2, tiling.alignedCout2, tiling.tileK2);
        }
    }

    // ring 段末补装钩子：landed 无环形流，空操作。
    __aicore__ inline void RefillFirstWeightRing()
    {
        if (FirstWeightStreamed()) {
            RefillFirstRingSlot();
        }
    }

    // ring 段末补装钩子（第二层）：landed 空操作。
    __aicore__ inline void RefillSecondWeightRing()
    {
        if (SecondWeightStreamed()) {
            RefillSecondRingSlot();
        }
    }

    // 补装一段第一层权重到刚释放的环形 L1 槽（GM→L1）。
    __aicore__ inline void RefillFirstRingSlot()
    {
        if (weight1StreamSent < weight1StreamTotal) {
            weightSegmentFree.wait();
            GM2L1(weight1L1[(weight1StreamSent & 1) * tiling.w1SegElems],
                  weight1Global[weight1StreamSegment * tiling.w1SegElems], 1, tiling.w1SegElems * WEIGHT_BYTES / 32, 0,
                  0);
            weightSegmentReady.set();
            ++weight1StreamSent;
            if (++weight1StreamSegment == tiling.l0bChunks1) {
                weight1StreamSegment = 0;
            }
        }
    }

    // 补装一段第二层权重到刚释放的环形 L1 槽（GM→L1）。
    __aicore__ inline void RefillSecondRingSlot()
    {
        if (weight2StreamSent < weight2StreamTotal) {
            weightSegmentFree.wait();
            GM2L1(weight2L1[(weight2StreamSent & 1) * tiling.w2SegElems],
                  weight2Global[weight2StreamSegment * tiling.w2SegElems], 1, tiling.w2SegElems * WEIGHT_BYTES / 32, 0,
                  0);
            weightSegmentReady.set();
            ++weight2StreamSent;
            if (++weight2StreamSegment == tiling.l0bChunks2) {
                weight2StreamSegment = 0;
            }
        }
    }

    // 共载路径第一层（2.2 伪代码版）：裸 set_flag/wait_flag + event_t 事件号参数。
    // K 轴展平为 l0bChunks × tilesPerChunk 个块，A+B 统一槽位按 MMAD 粒度严格交替：
    // 每块 [等 free → 装下一块 A+B → 设 ready] + [等当前块 ready → MMAD → 设 free]，
    // l0pingpong 全局连续推进，预装恰好领先 MMAD 一块（与 2.1/2.2 伪代码一致）。
    // 事件号 = EVID_L0FREE1_A + (l0pingpong & 1)（free）和 EVID_L0READY1_A + (l0pingpong & 1)（ready）。
    __aicore__ inline void ComputeFirstCoLoadTile(const MatrixTile& tile)
    {
        const int kCount = tiling.l0bChunks1 * tiling.tilesPerChunk1;

        // 预装块 0 的 A+B（本槽 free 许可由此消费）。
        WaitFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + (l0pingpong & 1)));
        LocalTensor<FmT> curTile = inputL0A.get(l0pingpong);
        LOAD3D_RUN<FmT>(load3dCtx1, curTile, inputL1, 0);
        // 2.6：w1 延迟落位时，A 装载先行（与落位并行），B 装载前等落位完成（仅首块一次）。
        if (w1L1WaitPending) {
            WaitFlag<HardEvent::MTE2_MTE1>((event_t)EVID_W1READY);
            w1L1WaitPending = false;
        }
        LoadFirstCoLoadWeight(0, l0pingpong & 1);
        SetFlag<HardEvent::MTE1_M>((event_t)(EVID_L0READY1_A + (l0pingpong & 1)));

        for (int kIter = 0; kIter < kCount; ++kIter) {
            // ---- 首块钩子：补行/补通道就绪与延迟搬运 ----
            if (kIter == 0) {
                if (inputChunkStage == 1 && tile.tileIndex == 1) {
                    if (splitFirstInputLoad) {
                        inputL1Ready.template wait<1>();
                    } else {
                        inputL1Ready.template wait<0>();
                    }
                    inputChunkStage = inputChunkBTile > 0 ? 2 : 0;
                } else if (inputChunkStage == 2 && tile.tileIndex == inputChunkBTile) {
                    inputL1Ready.template wait<1>();
                    inputChunkStage = 0;
                }
                if (inputChannelsPending && tile.tileIndex != 0) {
                    inputL1Ready.template wait<0>();
                    inputChannelsPending = false;
                }
                LaunchDeferredTransfers(tile.tileIndex == 0);
            }

            // ---- 预装下一块 A+B（MTE1，在当前块 MMAD 之前入队）----
            LocalTensor<FmT> nextTile;
            if (kIter + 1 < kCount) {
                WaitFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + ((l0pingpong + 1) & 1)));
                nextTile = inputL0A.get(l0pingpong + 1);
                LOAD3D_RUN<FmT>(load3dCtx1, nextTile, inputL1, (kIter + 1) * tiling.tileK1);
                LoadFirstCoLoadWeight(kIter + 1, (l0pingpong + 1) & 1);
                SetFlag<HardEvent::MTE1_M>((event_t)(EVID_L0READY1_A + ((l0pingpong + 1) & 1)));
            }

            // ---- ring：本段 B 全部消费完毕，触发 GM→L1 补装（共载门禁保证段内单块，
            // 恒为段末，判断折叠；landed 为空钩子编译期消除）----
            RefillFirstWeightRing();

            // ---- MMAD 当前块（M 管线，用当前槽的事件）----
            WaitFlag<HardEvent::MTE1_M>((event_t)(EVID_L0READY1_A + (l0pingpong & 1)));
            const int weightOff = (l0pingpong & 1) * tiling.l0bSlot1Elems;
            // L0C 读写由 unit flag 硬件同步（末块翻转可读，Store 读后翻回可写）；
            // 槽序仅用于 DB 槽位选择。
            const uint8_t unitFlag = (kIter + 1 == kCount) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
            if (kIter == 0) {
                ++accumulatorSlotSequence;
                if (tiling.hasBias1 != 0) {
                    MMAD_BIAS(tile.accumulator, curTile, weightL0B[weightOff], biasTable.get(0), tile.positionCount,
                              tiling.tileK1, tiling.alignedCout1, fixShiftIn1, unitFlag);
                } else {
                    MMAD(tile.accumulator, curTile, weightL0B[weightOff], tile.positionCount, tiling.tileK1,
                         tiling.alignedCout1, true, fixShiftIn1, unitFlag);
                }
            } else {
                MMAD(tile.accumulator, curTile, weightL0B[weightOff], tile.positionCount, tiling.tileK1,
                     tiling.alignedCout1, false, fixShiftIn1, unitFlag);
            }
            SetFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + (l0pingpong & 1)));

            // 递增 l0pingpong（在 MMAD+SetFree 之后），推进到下一槽。
            ++l0pingpong;
            if (kIter + 1 < kCount) {
                curTile = nextTile;
            }
        }
    }

    // 首段先行、B 预装随后：MTE1 序为 B(0),A(0),B(1),A(1),...——B(i) 与上段 MMAD 重叠，
    // 不再插在本段 A 之前（2.1 补）；队首仅 B(0) 一块（原 B(0)+B(1) 双块），头开销同步缩短。
    __aicore__ inline void ComputeFirstPingPongTile(const MatrixTile& tile)
    {
        LoadFirstWeightSegment(0, tile.weightSlotParity, 1);
        weightL0BReady.wait();
        ComputeFirstSegment<true>(tile, 0);
        weightL0BFree.set();
        for (int segment = 1; segment < tiling.l0bChunks1; ++segment) {
            LoadFirstWeightSegment(segment, tile.weightSlotParity, 1);
            weightL0BReady.wait();
            ComputeFirstSegment<false>(tile, segment);
            weightL0BFree.set();
        }
    }

    // 顺序累计第一层权重段；FIRST_SEGMENT 表示首段，tile 为 M 块，weightSegmentIndex 为段号。
    template <bool FIRST_SEGMENT>
    __aicore__ inline void ComputeFirstSegment(const MatrixTile& tile, int weightSegmentIndex)
    {
        if constexpr (SPECIALIZED) {
            if ((inputSlotSequence & 1) == 0) {
                ComputeFirstSegmentSlots<FIRST_SEGMENT, 0>(tile, weightSegmentIndex);
            } else {
                ComputeFirstSegmentSlots<FIRST_SEGMENT, 1>(tile, weightSegmentIndex);
            }
            return;
        }
        int globalKOffset = weightSegmentIndex * tiling.l0bChunkK1;
        int weightElementOffset = ((weightSegmentIndex + tile.weightSlotParity) & 1) * tiling.l0bSlot1Elems;
        const int weightTileElements = tiling.tileK1 * tiling.alignedCout1;
        // 末段末 K 块带 WITH_FLIP，翻转 L0C 为可读供 Fixpipe 硬件同步（2.7）。
        const int lastSegment = tiling.l0bChunks1 - 1;
        int kTileIndex = 0;
        if constexpr (FIRST_SEGMENT) {
            const bool firstIsLast = (weightSegmentIndex == lastSegment) && (tiling.tilesPerChunk1 == 1);
            ComputeFirstKTile<true>(tile, globalKOffset, weightElementOffset,
                                    firstIsLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
            ++kTileIndex;
            globalKOffset += tiling.tileK1;
            weightElementOffset += weightTileElements;
        }
        // 同一段中的 K 和权重地址等步长递增，普通块只执行累加路径。
        for (; kTileIndex < tiling.tilesPerChunk1; ++kTileIndex) {
            const bool lastKTile = (weightSegmentIndex == lastSegment) && (kTileIndex + 1 == tiling.tilesPerChunk1);
            ComputeFirstKTile<false>(tile, globalKOffset, weightElementOffset,
                                     lastKTile ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
            globalKOffset += tiling.tileK1;
            weightElementOffset += weightTileElements;
        }
    }

    // 固定首个 L0A 槽并成对累计 K；FIRST_SEGMENT 选择首次累加，INPUT_SLOT 为首槽，tile/segment 定位数据。
    template <bool FIRST_SEGMENT, int INPUT_SLOT>
    __aicore__ inline void ComputeFirstSegmentSlots(const MatrixTile& tile, int weightSegmentIndex)
    {
        int globalKOffset = weightSegmentIndex * tiling.l0bChunkK1;
        int weightElementOffset = ((weightSegmentIndex + tile.weightSlotParity) & 1) * tiling.l0bSlot1Elems;
        const int weightTileElements = tiling.tileK1 * tiling.alignedCout1;
        // 末段末 K 块带 WITH_FLIP（2.7），硬件翻转 L0C 为可读供 Fixpipe 同步。
        const int lastSegment = tiling.l0bChunks1 - 1;
        int kTileIndex = 0;
        if constexpr (FIRST_SEGMENT) {
            const bool firstIsLast = (weightSegmentIndex == lastSegment) && (tiling.tilesPerChunk1 == 1);
            ComputeFirstKTile<true, INPUT_SLOT>(tile, globalKOffset, weightElementOffset,
                                                firstIsLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
            ++kTileIndex;
            globalKOffset += tiling.tileK1;
            weightElementOffset += weightTileElements;
        }
        constexpr int FIRST_ACCUM_SLOT = FIRST_SEGMENT ? (INPUT_SLOT ^ 1) : INPUT_SLOT;
        // 相邻 K 块的槽已知，循环内不再逐条选择 ping/pong 事件和张量视图。
        // 偶数 tilesPerChunk 时末 K 块落在成对循环的第二步，flag 必须就地判定，否则漏翻转。
        for (; kTileIndex + 1 < tiling.tilesPerChunk1; kTileIndex += 2) {
            ComputeFirstKTile<false, FIRST_ACCUM_SLOT>(tile, globalKOffset, weightElementOffset, UNIT_FLAG_ENABLE_ONLY);
            globalKOffset += tiling.tileK1;
            weightElementOffset += weightTileElements;
            const bool pairLast = (weightSegmentIndex == lastSegment) && (kTileIndex + 2 == tiling.tilesPerChunk1);
            ComputeFirstKTile<false, FIRST_ACCUM_SLOT ^ 1>(
                tile, globalKOffset, weightElementOffset,
                pairLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
            globalKOffset += tiling.tileK1;
            weightElementOffset += weightTileElements;
        }
        if (kTileIndex < tiling.tilesPerChunk1) {
            const bool lastKTile = (weightSegmentIndex == lastSegment) && (kTileIndex + 1 == tiling.tilesPerChunk1);
            ComputeFirstKTile<false, FIRST_ACCUM_SLOT>(tile, globalKOffset, weightElementOffset,
                                                       lastKTile ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
        }
    }

    // 在首个 Load3D 完成后补齐剩余输入行或通道，并落位共载 landed 模式的整套 w1（2.6）；
    // firstOperation 表示首个 K 块。w1 落位不经 deferredLoadReady 屏障——该屏障的 set 在
    // MTE1 上排于 B 装载侧的 w1L1Ready 等待之后，若 w1 排在屏障后会形成 MTE1/MTE2 互等；
    // w1 本就位于 MTE2 队列的 fmap 之后、ring 补装之前，直接先行即可。
    __aicore__ inline void LaunchDeferredTransfers(bool firstOperation)
    {
        if (firstOperation && (splitFirstInputLoad || initialInputRows > 0 || w1L1LoadPending)) {
            if (w1L1LoadPending) {
                GM2L1(weight1L1, weight1Global, 1, tiling.w1Elems * WEIGHT_BYTES / 32, 0, 0);
                SetFlag<HardEvent::MTE2_MTE1>((event_t)EVID_W1READY);
                w1L1LoadPending = false;
            }
            if (splitFirstInputLoad || initialInputRows > 0) {
                deferredLoadReady.set();
                deferredLoadReady.wait();

                if (splitFirstInputLoad) {
                    LoadFmChannels(inputL1, inputGlobal, inputBatchOffset, currentBand, tiling.hin, tiling.win,
                                   tiling.c0, inputLoadSpec.firstC, tiling.cin - inputLoadSpec.firstC);
                    inputL1Ready.template set<0>();
                    inputChannelsPending = true;
                }
                if (initialInputRows > 0) {
                    const int chunkTiles = currentBand.conv1Tile.n - 1;
                    const bool twoChunk = !splitFirstInputLoad && chunkTiles >= 2;
                    const int aTiles = twoChunk ? (chunkTiles >= 3 ? 2 : 1) : 0;
                    int rowsA = initialInputRows;
                    if (twoChunk) {
                        const int lastoutRow = (S::TileRow0(currentBand.conv1Tile, aTiles) +
                                                S::TileRows(currentBand.conv1Tile, aTiles) - 1) /
                                               currentBand.wSub;
                        rowsA = tiling.stride1 * lastoutRow - currentBand.padT1 + tiling.kh1;
                        rowsA = rowsA < initialInputRows ? initialInputRows :
                                                           (rowsA > currentBand.xRows ? currentBand.xRows : rowsA);
                        if (rowsA > initialInputRows) {
                            LoadFmRows(inputL1, inputGlobal, inputBatchOffset, currentBand, tiling.hin, tiling.win,
                                       tiling.c0, tiling.cin, initialInputRows, rowsA - initialInputRows);
                        }
                        inputL1Ready.template set<0>();
                        if (currentBand.xRows > rowsA) {
                            LoadFmRows(inputL1, inputGlobal, inputBatchOffset, currentBand, tiling.hin, tiling.win,
                                       tiling.c0, tiling.cin, rowsA, currentBand.xRows - rowsA);
                        }
                        inputL1Ready.template set<1>();
                        inputChunkBTile = aTiles + 1;
                    } else {
                        if (currentBand.xRows > initialInputRows) {
                            LoadFmRows(inputL1, inputGlobal, inputBatchOffset, currentBand, tiling.hin, tiling.win,
                                       tiling.c0, tiling.cin, initialInputRows, currentBand.xRows - initialInputRows);
                        }
                        if (splitFirstInputLoad) {
                            inputL1Ready.template set<1>();
                        } else {
                            inputL1Ready.template set<0>();
                        }
                        inputChunkBTile = 0;
                    }
                    inputChunkStage = 1;
                }
            }
        }
    }

    // 归还上一矩阵乘使用的 L0A；INPUT_SLOT 为本次槽，-1 使用通用事件计数。
    template <int INPUT_SLOT>
    __aicore__ inline void ReleasePreviousInputSlot()
    {
        if constexpr (INPUT_SLOT < 0) {
            inputL0AFree.set();
        } else {
            inputL0AFree.template set<INPUT_SLOT ^ 1>();
        }
    }

    // 搬入并计算第一层 K 块；FIRST_K 表示首次累加，INPUT_SLOT 选择 L0A 槽，tile 为 M
    // 块，globalKOffset/weightElementOffset 分别定位输入 K 轴和 L0B 元素，unitFlag 为
    // L0C 读写声明（末块 WITH_FLIP 翻转为可读，硬件同步 Fixpipe）。
    template <bool FIRST_K, int INPUT_SLOT = -1>
    __aicore__ inline void ComputeFirstKTile(const MatrixTile& tile, int globalKOffset, int weightElementOffset,
                                             uint8_t unitFlag)
    {
        if constexpr (FIRST_K) {
            if (inputChunkStage == 1 && tile.tileIndex == 1) {
                if (splitFirstInputLoad) {
                    inputL1Ready.template wait<1>();
                } else {
                    inputL1Ready.template wait<0>();
                }
                inputChunkStage = inputChunkBTile > 0 ? 2 : 0;
            } else if (inputChunkStage == 2 && tile.tileIndex == inputChunkBTile) {
                inputL1Ready.template wait<1>();
                inputChunkStage = 0;
            }
        }
        if (inputChannelsPending && (!FIRST_K || tile.tileIndex != 0)) {
            inputL1Ready.template wait<0>();
            inputChannelsPending = false;
        }

        if constexpr (FIRST_K) {
            if (!firstLoad3D) {
                ReleasePreviousInputSlot<INPUT_SLOT>();
            }
            firstLoad3D = false;
        } else {
            ReleasePreviousInputSlot<INPUT_SLOT>();
        }
        inputL0AFree.template wait<INPUT_SLOT>();
        LocalTensor<FmT> inputTile;
        if constexpr (INPUT_SLOT < 0) {
            inputTile = inputL0A.get(inputSlotSequence);
        } else {
            inputTile = inputL0A.template get<INPUT_SLOT>();
        }
        ++inputSlotSequence;

        LOAD3D_RUN<FmT>(load3dCtx1, inputTile, inputL1, globalKOffset);
        inputL0AReady.template set<INPUT_SLOT>();

        if constexpr (FIRST_K) {
            LaunchDeferredTransfers(tile.tileIndex == 0);
        }
        inputL0AReady.template wait<INPUT_SLOT>();
        // 仅首个 K 块清零或注入一次偏置，后续块保持同一 L0C 累加；L0C 读写由 unit flag
        // 硬件同步（2.7），槽序仅用于 DB 槽位选择。
        if constexpr (FIRST_K) {
            ++accumulatorSlotSequence;
            if (tiling.hasBias1 != 0) {
                MMAD_BIAS(tile.accumulator, inputTile, weightL0B[weightElementOffset], biasTable.get(0),
                          tile.positionCount, tiling.tileK1, tiling.alignedCout1, fixShiftIn1, unitFlag);
                return;
            }
        }
        MMAD(tile.accumulator, inputTile, weightL0B[weightElementOffset], tile.positionCount, tiling.tileK1,
             tiling.alignedCout1, FIRST_K, fixShiftIn1, unitFlag);
    }

    // 将第一层完成块转为中间类型；tile 为累加块，NZ 通道跨距始终使用整个中间平面。
    // 2.7：Fixpipe 带 WITH_FLIP 提前入队预热，硬件等末个 MMAD 翻转后才读 L0C，
    // 读毕翻回可写（GM/L1 后续搬运与下一块 MMAD 并行），软件 M_FIX/FIX_M 屏障全部取消。
    __aicore__ inline void StoreIntermediate(const MatrixTile& tile)
    {
        if constexpr (C::NEEDS_Q1_TABLE) {
            L0C2L1_VREQ8(intermediateL1[tile.positionStart * tiling.midC0], tile.accumulator, quant1L1,
                         tile.positionCount, tiling.cout1, intermediatePositions, tile.positionCount, tiling.relu1 != 0,
                         UNIT_FLAG_ENABLE_WITH_FLIP, intermediatePositions);
        } else if constexpr (MID_IS_FP16) {
            L0C2L1_DEQF16(intermediateL1[tile.positionStart * tiling.midC0], tile.accumulator, tile.positionCount,
                          tiling.cout1, intermediatePositions, tile.positionCount, fixShiftOut1, tiling.relu1 != 0,
                          UNIT_FLAG_ENABLE_WITH_FLIP, intermediatePositions);
        }
    }

    // 第一层前半 M 块读完后，复用不再读取的输入前缀；completedTiles 为已发出的 M 块数。
    __aicore__ inline void PrefetchNextInputPrefix(int completedTiles)
    {
        if constexpr (SPECIALIZED) {
            if (!hasNextInput || completedTiles >= currentBand.conv1Tile.n ||
                completedTiles != (currentBand.conv1Tile.n + 1) / 2 || currentBand.wIn != tiling.win ||
                nextInputBand.wIn != tiling.win || nextInputBand.xRows < currentBand.xRows) {
                return;
            }
            const int nextPosition = S::TileRow0(currentBand.conv1Tile, completedTiles);
            const int firstUnreadRow = S::MaxI(0,
                                               tiling.stride1 * (nextPosition / currentBand.wSub) - currentBand.padT1);
            // 新窗口的 C1 跨距可能变大；减去最后一个 C1 的地址偏移，保证所有写入都落在旧窗口已读区域。
            const int channelBlocks = tiling.cin / tiling.c0;
            const int pitchGrowth = (channelBlocks - 1) * (nextInputBand.xRows - currentBand.xRows);
            nextInputPrefixRows = Min(nextInputBand.xRows, firstUnreadRow - pitchGrowth);
            if (nextInputPrefixRows > 0) {
                initialL1Free.set();
                initialL1Free.wait();
                LoadFmRows(inputL1, inputGlobal, nextInputBatchOffset, nextInputBand, tiling.hin, tiling.win, tiling.c0,
                           tiling.cin, 0, nextInputPrefixRows);
            } else {
                nextInputPrefixRows = 0;
            }
        }
    }

    // 第一层已不再读 fmap 时补齐下一块输入；前缀可已在当前第一层计算期间搬入，无参数。
    __aicore__ inline void PrefetchNextInput()
    {
        inputL1Free.set();
        if (hasNextInput) {
            inputL1Free.wait();
            if (nextInputPrefixRows > 0) {
                LoadFmRows(inputL1, inputGlobal, nextInputBatchOffset, nextInputBand, tiling.hin, tiling.win, tiling.c0,
                           tiling.cin, nextInputPrefixRows, nextInputBand.xRows - nextInputPrefixRows);
            } else {
                LoadFmChannels(inputL1, inputGlobal, nextInputBatchOffset, nextInputBand, tiling.hin, tiling.win,
                               tiling.c0, 0, tiling.cin);
            }
            inputL1Ready.set();
        }
    }

    // 等候中间结果和权重，准备第二层窗口及权重流水；FIRST 折叠首 band 的 w2 落位
    // 就绪等待（仅首 band 需要，稳态 band 无此判断）。
    template <bool FIRST>
    __aicore__ inline void PrepareSecondLayer()
    {
        // 2.4：第二层 B 权重不依赖 FixPipe 输出，提前到中间结果就绪之前装入 L0B——
        // MTE1 队列序变为 [等统一槽空闲 → (等 w2 落位) → 装 B(0) → 等中间结果 → 装 A]，
        // B 装载与第一层 FixPipe 并行，中间结果就绪时 B 已就位。
        // 统一槽即共载 A+B 槽（槽号 l0pingpong&1，事件 EVID_L0FREE1/READY1）：
        // free 许可由此处消费，ready 由 ComputeSecondCoLoadTile 装 A 后补设。
        // 层1 L0B 槽跨度（l0bSlot1Elems）可能小于层2（l0bSlot2Elems），B(0) 写入区会越过
        // 本槽许可的覆盖范围、侵入层1 对槽尾部 MMAD 仍在读的区域（原版靠此处之后的
        // 中间结果等待隐式屏蔽，预装提前后必须自行屏蔽）——故同时消费两槽许可
        // （等价于层1 最后两条 MMAD 均完成）再装 B(0)，并按原语义归还对槽许可。
        // B(0) 读取 w2 落位区，必须先等 weight2L1Ready（延迟落位场景）再读。
        // 仅 landed 模式预装；ring 模式环形槽由下方预填，首块走标准预装路径。
        if (UseCoLoadL0b() && !SecondWeightStreamed()) {
            const int primeSlot = l0pingpong & 1;
            WaitFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + primeSlot));
            WaitFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + (primeSlot ^ 1)));
            if constexpr (FIRST) {
                WaitFlag<HardEvent::MTE2_MTE1>((event_t)EVID_L1READYW2);
            }
            L0NZ2NZ(weightL0B[primeSlot * tiling.l0bSlot2Elems], weight2L1[0], tiling.alignedCout2, tiling.tileK2,
                    tiling.alignedCout2, tiling.tileK2);
            // 归还对槽许可：set_flag 入 M 队，位于层1 全部 M 指令之后，等价于刚消费的
            // 层1 尾部对槽 MMAD 许可，供层2 tile1 预装等待。
            SetFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + (primeSlot ^ 1)));
            coLoadSecondPrimed = true; // 本槽 free 许可已消费，ready 由 ComputeSecondCoLoadTile 装 A 后补设。
        }

        intermediateReady.set();
        intermediateReady.wait();
        if constexpr (SPECIALIZED) {
            accumulatorSlotCount = SECOND_L0C_PP ? 2 : 1;
        } else {
            SwitchAccumulatorSlots(tiling.l0cStride2 == 0 ? 1 : 2);
        }

        if constexpr (FIRST) {
            if (!UseCoLoadL0b() && !SecondWeightStreamed()) {
                WaitFlag<HardEvent::MTE2_MTE1>((event_t)EVID_L1READYW2);
            }
        }

        LOAD3D_BEGIN<MidT>(load3dCtx2, currentBand.midReal, currentBand.wSub, tiling.cout1, tiling.kh2, tiling.kw2,
                           currentBand.padL2, currentBand.padR2, currentBand.padT2, currentBand.padB2, tiling.stride2,
                           tiling.stride2, 1, 1, tiling.offsetX2);

        // 第二层权重预填钩子：计数初始化 + 环形预填（landed 为仅计数）/resident 整装。
        PrimeSecondWeightStream();

        weight2Resident = SecondWeightResident();
        if (weight2Resident) {
            weightL0BFree.wait();
            L0NZ2NZ(weightL0B, weight2L1, tiling.alignedCout2, tiling.l0bChunkK2, tiling.alignedCout2,
                    tiling.l0bChunkK2);
            weightL0BReady.set();
            weightL0BReady.wait();
        }
    }

    // 按 runIndex 和 M 块执行第二层，每块全部 K 累加完成后写回 GM；无参数。
    __aicore__ inline void ComputeSecondLayer()
    {
        int segmentBase = 0;
        for (int runIndex = 0; runIndex < currentBand.nRun; ++runIndex) {
            for (int tileIdx = 0; tileIdx < currentBand.conv2Tile.n; ++tileIdx) {
                MatrixTile tile;
                tile.tileIndex = tileIdx;
                tile.weightSlotParity = segmentBase & 1;
                segmentBase += tiling.l0bChunks2;
                tile.positionStart = S::TileRow0(currentBand.conv2Tile, tileIdx);
                tile.positionCount = S::TileRows(currentBand.conv2Tile, tileIdx);
                if constexpr (SPECIALIZED && !SECOND_L0C_PP) {
                    tile.accumulator = accumulatorL0C[0]; // 单槽：槽序仅记账（M1 折叠）。
                } else {
                    tile.accumulator = accumulatorL0C[(accumulatorSlotSequence & 1) * tiling.l0cStride2];
                }
                ComputeSecondTile(tile, runIndex);
                StoreOutput(tile, runIndex);
            }
        }
    }

    // 累计第二层一个 M 块；tile 指定块信息，runIndex 指定当前连续输出行组。
    __aicore__ inline void ComputeSecondTile(const MatrixTile& tile, int runIndex)
    {
        LOAD3D_PREPARE<MidT>(load3dCtx2, runIndex * currentBand.mRun + tile.positionStart, tiling.tileK2,
                             tile.positionCount);
        if (UseCoLoadL0b()) {
            ComputeSecondCoLoadTile(tile);
            return;
        }
        if constexpr (SPECIALIZED) {
            if constexpr (SECOND_SEGMENTED) {
                ComputeSecondPingPongTile(tile);
            } else {
                ComputeSecondSegment<true>(tile, 0);
            }
            return;
        }
        const int weightLoadAhead = tiling.l0bPP2 != 0 ? 1 : 0;
        const bool singleWeightSlot = tiling.l0bPP2 == 0 && !weight2Resident;
        if (singleWeightSlot) {
            weightL0BFree.wait();
        }
        if (weightLoadAhead != 0) {
            // 2.1（补）：A 装载先行，B(i) 预装改到 compute(i-1) 之后入队（同第一层）。
            if (!weight2Resident && tiling.l0bChunks2 > 0) {
                LoadSecondWeightSegment(0, tile.weightSlotParity, weightLoadAhead);
            }
            for (int loadSegmentIndex = 1; loadSegmentIndex < tiling.l0bChunks2 + weightLoadAhead; ++loadSegmentIndex) {
                if (!weight2Resident) {
                    weightL0BReady.wait();
                }
                const int weightSegmentIndex = loadSegmentIndex - weightLoadAhead;
                if (weightSegmentIndex == 0) {
                    ComputeSecondSegment<true>(tile, weightSegmentIndex);
                } else {
                    ComputeSecondSegment<false>(tile, weightSegmentIndex);
                }
                if (!weight2Resident) {
                    weightL0BFree.set();
                    if (loadSegmentIndex < tiling.l0bChunks2) {
                        LoadSecondWeightSegment(loadSegmentIndex, tile.weightSlotParity, weightLoadAhead);
                    }
                }
            }
        } else {
            // 单槽串行：B(i) 与 compute(i) 逐段交替，B 为本段真依赖。
            for (int loadSegmentIndex = 0; loadSegmentIndex < tiling.l0bChunks2; ++loadSegmentIndex) {
                if (!weight2Resident) {
                    LoadSecondWeightSegment(loadSegmentIndex, tile.weightSlotParity, weightLoadAhead);
                }
                if (loadSegmentIndex == 0) {
                    ComputeSecondSegment<true>(tile, loadSegmentIndex);
                } else {
                    ComputeSecondSegment<false>(tile, loadSegmentIndex);
                }
                if (!weight2Resident) {
                    weightL0BFree.set();
                }
            }
        }
        if (singleWeightSlot) {
            weightL0BFree.set();
        }
    }

    // 共载路径第二层（2.2 伪代码版）：与第一层同款扁平 K 块流水；B 槽位同用 l0pingpong 交替。
    // 2.4：首个 tile 的 B(0) 已在 PrepareSecondLayer 预装（其 free 许可已被预装消费，
    // ready 由本处装 A 后补设）；后续 tile/run 走标准预装。
    __aicore__ inline void ComputeSecondCoLoadTile(const MatrixTile& tile)
    {
        const int kCount = tiling.l0bChunks2 * tiling.tilesPerChunk2;

        // 预装块 0 的 A+B：B(0) 已预装则仅装 A。
        const bool primed = coLoadSecondPrimed;
        coLoadSecondPrimed = false;
        if (!primed) {
            WaitFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + (l0pingpong & 1)));
            LoadSecondCoLoadWeight(0, l0pingpong & 1);
        }
        LocalTensor<MidT> curTile = intermediateL0A.get(l0pingpong);
        LOAD3D_RUN<MidT>(load3dCtx2, curTile, intermediateL1, 0);
        SetFlag<HardEvent::MTE1_M>((event_t)(EVID_L0READY1_A + (l0pingpong & 1)));

        for (int kIter = 0; kIter < kCount; ++kIter) {
            // ---- 预装下一块 A+B（MTE1，在当前块 MMAD 之前入队）----
            LocalTensor<MidT> nextTile;
            if (kIter + 1 < kCount) {
                WaitFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + ((l0pingpong + 1) & 1)));
                nextTile = intermediateL0A.get(l0pingpong + 1);
                LOAD3D_RUN<MidT>(load3dCtx2, nextTile, intermediateL1, (kIter + 1) * tiling.tileK2);
                LoadSecondCoLoadWeight(kIter + 1, (l0pingpong + 1) & 1);
                SetFlag<HardEvent::MTE1_M>((event_t)(EVID_L0READY1_A + ((l0pingpong + 1) & 1)));
            }

            // ---- ring：同第一层，段末补装判断折叠为直调 ----
            RefillSecondWeightRing();

            // ---- MMAD 当前块（M 管线，用当前槽的事件）----
            WaitFlag<HardEvent::MTE1_M>((event_t)(EVID_L0READY1_A + (l0pingpong & 1)));
            const int weightOff = (l0pingpong & 1) * tiling.l0bSlot2Elems;
            // L0C 读写由 unit flag 硬件同步；槽序仅用于 DB 槽位选择。
            const uint8_t unitFlag = (kIter + 1 == kCount) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
            if (kIter == 0) {
                ++accumulatorSlotSequence;
                if (tiling.hasBias2 != 0) {
                    MMAD_BIAS(tile.accumulator, curTile, weightL0B[weightOff], biasTable.get(1), tile.positionCount,
                              tiling.tileK2, tiling.alignedCout2, fixShiftIn2, unitFlag);
                } else {
                    MMAD(tile.accumulator, curTile, weightL0B[weightOff], tile.positionCount, tiling.tileK2,
                         tiling.alignedCout2, true, fixShiftIn2, unitFlag);
                }
            } else {
                MMAD(tile.accumulator, curTile, weightL0B[weightOff], tile.positionCount, tiling.tileK2,
                     tiling.alignedCout2, false, fixShiftIn2, unitFlag);
            }
            SetFlag<HardEvent::M_MTE1>((event_t)(EVID_L0FREE1_A + (l0pingpong & 1)));

            // 递增 l0pingpong（在 MMAD+SetFree 之后），推进到下一槽。
            ++l0pingpong;
            if (kIter + 1 < kCount) {
                curTile = nextTile;
            }
        }
    }

    // 首段先行、B 预装随后（同第一层，2.1 补）：B(0),A(0),B(1),A(1),...
    __aicore__ inline void ComputeSecondPingPongTile(const MatrixTile& tile)
    {
        LoadSecondWeightSegment(0, tile.weightSlotParity, 1);
        weightL0BReady.wait();
        ComputeSecondSegment<true>(tile, 0);
        weightL0BFree.set();
        for (int segment = 1; segment < tiling.l0bChunks2; ++segment) {
            LoadSecondWeightSegment(segment, tile.weightSlotParity, 1);
            weightL0BReady.wait();
            ComputeSecondSegment<false>(tile, segment);
            weightL0BFree.set();
        }
    }

    // 顺序累计第二层权重段；FIRST_SEGMENT 表示首段，tile 为 M 块，weightSegmentIndex 为段号。
    template <bool FIRST_SEGMENT>
    __aicore__ inline void ComputeSecondSegment(const MatrixTile& tile, int weightSegmentIndex)
    {
        if constexpr (SPECIALIZED) {
            if ((inputSlotSequence & 1) == 0) {
                ComputeSecondSegmentSlots<FIRST_SEGMENT, 0>(tile, weightSegmentIndex);
            } else {
                ComputeSecondSegmentSlots<FIRST_SEGMENT, 1>(tile, weightSegmentIndex);
            }
            return;
        }
        int globalKOffset = weightSegmentIndex * tiling.l0bChunkK2;
        int weightElementOffset = ((weightSegmentIndex + tile.weightSlotParity) & 1) * tiling.l0bSlot2Elems;
        const int weightTileElements = tiling.tileK2 * tiling.alignedCout2;
        // 末段末 K 块带 WITH_FLIP（2.7）。
        const int lastSegment = tiling.l0bChunks2 - 1;
        int kTileIndex = 0;
        if constexpr (FIRST_SEGMENT) {
            const bool firstIsLast = (weightSegmentIndex == lastSegment) && (tiling.tilesPerChunk2 == 1);
            ComputeSecondKTile<true>(tile, globalKOffset, weightElementOffset,
                                     firstIsLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
            ++kTileIndex;
            globalKOffset += tiling.tileK2;
            weightElementOffset += weightTileElements;
        }
        for (; kTileIndex < tiling.tilesPerChunk2; ++kTileIndex) {
            const bool lastKTile = (weightSegmentIndex == lastSegment) && (kTileIndex + 1 == tiling.tilesPerChunk2);
            ComputeSecondKTile<false>(tile, globalKOffset, weightElementOffset,
                                      lastKTile ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
            globalKOffset += tiling.tileK2;
            weightElementOffset += weightTileElements;
        }
    }

    // 按固定 ping/pong 槽成对累计第二层 K；FIRST_SEGMENT/INPUT_SLOT 选择首块方式，tile/segment 定位数据。
    template <bool FIRST_SEGMENT, int INPUT_SLOT>
    __aicore__ inline void ComputeSecondSegmentSlots(const MatrixTile& tile, int weightSegmentIndex)
    {
        int globalKOffset = weightSegmentIndex * tiling.l0bChunkK2;
        int weightElementOffset = ((weightSegmentIndex + tile.weightSlotParity) & 1) * tiling.l0bSlot2Elems;
        const int weightTileElements = tiling.tileK2 * tiling.alignedCout2;
        // 末段末 K 块带 WITH_FLIP（2.7）。
        const int lastSegment = tiling.l0bChunks2 - 1;
        int kTileIndex = 0;
        if constexpr (FIRST_SEGMENT) {
            const bool firstIsLast = (weightSegmentIndex == lastSegment) && (tiling.tilesPerChunk2 == 1);
            ComputeSecondKTile<true, INPUT_SLOT>(tile, globalKOffset, weightElementOffset,
                                                 firstIsLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
            ++kTileIndex;
            globalKOffset += tiling.tileK2;
            weightElementOffset += weightTileElements;
        }
        constexpr int FIRST_ACCUM_SLOT = FIRST_SEGMENT ? (INPUT_SLOT ^ 1) : INPUT_SLOT;
        // 偶数 tilesPerChunk 时末 K 块落在成对循环的第二步，flag 必须就地判定，否则漏翻转。
        for (; kTileIndex + 1 < tiling.tilesPerChunk2; kTileIndex += 2) {
            ComputeSecondKTile<false, FIRST_ACCUM_SLOT>(tile, globalKOffset, weightElementOffset,
                                                        UNIT_FLAG_ENABLE_ONLY);
            globalKOffset += tiling.tileK2;
            weightElementOffset += weightTileElements;
            const bool pairLast = (weightSegmentIndex == lastSegment) && (kTileIndex + 2 == tiling.tilesPerChunk2);
            ComputeSecondKTile<false, FIRST_ACCUM_SLOT ^ 1>(
                tile, globalKOffset, weightElementOffset,
                pairLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
            globalKOffset += tiling.tileK2;
            weightElementOffset += weightTileElements;
        }
        if (kTileIndex < tiling.tilesPerChunk2) {
            const bool lastKTile = (weightSegmentIndex == lastSegment) && (kTileIndex + 1 == tiling.tilesPerChunk2);
            ComputeSecondKTile<false, FIRST_ACCUM_SLOT>(tile, globalKOffset, weightElementOffset,
                                                        lastKTile ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY);
        }
    }

    // 搬入并累计第二层 K 块；FIRST_K 表示首次累加，INPUT_SLOT 选择 L0A 槽，tile 为 M
    // 块，globalKOffset/weightElementOffset 分别定位输入 K 轴和 L0B 元素。
    template <bool FIRST_K, int INPUT_SLOT = -1>
    __aicore__ inline void ComputeSecondKTile(const MatrixTile& tile, int globalKOffset, int weightElementOffset,
                                              uint8_t unitFlag)
    {
        ReleasePreviousInputSlot<INPUT_SLOT>();
        inputL0AFree.template wait<INPUT_SLOT>();
        LocalTensor<MidT> inputTile;
        if constexpr (INPUT_SLOT < 0) {
            inputTile = intermediateL0A.get(inputSlotSequence);
        } else {
            inputTile = intermediateL0A.template get<INPUT_SLOT>();
        }
        ++inputSlotSequence;

        LOAD3D_RUN<MidT>(load3dCtx2, inputTile, intermediateL1, globalKOffset);
        inputL0AReady.template set<INPUT_SLOT>();
        inputL0AReady.template wait<INPUT_SLOT>();
        // L0C 读写由 unit flag 硬件同步（2.7）；槽序仅用于 DB 槽位选择。
        if constexpr (FIRST_K) {
            ++accumulatorSlotSequence;
            if (tiling.hasBias2 != 0) {
                MMAD_BIAS(tile.accumulator, inputTile, weightL0B[weightElementOffset], biasTable.get(1),
                          tile.positionCount, tiling.tileK2, tiling.alignedCout2, fixShiftIn2, unitFlag);
                return;
            }
        }
        MMAD(tile.accumulator, inputTile, weightL0B[weightElementOffset], tile.positionCount, tiling.tileK2,
             tiling.alignedCout2, FIRST_K, fixShiftIn2, unitFlag);
    }

    // 转换并写回第二层结果；tile 为 M 块，runIndex 为行组，输出通道跨距为完整 H×W。
    // 2.7：Fixpipe 带 WITH_FLIP 提前入队预热，硬件等末个 MMAD 翻转后读 L0C，读毕翻回
    // 可写——GM 搬运与下一块 MMAD 并行，软件 M_FIX/FIX_M 屏障全部取消。
    __aicore__ inline void StoreOutput(const MatrixTile& tile, int runIndex)
    {
        // run 起始行和块内 M 偏移共同定位输出平面，通道方向保留整幅图跨度。
        const int outputOffset = outputBatchOffset +
                                 (currentBand.outRow0 + runIndex * currentBand.rowsPerRun) * tiling.wo2 +
                                 currentBand.outCol0 + tile.positionStart;

        if constexpr (C::NEEDS_DEQ_TABLE) {
            L0C2GM_NZ2DN_VDEQF16(outputGlobal[outputOffset], tile.accumulator, dequant2L1, tile.positionCount,
                                 tiling.cout2, tiling.yPlaneM, tile.positionCount, tiling.relu2 != 0,
                                 UNIT_FLAG_ENABLE_WITH_FLIP);
        } else if constexpr (MID_IS_FP16) {
            L0C2GM_NZ2DN_DEQF16(outputGlobal[outputOffset], tile.accumulator, tile.positionCount, tiling.cout2,
                                tiling.yPlaneM, tile.positionCount, fixShiftOut2, tiling.relu2 != 0,
                                UNIT_FLAG_ENABLE_WITH_FLIP);
        } else {
            L0C2GM_NZ2DN_VREQ8(outputGlobal[outputOffset], tile.accumulator, quant2L1, tile.positionCount, tiling.cout2,
                               tiling.yPlaneM, tile.positionCount, tiling.relu2 != 0, UNIT_FLAG_ENABLE_WITH_FLIP);
        }
    }

    // 归还第二层权重、中间结果与 L0A 使用许可，推进分块坐标；无参数。
    __aicore__ inline void FinishBand()
    {
        if (weight2Resident) {
            weightL0BFree.set();
        }

        intermediateFree.set();

        // 共载路径每块 MMAD 后即时归还槽许可，无需此处补还（计数器版会多发幻影许可）。
        if (!UseCoLoadL0b()) {
            inputL0AFree.set();
        }
        bandComputeDone.set();

        AdvanceChunk(tiling.nchunk, tiling.nwseg, batchIndex, rowBandIndex, columnSegmentIndex);
    }

    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE0> initialL1Free; // 初始装载及已读输入前缀的复用许可。
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY0> initialL1Ready;      // 初始 L1 数据就绪。
    SEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_W1L1READY> w1L1Ready;          // 构造期预载w1的L1就绪。
    SEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_L1FREE1> inputL1Free;           // 输入窗口复用许可。
    SEvent<PIPE_MTE1, PIPE_MTE2, false, EVID_MTE2LAUNCH> deferredLoadReady; // 首个 Load3D 后启动搬运。
    DEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_L1READY1_A, EVID_L1READY1_B> inputL1Ready; // 输入通道批次就绪。
    // 2.6/2.7：w1/w2 整套落位与 L0C 读写同步均用标准 SetFlag/WaitFlag + 硬件 unit flag，
    // 不再保留包装类（EVID_W1READY/EVID_L1READYW2 的事件号见上方常量表）。
    DEvent<PIPE_MTE2, PIPE_MTE1, false, EVID_WREADY_A, EVID_WREADY_B> weightSegmentReady; // 环形权重段就绪。
    DEvent<PIPE_MTE1, PIPE_MTE2, true, EVID_WFREE_A, EVID_WFREE_B> weightSegmentFree; // 环形权重段复用许可。
    SEvent<PIPE_M, PIPE_MTE1, true, EVID_BAND_COMPUTE_DONE> bandComputeDone;      // 跨 band 的 Cube 完成许可。
    SEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY0> biasTableReady;               // 偏置 BT 数据就绪。
    DEvent<PIPE_M, PIPE_MTE1, true, EVID_L0FREE1_A, EVID_L0FREE1_B> inputL0AFree; // L0A ping/pong 复用许可。
    DEvent<PIPE_MTE1, PIPE_M, false, EVID_L0READY1_A, EVID_L0READY1_B> inputL0AReady; // L0A ping/pong 数据就绪。
    DEvent<PIPE_M, PIPE_MTE1, true, EVID_L0BFREE, EVID_L0BFREE_B> weightL0BFree;      // L0B ping/pong 复用许可。
    DEvent<PIPE_MTE1, PIPE_M, false, EVID_L0BREADY, EVID_L0BREADY_B> weightL0BReady;  // L0B ping/pong 数据就绪。
    // 2.7：accumulatorFree/accumulatorReady 软件屏障移除，L0C 读写由硬件 unit flag 同步。
    SEvent<PIPE_MTE1, PIPE_FIX, true, EVID_MIDFREE> intermediateFree;    // 中间结果区可写。
    SEvent<PIPE_FIX, PIPE_MTE1, false, EVID_MIDREADY> intermediateReady; // 中间结果区可读。

    GlobalTensor<XT> inputGlobal;               // 输入 GM 张量。
    GlobalTensor<WtT> weight1Global;            // 第一层权重 GM 张量。
    GlobalTensor<BiasT> bias1Global;            // 第一层偏置 GM 张量。
    GlobalTensor<WtT> weight2Global;            // 第二层权重 GM 张量。
    GlobalTensor<BiasT> bias2Global;            // 第二层偏置 GM 张量。
    GlobalTensor<uint64_t> dequant2Global;      // 第二层反量化表。
    GlobalTensor<uint64_t> quant1Global;        // 第一层重量化表。
    GlobalTensor<uint64_t> quant2Global;        // 第二层重量化表。
    GlobalTensor<OutT> outputGlobal;            // 输出 GM 张量。
    LocalTensor<FmT> inputL1;                   // 当前或预取输入窗口。
    LocalTensor<MidT> intermediateL1;           // 第一层输出的 L1 NZ 平面。
    LocalTensor<WtT> weight1L1;                 // 第一层权重 L1 区。
    LocalTensor<WtT> weight2L1;                 // 第二层权重 L1 区。
    LocalTensor<BiasT> bias1L1;                 // 第一层偏置 L1 区。
    LocalTensor<BiasT> bias2L1;                 // 第二层偏置 L1 区。
    LocalTensor<uint64_t> dequant2L1;           // 第二层反量化表 L1 区。
    LocalTensor<uint64_t> quant1L1;             // 第一层重量化表 L1 区。
    LocalTensor<uint64_t> quant2L1;             // 第二层重量化表 L1 区。
    DBuff<FmT, TPosition::A2> inputL0A;         // 第一层 L0A 类型视图。
    DBuff<MidT, TPosition::A2> intermediateL0A; // 第二层 L0A 类型视图，与第一层共址。
    LocalTensor<WtT> weightL0B;                 // 两层共用权重计算缓存。
    LocalTensor<AccT> accumulatorL0C;           // 两层共用累加缓存。
    DBuff<int32_t, TPosition::C2> biasTable;    // 两层分别使用的 BT 偏置区。
    Load3DCtx<FmT> load3dCtx1;                  // 第一层窗口展开配置。
    Load3DCtx<MidT> load3dCtx2;                 // 第二层窗口展开配置。
    S::BandLite currentBand;                    // 当前输出块的输入窗口。
    S::BandLite nextInputBand;                  // 下一输出块的输入窗口。
    S::FmLoadSpec inputLoadSpec;                // 首块通道分批搬入方式。
    uint8_t fixShiftIn1 = 0;                    // 第一层矩阵乘定标。
    uint8_t fixShiftIn2 = 0;                    // 第二层矩阵乘定标。
    uint8_t fixShiftOut1 = 0;                   // 第一层结果定标。
    uint8_t fixShiftOut2 = 0;                   // 第二层结果定标。
    uint8_t biasShift1 = 0;                     // 第一层偏置定标。
    uint8_t biasShift2 = 0;                     // 第二层偏置定标。
    int taskBegin = 0;                          // 本核起始块编号。
    int taskEnd = 0;                            // 本核结束块编号。
    int taskIndex = 0;                          // 当前块编号。
    int batchIndex = 0;                         // 当前批次编号。
    int rowBandIndex = 0;                       // 当前行带编号。
    int columnSegmentIndex = 0;                 // 当前列段编号。
    int inputBatchOffset = 0;                   // 当前批次输入偏移。
    int outputBatchOffset = 0;                  // 当前批次输出偏移。
    int intermediatePositions = 0;              // 当前中间平面位置数。
    int initialInputRows = 0;                   // 首次搬入的输入行数，零表示整块搬入。
    int nextInputPrefixRows = 0;                // 已提前搬入下一窗口的前缀行数。
    int nextInputBatchOffset = 0;               // 下一窗口在 GM 中的批次偏移。
    int inputSlotSequence = 0;                  // 两层共用的 L0A 交替计数。
    int accumulatorSlotSequence = 0;            // L0C 交替计数。
    int accumulatorSlotCount = 0;               // L0C 实际槽数。
    int weight1LandingSent = 0;                 // 完整 L1 区已搬入第一层段数。
    int weight1LandingConsumed = 0;             // 完整 L1 区已首次消费段数。
    int weight1StreamTotal = 0;                 // 第一层环形装载总段数。
    int weight1StreamSent = 0;                  // 第一层环形已搬入段数。
    int weight1StreamConsumed = 0;              // 第一层环形已消费段数。
    int weight1StreamSegment = 0;               // 第一层环形下次搬入的源段号。
    int weight2StreamTotal = 0;                 // 第二层环形装载总段数。
    int weight2StreamSent = 0;                  // 第二层环形已搬入段数。
    int weight2StreamConsumed = 0;              // 第二层环形已消费段数。
    int weight2StreamSegment = 0;               // 第二层环形下次搬入的源段号。
    bool landFirstWeightsInPieces = false;      // 第一层是否逐段补齐完整 L1 区。
    bool splitFirstInputLoad = false;           // 首块是否分批搬入输入通道。
    bool inputChannelsPending = false;          // 剩余输入通道是否尚未等候就绪。
    int inputChunkStage = 0;
    int inputChunkBTile = 0;
    bool hasNextInput = false;
    bool firstBandPreloaded = false;
    bool firstBandEmpty = false;
    bool firstWeightL0BPreloaded = false;
    bool landW1AfterInput = false;   // 2.6：共载 landed 模式 w1 延迟到首块 Load3D 后落位。
    bool w1L1LoadPending = false;    // 本块待发射的 w1 延迟落位。
    bool w1L1WaitPending = false;    // 待执行的 w1 落位就绪等待（B 装载侧）。
    bool weight1Resident = false;    // 第一层整套权重是否可留在 L0B。
    bool weight2Resident = false;    // 第二层整套权重是否可留在 L0B。
    bool firstLoad3D = false;        // 当前块是否尚未发起首个 Load3D。
    bool coLoadSecondPrimed = false; // 第二层共载 B(0) 是否已在 PrepareSecondLayer 预装。
    int l0pingpong = 0;              // L0A/L0B 共载全局交替计数器（2.2 伪代码同款）。
};

} // namespace FusedMultiConv2d

#endif
