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
 * \file chamfer_distance_nd.h
 * \brief ChamferDistance arch35 内核: BatchLane 向量化 + dual-path 回退
 *
 * 输入布局 (2, B, N): xyz[0] 为全部 x 坐标、xyz[1] 为全部 y 坐标。
 * 调度(dual-path, 运行时分流, TilingKey 恒 0 无二进制分叉; 判据=chunkNum,
 *   与 host CalUbSplit 的写法逐字对齐——BatchLane 记账装不下 N 时 host 必产
 *   chunkNum>=2, 见 chamfer_distance_tiling_arch35.cpp 行级注释):
 *   - chunkNum==1(N 整段驻留): BatchLane 单分片主路径。查询维映射到向量道
 *     (lane=batch), 每个 tile 取 queryTile(=VL) 个 batch, MTE2 整段连续搬
 *     x/y 平面段; VF 内对 (i,j)∈N² 以逐 lane 元素步长的 Gather(vgather2) 取
 *     各 batch 坐标, 距离与 NaN 感知 argmin 全程寄存器内更新(j 升序+严格小于
 *     +NaN 冻结 => 首个最小/首个 NaN), 结果以 Scatter 落回 UB 的 (batch, 列)
 *     布局, MTE3 整段连续刷出。同步: 全程零 V_S 标量回读; MTE2→V/V→MTE3 均
 *     由 TQue 队列事件管理。(主要性能收益所在)
 *   - chunkNum>1(N 超出 BatchLane 单分片容量): RunDirectionLegacy, 自基线
 *     c5649e6838 恢复的逐查询点路径 —— B*N 个查询点摊平分核(task=查询点),
 *     被查集合按 colsPerChunk 分段流式扫描(连续 LoadAlign 向量化)。该路径对
 *     多分片精度失败 shape 与 (2,1,N) 挂起族已证正确, 并绕开多分片 staging
 *     通路 lane>=32 的传递缺陷(指令级定位留待后续)。
 */

#ifndef CHAMFER_DISTANCE_ND_H
#define CHAMFER_DISTANCE_ND_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "chamfer_distance_tiling_data.h"

namespace ChamferDistance {
using namespace AscendC;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::UpdateMask;

// fp16/bf16 → fp32 的随路 cast trait
constexpr static AscendC::Reg::CastTrait CAST_B16_TO_FP32 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::UNKNOWN, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN};
// fp32 → fp16/bf16 出口 cast trait: 舍入取最近偶(与标量 ToBfloat16/ToHalf 口径一致)
constexpr static AscendC::Reg::CastTrait CAST_FP32_TO_B16 = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::NO_SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

// 距离的初值/中性元素: +inf 表示"还没有候选", 也是取 MIN 的单位元;
// 全候选 +inf 时下标保持 0, 与 torch.min(全 inf 段) 一致。
constexpr float DIST_INIT_VALUE = __builtin_inff();
// legacy 路径的下标哨兵: 取输出 dtype(int32)上界, 归约取 MIN 时哨兵恒不胜出,
// 有效下标恒 < len <= colsPerChunk, 撞不上。不用 NumericLimits<int32_t>::Max():
// 它不是常量表达式, 无法作 constexpr 初值。(自基线 c5649e6838 恢复)
constexpr int32_t IDX_SENTINEL = INT32_MAX;

// 标量转换: bfloat16_t 必须走 ToBfloat16(half 可 static_cast)
template <typename T>
__aicore__ inline T ScalarFromFloat(float v)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        return AscendC::ToBfloat16(v);
    } else {
        return static_cast<T>(v);
    }
}

// legacy 路径标量转换: half 有到 float 的转换, bfloat16_t 没有, 必须走 ToFloat
template <typename T>
__aicore__ inline float ScalarToFloat(const T& v)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        return AscendC::ToFloat(v);
    } else {
        return static_cast<float>(v);
    }
}

// 线性平面段 cast: b16(原始 dtype)→fp32 staging(b16 不走 gather, 先整段转 fp32)。
// 范式与旧 ChamferDistVF 的随路 cast 相同: 每轮 UpdateMask + LoadAlign + Cast + StoreAlign。
template <typename T>
__simd_vf__ inline void CastPlaneF32VF(__ubuf__ float* dst, __ubuf__ T* src, uint32_t count, uint32_t fp32Lane)
{
    AscendC::Reg::RegTensor<T> raw;
    AscendC::Reg::RegTensor<float> f;
    AscendC::Reg::MaskReg mask;
    uint32_t remain = count;
    // 每轮 fp32Lane 个 lane(=host vlFp32_, 经 tilingData.queryTile 口径)
    uint16_t repeatTimes = static_cast<uint16_t>((count + fp32Lane - 1U) / fp32Lane);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(raw, src + i * fp32Lane);
        AscendC::Reg::Cast<float, T, CAST_B16_TO_FP32>(f, raw, mask);
        AscendC::Reg::StoreAlign(dst + i * fp32Lane, f, mask);
    }
    // 尾部屏障: 保证本函数的 staging 写对后续 VF gather 可见
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}

// 线性平面段 cast: fp32 距离 staging → 出口 dtype(b16)。
// b16 存储必须带 DIST_PACK_B32(32bit 槽打包两个 b16): 裸 StoreAlign 按 32bit 槽写
// 单元素, 既产出"隔位零"的错误 dist, 又溢出 2 倍宽度覆写相邻缓冲。
template <typename T>
__simd_vf__ inline void CastPlaneB16VF(__ubuf__ T* dst, __ubuf__ float* src, uint32_t count, uint32_t fp32Lane)
{
    AscendC::Reg::RegTensor<float> f;
    AscendC::Reg::RegTensor<T> b;
    AscendC::Reg::MaskReg mask;
    uint32_t remain = count;
    // 每轮 fp32Lane 个 lane(=host vlFp32_, 经 tilingData.queryTile 口径)
    uint16_t repeatTimes = static_cast<uint16_t>((count + fp32Lane - 1U) / fp32Lane);
    // 入口屏障: VF scatter 到 distStg 的结果对本轮 LoadAlign 可见
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign(f, src + i * fp32Lane);
        AscendC::Reg::Cast<T, float, CAST_FP32_TO_B16>(b, f, mask);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + i * fp32Lane, b, mask);
    }
}

// BatchLane 核心: 一个 (tile, 查询行分片) 的全部 (i, j) 对遍历。
// lane=batch; 坐标以 Gather(逐 lane 元素步长=cols, 源=UB 内 (lane, 列) 行主序平面段)载入;
// 距离与 NaN 感知 argmin 在寄存器内原位更新:
//   take = (d 为 NaN || d < best) && 未冻结;  命中 NaN 即冻结该 lane(首 NaN 下标保持)。
//   pass 序 j 升序(j0 起全局递增) + 严格小于 => 并列取首个最小、NaN 取首个 NaN, 与
//   golden(torch.min)及旧实现语义一致。
// 跨迭代状态只走值寄存器(best/bestIdx/nanF), 掩码全部轮内新鲜产生(编译器友好范式)。
// 多分片 BatchLane 已废弃(多分片场景由 legacy 路径承载); 若将来重开, 需恢复寄存器状态经 UB acc 缓冲中转(SPILL)与 host
// 逐 lane*列记账, 实现要点见本 PR 评审讨论。
//
// 尾 tile 的 [tb, VL) lane 读到的是本缓冲内陈旧值, 其 Scatter 落点在本分配内且
// 不参与 Flush, 无副作用。
__simd_vf__ inline void BatchLaneTileVF(__ubuf__ float* qxF, __ubuf__ float* qyF, __ubuf__ float* sxF,
                                        __ubuf__ float* syF, __ubuf__ float* distDst, __ubuf__ int32_t* idxDst,
                                        int32_t cols, int32_t rc, int32_t sc, int32_t j0)
{
    AscendC::Reg::RegTensor<float> qxi, qyi, sxj, syj, dx, dy, sqx, sqy, d, dT, best, nanF, nanFT, oneF, halfF;
    AscendC::Reg::RegTensor<int32_t> bestIdx, bestIdxT, laneIdx, qIdx, sIdx, jReg, colStride;
    AscendC::Reg::MaskReg allF = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg allI = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg nanM, ltM, orM, liveM, takeM;

    // 读前屏障: 保证上游 VF 调用(b16 staging cast / distStg)的 VEC_STORE
    // 对本轮 gather 可见。LocalMemBar 只允许出现在 __simd_vf__ 体内——在 __aicore__
    // 成员函数中调用会触发编译器前端崩溃(bisheng 139)。
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    // lane → lane*cols 的元素下标基(逐 lane 步长 = cols)
    AscendC::Reg::Arange(laneIdx, static_cast<int32_t>(0));
    AscendC::Reg::Duplicate(colStride, cols);
    AscendC::Reg::Mul(laneIdx, laneIdx, colStride, allI);
    AscendC::Reg::Duplicate(oneF, 1.0f);
    AscendC::Reg::Duplicate(halfF, 0.5f);

    for (int32_t i = 0; i < rc; ++i) {
        AscendC::Reg::Adds(qIdx, laneIdx, i, allI);
        AscendC::Reg::Gather<float, float, uint32_t>(qxi, qxF, (AscendC::Reg::RegTensor<uint32_t>&)qIdx, allF);
        AscendC::Reg::Gather<float, float, uint32_t>(qyi, qyF, (AscendC::Reg::RegTensor<uint32_t>&)qIdx, allF);
        AscendC::Reg::Duplicate(best, DIST_INIT_VALUE);
        AscendC::Reg::Duplicate(bestIdx, 0);
        AscendC::Reg::Duplicate(nanF, 0.0f);
        for (int32_t j = 0; j < sc; ++j) {
            AscendC::Reg::Adds(sIdx, laneIdx, j, allI);
            AscendC::Reg::Gather<float, float, uint32_t>(sxj, sxF, (AscendC::Reg::RegTensor<uint32_t>&)sIdx, allF);
            AscendC::Reg::Gather<float, float, uint32_t>(syj, syF, (AscendC::Reg::RegTensor<uint32_t>&)sIdx, allF);
            // d = (x1 - x2)^2 + (y1 - y2)^2; 减法取反逐位精确, 平方后与 (x2-x1)^2 逐位一致
            AscendC::Reg::Sub(dx, qxi, sxj, allF);
            AscendC::Reg::Sub(dy, qyi, syj, allF);
            AscendC::Reg::Mul(sqx, dx, dx, allF);
            AscendC::Reg::Mul(sqy, dy, dy, allF);
            AscendC::Reg::Add(d, sqx, sqy, allF);
            // 自比不等即 NaN(该编译链无 isnan); take = (NaN || 严格小于) && 未冻结
            AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(nanM, d, d, allF);
            AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(ltM, d, best, allF);
            AscendC::Reg::Or(orM, nanM, ltM, allF);
            AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(liveM, nanF, halfF, allF); // 未冻结
            AscendC::Reg::And(takeM, orM, liveM, allF);
            AscendC::Reg::Duplicate(jReg, j0 + j);
            AscendC::Reg::Select(dT, d, best, takeM);
            AscendC::Reg::Move(best, dT);
            AscendC::Reg::Select(bestIdxT, jReg, bestIdx, takeM);
            AscendC::Reg::Move(bestIdx, bestIdxT);
            AscendC::Reg::Select(nanFT, oneF, nanF, nanM); // 命中 NaN 置 1
            AscendC::Reg::Max(nanF, nanF, nanFT, allF);    // 粘性冻结
        }
        AscendC::Reg::Scatter<float, uint32_t>(distDst, best, (AscendC::Reg::RegTensor<uint32_t>&)qIdx, allF);
        AscendC::Reg::Scatter<int32_t, uint32_t>(idxDst, bestIdx, (AscendC::Reg::RegTensor<uint32_t>&)qIdx, allI);
    }
    // 尾部屏障: distStg 的 scatter 对下游消费者(出口 cast)可见
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
}

// ==================== legacy 逐查询点路径(自基线 c5649e6838 恢复, chunkNum_>1 分流) ====================
// 以下三个 VF 函数与标量辅助为基线原样恢复, 服务 RunDirectionLegacy:
// 每个查询点对被查集合的一个 colsPerChunk 段做"算距离→段内归约→跨段标量更新"。

// VF 计算段: 一次算一段被查点到查询点的平方距离。
// 范式照 activation/relu6_d 的工作实现 —— __simd_vf__ 自由函数 + 每轮 UpdateMask + 裸指针推进;
// 成员函数里包 __VEC_SCOPE__ 再配 AddrReg/三元选 mask 会触发后端 "Unsupported Inst must be hoisted"。
// fp16/bf16 在这里随路 DIST_UNPACK_B16 载入 + Cast 到 fp32, 不另开 fp32 暂存缓冲。
template <typename T>
__simd_vf__ inline void ChamferDistVF(__ubuf__ float* distAddr, __ubuf__ T* xAddr, __ubuf__ T* yAddr, float negX1,
                                      float negY1, uint32_t count, uint32_t fp32Lane, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<float> dx;
    AscendC::Reg::RegTensor<float> dy;
    AscendC::Reg::RegTensor<float> sqX;
    AscendC::Reg::RegTensor<float> sqY;
    AscendC::Reg::MaskReg mask;
    uint32_t remain = count; // UpdateMask 每轮自行按 VL 递减, 无需外部再算余量

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(remain);
        if constexpr (IsSameType<T, float>::value) {
            AscendC::Reg::LoadAlign(dx, xAddr + i * fp32Lane);
            AscendC::Reg::LoadAlign(dy, yAddr + i * fp32Lane);
        } else {
            AscendC::Reg::RegTensor<T> rawX;
            AscendC::Reg::RegTensor<T> rawY;
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(rawX, xAddr + i * fp32Lane);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(rawY, yAddr + i * fp32Lane);
            AscendC::Reg::Cast<float, T, CAST_B16_TO_FP32>(dx, rawX, mask);
            AscendC::Reg::Cast<float, T, CAST_B16_TO_FP32>(dy, rawY, mask);
        }
        // d = (x2 - x1)^2 + (y2 - y1)^2, 标量用加负值
        AscendC::Reg::Adds(dx, dx, negX1, mask);
        AscendC::Reg::Adds(dy, dy, negY1, mask);
        AscendC::Reg::Mul(sqX, dx, dx, mask);
        AscendC::Reg::Mul(sqY, dy, dy, mask);
        AscendC::Reg::Add(sqX, sqX, sqY, mask);
        AscendC::Reg::StoreAlign(distAddr + i * fp32Lane, sqX, mask);
    }
}

// 段内 (最小值, 下标) 的归约: 中性值放寄存器, 尾部由 UpdateMask 关掉, 全程不动 UB。
// 范式对齐 activation/softmax_cross_entropy_with_logits 的 VfReduceMax 与
// activation/log_softmax_v2 的跨道 Reduce 取回方式。
//
// 不要改回库的 ReduceMin(dst, src, work, count, calIndex): 它需要一块与段等长的 work
// tensor 常驻 UB; 以 FLT_MAX 作累加初值会把整段 +inf 截断成 FLT_MAX 而需事后补偿; 且
// NaN 时给回的下标不是首个 NaN, 要再补一趟按 AlignUp(len, VL) 的比较扫描 —— 那趟必须
// 先把 [len, AlignUp(len, VL)) 的上段残留写成中性值, 而从 distBuf[len] 起的向量写在
// len 非 32B 整数倍时是非对齐 UB 地址, 真机报 AIC_ERROR 340(VEC_ERR_UB_ADDR_OVERFLOW_T0)。

// 第一趟: 非 NaN 元素的最小值 + 首个 NaN 的下标(段内无 NaN 时给回哨兵)
__simd_vf__ inline void MinScanVF(__ubuf__ float* distAddr, uint32_t count, uint32_t fp32Lane, uint16_t repeatTimes,
                                  __ubuf__ float* outMin, __ubuf__ int32_t* outNanIdx)
{
    AscendC::Reg::RegTensor<float> loaded;
    AscendC::Reg::RegTensor<float> d;
    AscendC::Reg::RegTensor<float> minVal;
    AscendC::Reg::RegTensor<float> infReg;
    AscendC::Reg::RegTensor<int32_t> idx;
    AscendC::Reg::RegTensor<int32_t> idxOrSent;
    AscendC::Reg::RegTensor<int32_t> nanIdx;
    AscendC::Reg::RegTensor<int32_t> sentReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg isNan;
    AscendC::Reg::MaskReg allF = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg oneF = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    AscendC::Reg::MaskReg allI = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg oneI = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::VL1>();

    AscendC::Reg::Duplicate(infReg, DIST_INIT_VALUE);
    AscendC::Reg::Duplicate(minVal, DIST_INIT_VALUE);
    AscendC::Reg::Duplicate(sentReg, IDX_SENTINEL);
    AscendC::Reg::Duplicate(nanIdx, IDX_SENTINEL);

    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign(loaded, distAddr + i * fp32Lane);
        // 无效道立刻换成中性值: 之后一律按全道计算, 无需再关心 mask 的 merge 语义。
        // +inf 只有在整段真实值都是 +inf 时才可能"胜出", 那时最小值本就是 +inf;
        // 下标另由无效道置哨兵解决, 不会指到尾部。
        AscendC::Reg::Select(d, loaded, infReg, mask);
        AscendC::Reg::Arange(idx, static_cast<int32_t>(i * fp32Lane));
        // 自比不等即 NaN(arch35 这条编译链没有 isnan(), AscendC 也未提供 NaN 判定 API)
        AscendC::Reg::Compare<float, AscendC::CMPMODE::NE>(isNan, d, d, allF);
        // NaN 不必先剔除再求最小值: 段内一旦有 NaN, ReduceChunk 会走哨兵分支提前返回,
        // minVal 不参与结果。省掉每轮一次 Select。
        AscendC::Reg::Min(minVal, minVal, d, allF);
        AscendC::Reg::Select(idxOrSent, idx, sentReg, isNan);
        AscendC::Reg::Min(nanIdx, nanIdx, idxOrSent, allI); // MIN 天然取首个 NaN
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MIN>(minVal, minVal, allF);
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MIN>(nanIdx, nanIdx, allI);
    AscendC::Reg::StoreAlign(outMin, minVal, oneF);
    AscendC::Reg::StoreAlign(outNanIdx, nanIdx, oneI);
}

// 第二趟: 段内首个等于 target 的下标(段内无 NaN 时才需要)
__simd_vf__ inline void FirstEqIdxVF(__ubuf__ float* distAddr, uint32_t count, uint32_t fp32Lane, uint16_t repeatTimes,
                                     float target, __ubuf__ int32_t* outIdx)
{
    AscendC::Reg::RegTensor<float> d;
    AscendC::Reg::RegTensor<int32_t> idx;
    AscendC::Reg::RegTensor<int32_t> idxSafe;
    AscendC::Reg::RegTensor<int32_t> idxOrSent;
    AscendC::Reg::RegTensor<int32_t> best;
    AscendC::Reg::RegTensor<int32_t> sentReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::MaskReg eq;
    AscendC::Reg::MaskReg allF = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg allI = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg oneI = AscendC::Reg::CreateMask<int32_t, AscendC::Reg::MaskPattern::VL1>();

    AscendC::Reg::Duplicate(sentReg, IDX_SENTINEL);
    AscendC::Reg::Duplicate(best, IDX_SENTINEL);

    uint32_t remain = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = AscendC::Reg::UpdateMask<float>(remain);
        AscendC::Reg::LoadAlign(d, distAddr + i * fp32Lane);
        AscendC::Reg::Arange(idx, static_cast<int32_t>(i * fp32Lane));
        // 无效道的下标置哨兵: 即便它的值恰好等于 target 也不会被选中
        AscendC::Reg::Select(idxSafe, idx, sentReg, mask);
        AscendC::Reg::Compares<float, AscendC::CMPMODE::EQ>(eq, d, target, allF);
        AscendC::Reg::Select(idxOrSent, idxSafe, sentReg, eq);
        AscendC::Reg::Min(best, best, idxOrSent, allI); // MIN 天然取首个
    }
    AscendC::Reg::Reduce<AscendC::Reg::ReduceType::MIN>(best, best, allI);
    AscendC::Reg::StoreAlign(outIdx, best, oneI);
}
// ==================== legacy 路径 VF 函数结束 ====================

template <typename T>
class ChamferDistanceND {
public:
    __aicore__ inline ChamferDistanceND() {}

    __aicore__ inline void Init(GM_ADDR xyz1, GM_ADDR xyz2, GM_ADDR dist1, GM_ADDR dist2, GM_ADDR idx1, GM_ADDR idx2,
                                const ChamferDistanceArch35TilingData* tiling, TPipe* pipe);
    __aicore__ inline void Process();

private:
    // 一个方向: lane=batch 的 BatchLane 扫描, 结果落 dist/idx
    __aicore__ inline void RunDirection(const GlobalTensor<T>& queryGm, const GlobalTensor<T>& scanGm,
                                        const GlobalTensor<T>& distGm, const GlobalTensor<int32_t>& idxGm);
    // b16 专属: 两个原始 dtype 平面队列张量整段 cast 到各自 fp32 staging(gather 只走
    // fp32), cast 完即释放原始队列张量, staging 指针经出参带回。query/scan 两侧共用
    // (缓冲与队列由实参区分); fp32 路径无 staging, 不经本函数。
    __aicore__ inline void PrepareF32Plane(LocalTensor<T> xT, LocalTensor<T> yT, TQue<TPosition::VECIN, 1>& xQue,
                                           TQue<TPosition::VECIN, 1>& yQue, TBuf<TPosition::VECCALC>& xF32Buf,
                                           TBuf<TPosition::VECCALC>& yF32Buf, uint32_t count, __ubuf__ float*& xF,
                                           __ubuf__ float*& yF);
    // 一个坐标平面分片 GM→UB: 单分片主路径整段连续搬(blockCount=1, 步长 0)
    __aicore__ inline void LoadPlaneChunk(const LocalTensor<T>& buf, const GlobalTensor<T>& gm, int64_t baseElem,
                                          int64_t tileBatches, int64_t colOff, int64_t cols);
    __aicore__ inline void FlushOutChunk(const GlobalTensor<T>& distGm, const GlobalTensor<int32_t>& idxGm, int64_t b0,
                                         int64_t tileBatches, int64_t colOff, int64_t cols);
    // ===== legacy 逐查询点路径(chunkNum_>1 分流, 自基线 c5649e6838 恢复) =====
    // 一个方向: query 集合逐点扫 scan 集合, 结果落 dist/idx
    __aicore__ inline void RunDirectionLegacy(const GlobalTensor<T>& queryGm, const GlobalTensor<T>& scanGm,
                                              const GlobalTensor<T>& distGm, const GlobalTensor<int32_t>& idxGm);
    __aicore__ inline void CopyInQuery(const GlobalTensor<T>& queryGm, int64_t taskBase, int64_t len);
    __aicore__ inline void CopyInScan(const GlobalTensor<T>& scanGm, int64_t base, int64_t len);
    // 候选块要被查询 tile 内多个查询点复用, 故把"取缓冲/算距离/放缓冲"拆开
    __aicore__ inline void AcquireScan();
    __aicore__ inline void CalcDistVecKeep(int64_t len, float x1, float y1);
    __aicore__ inline void FreeScan();
    __aicore__ inline void ScanBatchSegment(const GlobalTensor<T>& scanGm, const LocalTensor<T>& queryXBuf,
                                            const LocalTensor<T>& queryYBuf, const LocalTensor<float>& bestBuf,
                                            const LocalTensor<int32_t>& bestIdxBuf, int64_t bIdx, int64_t k0,
                                            int64_t k1);
    __aicore__ inline void ReduceChunk(int64_t len, float& segMin, int32_t& segIdx);
    __aicore__ inline void FlushOut(const GlobalTensor<T>& distGm, const GlobalTensor<int32_t>& idxGm, int64_t taskBase,
                                    int64_t count);

    __aicore__ inline int64_t AlignUp(int64_t x, int64_t base) const { return (x + base - 1) / base * base; }

    TPipe* pipe_ = nullptr;
    GlobalTensor<T> xyz1Gm_;
    GlobalTensor<T> xyz2Gm_;
    GlobalTensor<T> dist1Gm_;
    GlobalTensor<T> dist2Gm_;
    GlobalTensor<int32_t> idx1Gm_;
    GlobalTensor<int32_t> idx2Gm_;

    // x/y 分成两块独立缓冲: 同一块里用元素偏移取 y, 在 fp16/bf16 下偏移不满足
    // 向量访存 32B 对齐, 真机报 VEC_ERROR(与旧实现同源的坑, 保留分离布局)。
    TQue<TPosition::VECIN, 1> qxQue_; // 查询 tile 的 x 平面分片(原始 dtype)
    TQue<TPosition::VECIN, 1> qyQue_; // 查询 tile 的 y 平面分片
    TQue<TPosition::VECIN, 1> sxQue_; // 被查 tile 的 x 平面分片
    TQue<TPosition::VECIN, 1> syQue_; // 被查 tile 的 y 平面分片
    // b16 专属: 整段转 fp32 后的 staging(gather 只走 fp32)与出口距离 staging
    TBuf<TPosition::VECCALC> qxF32Buf_;
    TBuf<TPosition::VECCALC> qyF32Buf_;
    TBuf<TPosition::VECCALC> sxF32Buf_;
    TBuf<TPosition::VECCALC> syF32Buf_;
    TBuf<TPosition::VECCALC> distStgBuf_;
    TQue<TPosition::VECOUT, 1> outDistQue_;
    TQue<TPosition::VECOUT, 1> outIdxQue_;

    // ===== legacy 逐查询点路径缓冲(仅 chunkNum_>1 时在 Init 分配; 两路共用 outDist/outIdx 出队) =====
    // x/y 分成两块独立缓冲: 放同一块里用元素偏移取 y, 在 fp16/bf16 下偏移只有 VL 的一半
    // 字节数, 不满足向量访存对齐, 真机报 VEC_ERROR(与 BatchLane 保留分离布局同源的坑)。
    TQue<TPosition::VECIN, 1> scanXQue_; // 被查段的 x(原始 dtype, fp16/bf16 在 VF 内随路转 fp32)
    TQue<TPosition::VECIN, 1> scanYQue_; // 被查段的 y(同上)
    // 查询点 x/y 也必须分成两块: 同一块里用元素偏移取 y, 在 fp16/bf16 下偏移只有 16B,
    // 不满足 UB 搬运的 32B 对齐(与 scan 缓冲同源的坑)
    TBuf<TPosition::VECCALC> queryXBuf_;
    TBuf<TPosition::VECCALC> queryYBuf_; // 当前输出块的查询点 x/y(原始 dtype)
    TBuf<TPosition::VECCALC> distBuf_;   // 段内距离(fp32)
    // 归约结果各占一个独立 UB block: 起始地址天然 32B 对齐, 不做块内偏移
    TBuf<TPosition::VECCALC> redMinBuf_; // 段内最小值
    TBuf<TPosition::VECCALC> redIdxBuf_; // 段内下标(首个 NaN 或首个最小值)
    LocalTensor<T> scanX_;               // 当前候选块(tile 内复用, 用完再 FreeScan)
    LocalTensor<T> scanY_;
    TBuf<TPosition::VECCALC> bestBuf_;    // 查询 tile 内每点的跨段最小值
    TBuf<TPosition::VECCALC> bestIdxBuf_; // 对应下标

    int64_t b_ = 0;
    int64_t n_ = 0;
    int64_t planeSize_ = 0; // B*N, x 平面与 y 平面的间距
    int64_t taskNum_ = 0;
    int64_t colsPerChunk_ = 0; // 列分片宽 C(单分片时 = N; legacy 路径兼作扫描段长, host 保证 VL 对齐)
    int64_t chunkNum_ = 0;     // 列分片数(=1 为整段主路径; >1 时 dual-path 分流到 legacy 路径)
    int64_t tileBatches_ = 0; // 每 tile 的 batch lane 数(host 下发, =VL fp32)
    int64_t bBegin_ = 0;      // 本核覆盖的 batch 区间(核边界 batch 幂等双写, 同值)
    int64_t bEnd_ = 0;
    int64_t startTask_ = 0;
    int64_t endTask_ = 0;
    int64_t outTileLen_ = 0; // legacy 路径查询点分块大小(=queryTile, 32B 的整数倍)

protected:
    constexpr static uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int64_t BITS_PER_BYTE = 8;
    constexpr static uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
};

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::Init(GM_ADDR xyz1, GM_ADDR xyz2, GM_ADDR dist1, GM_ADDR dist2,
                                                  GM_ADDR idx1, GM_ADDR idx2,
                                                  const ChamferDistanceArch35TilingData* tiling, TPipe* pipe)
{
    pipe_ = pipe;
    b_ = tiling->b;
    n_ = tiling->n;
    planeSize_ = b_ * n_;
    taskNum_ = tiling->taskNum;
    colsPerChunk_ = tiling->colsPerChunk;
    chunkNum_ = tiling->chunkNum;
    tileBatches_ = tiling->queryTile;

    int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    startTask_ = blockIdx * tiling->tasksPerCore;
    int64_t myTasks = (blockIdx == tiling->realCoreNum - 1) ? tiling->tailTasks : tiling->tasksPerCore;
    endTask_ = startTask_ + myTasks;
    // task 区间 → batch 区间: 首批向下取整/末批向上取整, 保证覆盖全部查询点;
    // 与相邻核重叠的边界 batch 双写同值(确定性 VF, 无跨核顺序约束), 见调度契约。
    if (n_ > 0) {
        bBegin_ = startTask_ / n_;
        bEnd_ = (endTask_ + n_ - 1) / n_;
    }

    xyz1Gm_.SetGlobalBuffer((__gm__ T*)xyz1);
    xyz2Gm_.SetGlobalBuffer((__gm__ T*)xyz2);
    dist1Gm_.SetGlobalBuffer((__gm__ T*)dist1);
    dist2Gm_.SetGlobalBuffer((__gm__ T*)dist2);
    idx1Gm_.SetGlobalBuffer((__gm__ int32_t*)idx1);
    idx2Gm_.SetGlobalBuffer((__gm__ int32_t*)idx2);

    // dual-path 缓冲分配(与 Process() 的 chunkNum_>1 分流一致): 两路各自按自己的
    // UB 记账开缓冲, 互不挤占对方预算(host CalUbSplit 按所选路径的记账反解参数)。
    if (chunkNum_ > 1) {
        // legacy 逐查询点路径缓冲(基线 c5649e6838 原样恢复)。
        // 查询点分块: 候选块从 GM 搬一次要服务整个查询 tile(见 RunDirectionLegacy
        // 的循环次序), tile 越大 GM 访存越省 —— 原实现每个查询点都重搬一遍全部候选,
        // 访存量是 O(查询数×候选数)。仍保持 32B 的整数倍, 输出按整块落盘。
        outTileLen_ = tiling->queryTile;    // host 下发, kernel 不自带缓冲尺寸常量
        int64_t chunkAlign = colsPerChunk_; // host 保证已按 VL 对齐, kernel 不再自算
        pipe_->InitBuffer(scanXQue_, 1, static_cast<uint32_t>(chunkAlign * sizeof(T)));
        pipe_->InitBuffer(scanYQue_, 1, static_cast<uint32_t>(chunkAlign * sizeof(T)));
        pipe_->InitBuffer(distBuf_, static_cast<uint32_t>(chunkAlign * sizeof(float)));
        pipe_->InitBuffer(queryXBuf_, static_cast<uint32_t>(outTileLen_ * sizeof(T)));
        pipe_->InitBuffer(queryYBuf_, static_cast<uint32_t>(outTileLen_ * sizeof(T)));
        pipe_->InitBuffer(redMinBuf_, BLOCK_SIZE);
        pipe_->InitBuffer(redIdxBuf_, BLOCK_SIZE);
        // 跨候选块的逐查询点最小值/下标累加器(tile 内每个查询点各一份)
        pipe_->InitBuffer(bestBuf_, static_cast<uint32_t>(outTileLen_ * sizeof(float)));
        pipe_->InitBuffer(bestIdxBuf_, static_cast<uint32_t>(outTileLen_ * sizeof(int32_t)));
        pipe_->InitBuffer(outDistQue_, 1, static_cast<uint32_t>(outTileLen_ * sizeof(T)));
        pipe_->InitBuffer(outIdxQue_, 1, static_cast<uint32_t>(outTileLen_ * sizeof(int32_t)));
        return;
    }
    // BatchLane 单分片路径缓冲: 一律按固定 lane 数(VL)开: 尾 tile 的空闲 lane 读写都
    // 落在本分配内。host 的 CalUbSplit 按同一口径(VL 行)记账, 保证总占用不超 UB。
    uint32_t chunkBytes = static_cast<uint32_t>(VL_FP32 * colsPerChunk_);
    pipe_->InitBuffer(qxQue_, 1, chunkBytes * static_cast<uint32_t>(sizeof(T)));
    pipe_->InitBuffer(qyQue_, 1, chunkBytes * static_cast<uint32_t>(sizeof(T)));
    pipe_->InitBuffer(sxQue_, 1, chunkBytes * static_cast<uint32_t>(sizeof(T)));
    pipe_->InitBuffer(syQue_, 1, chunkBytes * static_cast<uint32_t>(sizeof(T)));
    if constexpr (!IsSameType<T, float>::value) {
        pipe_->InitBuffer(qxF32Buf_, chunkBytes * static_cast<uint32_t>(sizeof(float)));
        pipe_->InitBuffer(qyF32Buf_, chunkBytes * static_cast<uint32_t>(sizeof(float)));
        pipe_->InitBuffer(sxF32Buf_, chunkBytes * static_cast<uint32_t>(sizeof(float)));
        pipe_->InitBuffer(syF32Buf_, chunkBytes * static_cast<uint32_t>(sizeof(float)));
        pipe_->InitBuffer(distStgBuf_, chunkBytes * static_cast<uint32_t>(sizeof(float)));
    }
    pipe_->InitBuffer(outDistQue_, 1, chunkBytes * static_cast<uint32_t>(sizeof(T)));
    pipe_->InitBuffer(outIdxQue_, 1, chunkBytes * static_cast<uint32_t>(sizeof(int32_t)));
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::Process()
{
    if (taskNum_ <= 0 || n_ <= 0 || startTask_ >= endTask_) {
        return;
    }
    // dual-path 运行时分流(TilingKey 恒 0, 无二进制分叉)。判定依据 chunkNum, 与 host
    // 侧 CalUbSplit 的写法逐字一致(host: BatchLane 记账装不下 N 时必产 chunkNum>=2,
    // 含"旧路径段能整装 N 时强制二分"的路由不变量, 见 tiling cpp 行级注释):
    //   chunkNum_>1  → legacy 逐查询点路径(基线 c5649e6838)——多分片 BatchLane 数据
    //                  通路缺陷(精度/挂起/回退三族)全部绕开;
    //   chunkNum_==1 → BatchLane 单分片主路径(主要性能收益所在, 行为不变)。
    if (chunkNum_ > 1) {
        RunDirectionLegacy(xyz1Gm_, xyz2Gm_, dist1Gm_, idx1Gm_); // set1 -> set2
        RunDirectionLegacy(xyz2Gm_, xyz1Gm_, dist2Gm_, idx2Gm_); // set2 -> set1
    } else {
        RunDirection(xyz1Gm_, xyz2Gm_, dist1Gm_, idx1Gm_); // set1 -> set2
        RunDirection(xyz2Gm_, xyz1Gm_, dist2Gm_, idx2Gm_); // set2 -> set1
    }
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::LoadPlaneChunk(const LocalTensor<T>& buf, const GlobalTensor<T>& gm,
                                                            int64_t baseElem, int64_t tileBatches, int64_t colOff,
                                                            int64_t cols)
{
    // 单分片主路径: tile 的 tileBatches*cols 个元素在 GM 内连续, 一整块搬。
    // 不在单分片用多块微块形态: N=1 时每块仅 2/4 字节, 实测输出损坏。
    // (多分片 BatchLane 通路已由 legacy 逐查询点路径承载并删除, 见 Process 分流注释)
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(tileBatches * cols * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> pad;
    pad.isPad = true;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = ScalarFromFloat<T>(0.0f);
    AscendC::DataCopyPad(buf, gm[baseElem + colOff], params, pad);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::FlushOutChunk(const GlobalTensor<T>& distGm,
                                                           const GlobalTensor<int32_t>& idxGm, int64_t b0,
                                                           int64_t tileBatches, int64_t colOff, int64_t cols)
{
    LocalTensor<T> outDist = outDistQue_.template DeQue<T>();
    LocalTensor<int32_t> outIdx = outIdxQue_.template DeQue<int32_t>();

    // 单分片主路径: tile 的 tileBatches*cols 个元素在 GM 内连续, 一整块刷出。
    // (多分片 BatchLane 通路已由 legacy 逐查询点路径承载并删除, 见 Process 分流注释)
    DataCopyExtParams distParams;
    distParams.blockCount = 1;
    distParams.blockLen = static_cast<uint32_t>(tileBatches * cols * sizeof(T));
    distParams.srcStride = 0;
    distParams.dstStride = 0;
    AscendC::DataCopyPad(distGm[b0 * n_ + colOff], outDist, distParams);
    DataCopyExtParams idxParams = distParams;
    idxParams.blockLen = static_cast<uint32_t>(tileBatches * cols * sizeof(int32_t));
    AscendC::DataCopyPad(idxGm[b0 * n_ + colOff], outIdx, idxParams);

    outDistQue_.FreeTensor(outDist);
    outIdxQue_.FreeTensor(outIdx);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::PrepareF32Plane(LocalTensor<T> xT, LocalTensor<T> yT,
                                                             TQue<TPosition::VECIN, 1>& xQue,
                                                             TQue<TPosition::VECIN, 1>& yQue,
                                                             TBuf<TPosition::VECCALC>& xF32Buf,
                                                             TBuf<TPosition::VECCALC>& yF32Buf, uint32_t count,
                                                             __ubuf__ float*& xF, __ubuf__ float*& yF)
{
    LocalTensor<float> xF32 = xF32Buf.template Get<float>();
    LocalTensor<float> yF32 = yF32Buf.template Get<float>();
    // fp32Lane 口径: tilingData.queryTile(host vlFp32_)下发, 成员 tileBatches_ 转存(与 legacy 路径同源)
    uint32_t fp32Lane = static_cast<uint32_t>(tileBatches_);
    CastPlaneF32VF<T>((__ubuf__ float*)xF32.GetPhyAddr(), (__ubuf__ T*)xT.GetPhyAddr(), count, fp32Lane);
    CastPlaneF32VF<T>((__ubuf__ float*)yF32.GetPhyAddr(), (__ubuf__ T*)yT.GetPhyAddr(), count, fp32Lane);
    xF = (__ubuf__ float*)xF32.GetPhyAddr();
    yF = (__ubuf__ float*)yF32.GetPhyAddr();
    xQue.FreeTensor(xT);
    yQue.FreeTensor(yT);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::RunDirection(const GlobalTensor<T>& queryGm, const GlobalTensor<T>& scanGm,
                                                          const GlobalTensor<T>& distGm,
                                                          const GlobalTensor<int32_t>& idxGm)
{
    for (int64_t b0 = bBegin_; b0 < bEnd_; b0 += tileBatches_) {
        int64_t tb = (bEnd_ - b0) < tileBatches_ ? (bEnd_ - b0) : tileBatches_;
        for (int64_t i0 = 0; i0 < n_; i0 += colsPerChunk_) {
            int64_t rc = (n_ - i0) < colsPerChunk_ ? (n_ - i0) : colsPerChunk_;
            LocalTensor<T> qxT = qxQue_.template AllocTensor<T>();
            LocalTensor<T> qyT = qyQue_.template AllocTensor<T>();
            LoadPlaneChunk(qxT, queryGm, b0 * n_, tb, i0, rc);
            LoadPlaneChunk(qyT, queryGm, planeSize_ + b0 * n_, tb, i0, rc);
            qxQue_.template EnQue<T>(qxT);
            qyQue_.template EnQue<T>(qyT);
            qxT = qxQue_.template DeQue<T>();
            qyT = qyQue_.template DeQue<T>();
            __ubuf__ float* qxF = nullptr;
            __ubuf__ float* qyF = nullptr;
            if constexpr (IsSameType<T, float>::value) {
                // fp32: 队列张量即 fp32 源, gather 直取, 无 staging
                qxF = (__ubuf__ float*)qxT.GetPhyAddr();
                qyF = (__ubuf__ float*)qyT.GetPhyAddr();
            } else {
                PrepareF32Plane(qxT, qyT, qxQue_, qyQue_, qxF32Buf_, qyF32Buf_,
                                static_cast<uint32_t>(tb * colsPerChunk_), qxF, qyF);
            }
            LocalTensor<T> outDist = outDistQue_.template AllocTensor<T>();
            LocalTensor<int32_t> outIdx = outIdxQue_.template AllocTensor<int32_t>();
            __ubuf__ float* distDst = nullptr;
            if constexpr (IsSameType<T, float>::value) {
                distDst = (__ubuf__ float*)outDist.GetPhyAddr();
            } else {
                distDst = (__ubuf__ float*)distStgBuf_.template Get<float>().GetPhyAddr();
            }
            __ubuf__ int32_t* idxDst = (__ubuf__ int32_t*)outIdx.GetPhyAddr();
            // 注意: __simd_vf__ 函数的指针实参必须两两不同——
            // 别名实参会触发编译器前端通道推断崩溃(139)。
            for (int64_t j0 = 0; j0 < n_; j0 += colsPerChunk_) {
                int64_t sc = (n_ - j0) < colsPerChunk_ ? (n_ - j0) : colsPerChunk_;
                LocalTensor<T> sxT = sxQue_.template AllocTensor<T>();
                LocalTensor<T> syT = syQue_.template AllocTensor<T>();
                LoadPlaneChunk(sxT, scanGm, b0 * n_, tb, j0, sc);
                LoadPlaneChunk(syT, scanGm, planeSize_ + b0 * n_, tb, j0, sc);
                sxQue_.template EnQue<T>(sxT);
                syQue_.template EnQue<T>(syT);
                sxT = sxQue_.template DeQue<T>();
                syT = syQue_.template DeQue<T>();
                __ubuf__ float* sxF = nullptr;
                __ubuf__ float* syF = nullptr;
                if constexpr (IsSameType<T, float>::value) {
                    sxF = (__ubuf__ float*)sxT.GetPhyAddr();
                    syF = (__ubuf__ float*)syT.GetPhyAddr();
                } else {
                    PrepareF32Plane(sxT, syT, sxQue_, syQue_, sxF32Buf_, syF32Buf_,
                                    static_cast<uint32_t>(tb * colsPerChunk_), sxF, syF);
                }
                // 单分片主路径(整段 N 驻留): 每个查询行分片一遍 (i, j) 全遍历
                BatchLaneTileVF(qxF, qyF, sxF, syF, distDst, idxDst, static_cast<int32_t>(colsPerChunk_),
                                static_cast<int32_t>(rc), static_cast<int32_t>(sc), static_cast<int32_t>(j0));
                if constexpr (IsSameType<T, float>::value) {
                    sxQue_.FreeTensor(sxT);
                    syQue_.FreeTensor(syT);
                }
            }
            if constexpr (IsSameType<T, float>::value) {
                qxQue_.FreeTensor(qxT);
                qyQue_.FreeTensor(qyT);
            } else {
                // fp32Lane 口径同 PrepareF32Plane: tilingData.queryTile(host vlFp32_, 成员 tileBatches_ 转存)
                CastPlaneB16VF<T>((__ubuf__ T*)outDist.GetPhyAddr(), distDst, static_cast<uint32_t>(tb * colsPerChunk_),
                                  static_cast<uint32_t>(tileBatches_));
            }
            outDistQue_.template EnQue<T>(outDist);
            outIdxQue_.template EnQue<int32_t>(outIdx);
            FlushOutChunk(distGm, idxGm, b0, tb, i0, rc);
        }
    }
}

// ==================== legacy 逐查询点路径实现(自基线 c5649e6838 恢复, chunkNum_>1 分流) ====================

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::CopyInQuery(const GlobalTensor<T>& queryGm, int64_t taskBase, int64_t len)
{
    LocalTensor<T> xBuf = queryXBuf_.template Get<T>();
    LocalTensor<T> yBuf = queryYBuf_.template Get<T>();
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(len * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> pad;
    pad.isPad = true;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = ScalarFromFloat<T>(0.0f);

    // x 平面与 y 平面在 GM 中相隔 B*N 个元素(布局 (2, B, N))
    AscendC::DataCopyPad(xBuf, queryGm[taskBase], params, pad);
    AscendC::DataCopyPad(yBuf, queryGm[planeSize_ + taskBase], params, pad);
    // 随后要用标量 GetValue 读这两块 UB, 只需 MTE2→S 一个方向的同步
    event_t eventMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    AscendC::SetFlag<HardEvent::MTE2_S>(eventMte2ToS);
    AscendC::WaitFlag<HardEvent::MTE2_S>(eventMte2ToS);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::CopyInScan(const GlobalTensor<T>& scanGm, int64_t base, int64_t len)
{
    LocalTensor<T> xBuf = scanXQue_.template AllocTensor<T>();
    LocalTensor<T> yBuf = scanYQue_.template AllocTensor<T>();

    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(len * sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> pad;
    pad.isPad = true;
    pad.leftPadding = 0;
    pad.rightPadding = static_cast<uint8_t>(AlignUp(len, static_cast<int64_t>(BLOCK_SIZE / sizeof(T))) - len);
    pad.paddingValue = ScalarFromFloat<T>(0.0f);

    // x 平面与 y 平面在 GM 中相隔 B*N 个元素(布局 (2, B, N))
    AscendC::DataCopyPad(xBuf, scanGm[base], params, pad);
    AscendC::DataCopyPad(yBuf, scanGm[planeSize_ + base], params, pad);
    scanXQue_.template EnQue<T>(xBuf);
    scanYQue_.template EnQue<T>(yBuf);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::AcquireScan()
{
    scanX_ = scanXQue_.template DeQue<T>();
    scanY_ = scanYQue_.template DeQue<T>();
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::FreeScan()
{
    scanXQue_.FreeTensor(scanX_);
    scanYQue_.FreeTensor(scanY_);
}

// 用已驻留的候选块算一个查询点的整段距离(不动缓冲, 供 tile 内多个查询点复用)
template <typename T>
__aicore__ inline void ChamferDistanceND<T>::CalcDistVecKeep(int64_t len, float x1, float y1)
{
    LocalTensor<float> distBuf = distBuf_.template Get<float>();
    uint32_t fp32Lane = VL_FP32;
    uint16_t repeatTimes = static_cast<uint16_t>((len + fp32Lane - 1) / fp32Lane);
    // fp16/bf16 的 cast 在 VF 内随路做(DIST_UNPACK_B16 + Cast), 不再整段预转、也不需要 PIPE_V
    ChamferDistVF<T>((__ubuf__ float*)distBuf.GetPhyAddr(), (__ubuf__ T*)scanX_.GetPhyAddr(),
                     (__ubuf__ T*)scanY_.GetPhyAddr(), -x1, -y1, static_cast<uint32_t>(len), fp32Lane, repeatTimes);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::ReduceChunk(int64_t len, float& segMin, int32_t& segIdx)
{
    LocalTensor<float> distBuf = distBuf_.template Get<float>();
    LocalTensor<float> redMin = redMinBuf_.template Get<float>();
    LocalTensor<int32_t> redIdx = redIdxBuf_.template Get<int32_t>();
    uint32_t fp32Lane = VL_FP32;
    uint16_t repeatTimes = static_cast<uint16_t>((len + fp32Lane - 1) / fp32Lane);

    MinScanVF((__ubuf__ float*)distBuf.GetPhyAddr(), static_cast<uint32_t>(len), fp32Lane, repeatTimes,
              (__ubuf__ float*)redMin.GetPhyAddr(), (__ubuf__ int32_t*)redIdx.GetPhyAddr());
    // 归约结果由标量读出, 是 S 等 V
    event_t ev1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    AscendC::SetFlag<HardEvent::V_S>(ev1);
    AscendC::WaitFlag<HardEvent::V_S>(ev1);
    const float minVal = redMin.GetValue(0);
    const int32_t nanIdx = redIdx.GetValue(0);

    // 段内有 NaN: torch.min(golden 用的就是它)的语义是 NaN 传播且取**首个** NaN 的下标。
    // 值直接从 distBuf 取回, 不做构造。
    if (nanIdx != IDX_SENTINEL) {
        segIdx = nanIdx;
        segMin = distBuf.GetValue(nanIdx);
        return;
    }

    FirstEqIdxVF((__ubuf__ float*)distBuf.GetPhyAddr(), static_cast<uint32_t>(len), fp32Lane, repeatTimes, minVal,
                 (__ubuf__ int32_t*)redIdx.GetPhyAddr());
    event_t ev2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    AscendC::SetFlag<HardEvent::V_S>(ev2);
    AscendC::WaitFlag<HardEvent::V_S>(ev2);
    segMin = minVal;
    segIdx = redIdx.GetValue(0);
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::FlushOut(const GlobalTensor<T>& distGm, const GlobalTensor<int32_t>& idxGm,
                                                      int64_t taskBase, int64_t count)
{
    LocalTensor<T> outDist = outDistQue_.template DeQue<T>();
    LocalTensor<int32_t> outIdx = outIdxQue_.template DeQue<int32_t>();

    DataCopyExtParams distParams;
    distParams.blockCount = 1;
    distParams.blockLen = static_cast<uint32_t>(count * sizeof(T));
    distParams.srcStride = 0;
    distParams.dstStride = 0;
    AscendC::DataCopyPad(distGm[taskBase], outDist, distParams);

    DataCopyExtParams idxParams = distParams;
    idxParams.blockLen = static_cast<uint32_t>(count * sizeof(int32_t));
    AscendC::DataCopyPad(idxGm[taskBase], outIdx, idxParams);

    outDistQue_.FreeTensor(outDist);
    outIdxQue_.FreeTensor(outIdx);
}

// 同一 batch 内: 逐候选块搬入(只搬一次), 块内服务 [k0, k1) 这些查询点, 更新各自的跨段最小值
template <typename T>
__aicore__ inline void ChamferDistanceND<T>::ScanBatchSegment(
    const GlobalTensor<T>& scanGm, const LocalTensor<T>& queryXBuf, const LocalTensor<T>& queryYBuf,
    const LocalTensor<float>& bestBuf, const LocalTensor<int32_t>& bestIdxBuf, int64_t bIdx, int64_t k0, int64_t k1)
{
    for (int64_t c = 0; c < chunkNum_; ++c) {
        int64_t colOff = c * colsPerChunk_;
        int64_t len = (n_ - colOff) < colsPerChunk_ ? (n_ - colOff) : colsPerChunk_;
        if (len <= 0) {
            // host 以 chunkNum=2 作"小 batch 强制 legacy"的路由标识; n<=VL 时单段即覆盖全 N,
            // 第二段为空, 在此提前退出(正常分片 chunkNum=CeilDiv(n,cols) 时 len 恒 >0, 不触发)
            break;
        }
        CopyInScan(scanGm, bIdx * n_ + colOff, len);
        AcquireScan();
        for (int64_t k = k0; k < k1; ++k) {
            float x1 = ScalarToFloat<T>(queryXBuf.GetValue(k));
            float y1 = ScalarToFloat<T>(queryYBuf.GetValue(k));
            CalcDistVecKeep(len, x1, y1);
            float segMin = DIST_INIT_VALUE;
            int32_t segIdx = 0;
            ReduceChunk(len, segMin, segIdx);
            // 严格小于: 并列时保留更早的段, 与"取最小下标"一致。
            // NaN 具吸收性: 任一候选距离为 NaN 时结果恒为 NaN(与 golden 的 torch.min 一致);
            // 且一旦置成 NaN 就不再被后续段覆盖, 使下标停在**首个** NaN 上。
            // 不加这两个判断时 `NaN < cur` 恒为假, NaN 段会被整段跳过 —— 真机实测:
            // 一半候选为 NaN、一半有限时, NPU 输出 +inf(连有限的那一半也丢了),
            // 而 golden/torch 给 NaN。
            const float cur = bestBuf.GetValue(k);
            const bool curIsNan = (cur != cur); // 自比不等即 NaN, 理由同 ReduceChunk
            const bool segIsNan = (segMin != segMin);
            if (!curIsNan && (segIsNan || segMin < cur)) {
                bestBuf.SetValue(k, segMin);
                bestIdxBuf.SetValue(k, static_cast<int32_t>(colOff) + segIdx);
            }
        }
        FreeScan();
    }
}

template <typename T>
__aicore__ inline void ChamferDistanceND<T>::RunDirectionLegacy(const GlobalTensor<T>& queryGm,
                                                                const GlobalTensor<T>& scanGm,
                                                                const GlobalTensor<T>& distGm,
                                                                const GlobalTensor<int32_t>& idxGm)
{
    LocalTensor<T> queryXBuf = queryXBuf_.template Get<T>();
    LocalTensor<T> queryYBuf = queryYBuf_.template Get<T>();
    int64_t task = startTask_;
    while (task < endTask_) {
        int64_t tileLen = (endTask_ - task) < outTileLen_ ? (endTask_ - task) : outTileLen_;
        CopyInQuery(queryGm, task, tileLen);

        LocalTensor<T> outDist = outDistQue_.template AllocTensor<T>();
        LocalTensor<int32_t> outIdx = outIdxQue_.template AllocTensor<int32_t>();
        // ⚠️ 循环次序: 候选块在外、查询点在内。候选块从 GM 搬一次即服务 tile 内全部查询点,
        // GM 访存量从 O(查询数×候选数) 降到 O(候选数×块数)。反过来写(查询点在外)会让每个
        // 查询点都重搬一遍全部候选 —— 那正是大规模形状上落后竞品的原因。
        LocalTensor<float> bestBuf = bestBuf_.template Get<float>();
        LocalTensor<int32_t> bestIdxBuf = bestIdxBuf_.template Get<int32_t>();
        for (int64_t k = 0; k < tileLen; ++k) {
            bestBuf.SetValue(k, DIST_INIT_VALUE);
            bestIdxBuf.SetValue(k, 0);
        }
        // tile 内的查询点可能跨 batch(taskNum = B*N), 逐 batch 段处理以保证候选集合正确
        int64_t k0 = 0;
        while (k0 < tileLen) {
            int64_t bIdx = (task + k0) / n_;
            int64_t k1 = k0;
            while (k1 < tileLen && (task + k1) / n_ == bIdx) {
                ++k1;
            }
            ScanBatchSegment(scanGm, queryXBuf, queryYBuf, bestBuf, bestIdxBuf, bIdx, k0, k1);
            k0 = k1;
        }
        for (int64_t k = 0; k < tileLen; ++k) {
            outDist.SetValue(k, ScalarFromFloat<T>(bestBuf.GetValue(k)));
            outIdx.SetValue(k, bestIdxBuf.GetValue(k));
        }
        // VECOUT handles vector dependencies. The output buffers above were written by the scalar pipe.
        event_t eventSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        AscendC::SetFlag<HardEvent::S_MTE3>(eventSToMte3);
        AscendC::WaitFlag<HardEvent::S_MTE3>(eventSToMte3);
        outDistQue_.template EnQue<T>(outDist);
        outIdxQue_.template EnQue<int32_t>(outIdx);
        FlushOut(distGm, idxGm, task, tileLen);
        task += tileLen;
    }
}

} // namespace ChamferDistance

#endif // CHAMFER_DISTANCE_ND_H
