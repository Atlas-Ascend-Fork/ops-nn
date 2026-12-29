/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_TILING_KEY_H
#define FUSED_MULTI_CONV2D_TILING_KEY_H

#include <cstdint>

namespace FusedMultiConv2dTilingKey {

constexpr uint64_t GENERAL = 0;
constexpr uint32_t FIRST_SEGMENTED = 1U << 0;
constexpr uint32_t SECOND_SEGMENTED = 1U << 1;
constexpr uint32_t FIRST_L0C_PP = 1U << 2;
constexpr uint32_t SECOND_L0C_PP = 1U << 3;
// 场景模板位（参考 conv2d_v2 SmallKernel 模板参数拆分）：WEIGHT*_STAGED 表示该层权重
// 环形不全载（wStage≠0，L1 只驻两段环形补装）；未置位即该层全载（resident 整套驻留
// L0B，或 landed 整套落 L1 分段进 L0B）。四个组合覆盖 fm 全载下的权重装载形态；
// fmap 不全载（切列）暂走通用路径。
constexpr uint32_t WEIGHT1_STAGED = 1U << 4;
constexpr uint32_t WEIGHT2_STAGED = 1U << 5;
// 共载路径位：两层均分段、L0B 双槽且段内单块（tilesPerChunk==1）时启用——A+B 统一槽
// 按 MMAD 粒度交替装载（2.2），K 循环内共载分支由编译期折叠。
constexpr uint32_t CO_LOAD = 1U << 6;
// overlap 键位：256 为基址，ring 位选择模板参数（256/768/1280/1792 四键）。
constexpr uint32_t OVERLAP_BASE = 1U << 8;
constexpr uint32_t OVERLAP_W1_RING = 1U << 9;
constexpr uint32_t OVERLAP_W2_RING = 1U << 10;
constexpr uint32_t OVERLAP_MAX = OVERLAP_BASE | OVERLAP_W1_RING | OVERLAP_W2_RING; // 最大合法键
// mid halo 复用键：整宽、stride 全 1、hb=1、Kh2>stride2、权重 landed 或 ring 时启用。
// 用现有 2*midElems 作为一块 CAP=2*midRows 环形缓冲，稳态 band 只重算新增 mid 行。
// ring 权重时复用同样减少 conv1 的 M 块数与权重重放段数（见 kernel 侧复用记账）。
constexpr uint32_t OVERLAP_REUSE = 1U << 11;
constexpr uint32_t OVERLAP_REUSE_KEY = OVERLAP_BASE | OVERLAP_REUSE;
constexpr uint32_t OVERLAP_REUSE_W1_KEY = OVERLAP_REUSE_KEY | OVERLAP_W1_RING;
constexpr uint32_t OVERLAP_REUSE_W2_KEY = OVERLAP_REUSE_KEY | OVERLAP_W2_RING;
constexpr uint32_t OVERLAP_REUSE_W12_KEY = OVERLAP_REUSE_KEY | OVERLAP_W1_RING | OVERLAP_W2_RING;
constexpr uint32_t PROFILE_COUNT = 128;

// 编码整宽专用路径；profileMask 的位选择两层权重分段、L0C 双槽及环形不全载组合。
constexpr uint64_t EncodeProfile(uint32_t profileMask) { return 1U + profileMask; }

// 判断权重是否整套驻留或分段交替搬入；segments 为段数，pingPong 为 L0B 双槽开关。
constexpr bool IsProfileWeightStrategy(int segments, int pingPong)
{
    return (segments == 1 && pingPong == 0) || (segments > 1 && pingPong != 0);
}

// 选择有限的整宽执行路径；geometry 为已确定的分块，切列使用通用路径。ring 权重
// （wStage≠0）自 WEIGHT*_STAGED 起纳入专用模板（fm 全载前提下的四个权重组合）。
template <typename Geometry>
inline uint64_t SelectKey(const Geometry& geometry)
{
    // midBufferCount>=2（band 重叠）且整宽时走独立 overlap 模板（模板假设整宽窗口）；
    // 构造上 midBC>=2 只出自整宽 overlap 搜索，此处再加 nwseg==1 防御知识库异常条目。
    if (geometry.midBufferCount >= 2 && geometry.nwseg == 1) {
        const uint32_t ringMask = (geometry.w1Stage != 0 ? OVERLAP_W1_RING : 0U) |
                                  (geometry.w2Stage != 0 ? OVERLAP_W2_RING : 0U);
        // mid halo 复用：整宽、conv1 stride 任意（stride1>1 时横/纵由 LOAD3D(stride1) 处理）、
        // Kh2>stride2（跨窗恒为 Kh2-stride2>0）。权重 landed 或 ring 均可。
        // hb>1 时按行偏移 mStartBase/mOffset 依赖 fm/mid 行宽自洽：stride1>1 时增量为 mid 行、
        // 与 stride1 无关（fm/mid/输出行宽各按自身 stride 换算），宽条件退化为真；stride1==1 时
        // stride2==1 沿用原保守条件（三层行宽一致），stride2>1 时 conv1 横向 1:1（win==wo1）即可。
        // hb==1 保持原已验证行为不变。
        const bool reuseWidthSafe = (geometry.hb == 1) || (geometry.stride1 > 1) ||
                                    ((geometry.stride2 == 1) ?
                                         (geometry.win == geometry.wo1 && geometry.wo1 == geometry.wo2) :
                                         (geometry.win == geometry.wo1));
        // 滑动窗 advance=stride2*hb。整除时 delta 自然滑动、无重叠 resync；不整除时每个 resync 都需
        // 整窗重算 + drain conv2(t-1)。此类几何仅当 tiling 已把 mid 环撑到 >2 槽（resync 变稀疏）才复用，
        // 否则回 overlap 整窗，避免“省一点 conv1 却暴露 fix”反变慢（如 hb=6/Kh2=3）。
        const bool reuseSlideSafe = (geometry.midRows % (geometry.stride2 * geometry.hb)) == 0;
        const bool reuseRingAdequate = reuseSlideSafe || (geometry.midBufferCount >= 3);
        if (geometry.kh2 > geometry.stride2 && reuseWidthSafe && reuseRingAdequate) {
            return OVERLAP_BASE | ringMask | OVERLAP_REUSE;
        }
        return OVERLAP_BASE | ringMask;
    }
    if (geometry.nwseg != 1 || !IsProfileWeightStrategy(geometry.l0bChunks1, geometry.l0bPP1) ||
        !IsProfileWeightStrategy(geometry.l0bChunks2, geometry.l0bPP2)) {
        return GENERAL;
    }
    const uint32_t coLoad = (geometry.w1Stage == 0 && geometry.w2Stage == 0 && geometry.l0bChunks1 > 1 &&
                             geometry.l0bChunks2 > 1 && geometry.l0bPP1 != 0 && geometry.l0bPP2 != 0 &&
                             geometry.tilesPerChunk1 == 1 && geometry.tilesPerChunk2 == 1) ?
                                CO_LOAD :
                                0U;
    const uint32_t profileMask = (geometry.l0bChunks1 > 1 ? FIRST_SEGMENTED : 0U) |
                                 (geometry.l0bChunks2 > 1 ? SECOND_SEGMENTED : 0U) |
                                 (geometry.l0cStride != 0 ? FIRST_L0C_PP : 0U) |
                                 (geometry.l0cStride2 != 0 ? SECOND_L0C_PP : 0U) |
                                 (geometry.w1Stage != 0 ? WEIGHT1_STAGED : 0U) |
                                 (geometry.w2Stage != 0 ? WEIGHT2_STAGED : 0U) | coLoad;
    return EncodeProfile(profileMask);
}

} // namespace FusedMultiConv2dTilingKey

#endif
