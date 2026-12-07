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
 * \file l2_normalize_grad_tiling.h
 * \brief L2NormalizeGrad arch35 tiling compile info.
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_L2_NORMALIZE_GRAD_TILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_L2_NORMALIZE_GRAD_TILING_H

#include <cstdint>
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/shape_util.h"

// 支持面常量：InferShape 与 tiling 共用同一组数值，不在两处各写一套。
// README：x 支持 1~8 维；dim 数组长度上限（去重后有效轴至多 rank 个，超长必为冗余）。
constexpr int64_t L2_NORMALIZE_GRAD_MIN_RANK = 1;
constexpr int64_t L2_NORMALIZE_GRAD_MAX_RANK = 8;
constexpr size_t L2_NORMALIZE_GRAD_MAX_DIM_ATTR_LEN = 20;

namespace optiling {
namespace l2_normalize_grad {

// dim 属性 -> 轴位掩码：折负 + 逐元素范围校验（报原始值）+ 去重（位掩码天然有序）。
// InferShape 与 tiling 共用同一份规则，避免两处出现分歧。不传 / 传空数组时返回 0 掩码。
template <typename ContextT>
inline ge::graphStatus BuildAxisMask(ContextT* context, const gert::ContinuousVector* dimAttr, int64_t rank,
                                     uint64_t& axisMask)
{
    axisMask = 0UL;
    if (dimAttr == nullptr || dimAttr->GetSize() == 0) {
        return ge::GRAPH_SUCCESS;
    }
    const size_t attrLen = dimAttr->GetSize();
    OP_CHECK_IF(
        attrLen > L2_NORMALIZE_GRAD_MAX_DIM_ATTR_LEN,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "dim", std::to_string(attrLen).c_str(),
            ("the length of dim must not exceed " + std::to_string(L2_NORMALIZE_GRAD_MAX_DIM_ATTR_LEN)).c_str()),
        return ge::GRAPH_FAILED);
    const int64_t* dimData = reinterpret_cast<const int64_t*>(dimAttr->GetData());
    for (size_t i = 0; i < attrLen; i++) {
        const int64_t raw = dimData[i]; // 报错一律用原始值,折算值只用于计算
        OP_CHECK_IF(
            !Ops::Base::CheckAxisBounds(rank, raw),
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context->GetNodeName(), "dim", std::to_string(raw).c_str(),
                ("each element of dim must be within [" + std::to_string(-rank) + ", " + std::to_string(rank - 1) + "]")
                    .c_str()),
            return ge::GRAPH_FAILED);
        axisMask |= (1UL << static_cast<uint64_t>((raw < 0) ? (raw + rank) : raw));
    }
    return ge::GRAPH_SUCCESS;
}

// 去重后的轴集必须填满 [lo, hi]：连续区间判据。
inline bool IsContiguousAxes(uint64_t axisMask, int64_t rank, int64_t* loOut = nullptr, int64_t* hiOut = nullptr)
{
    int64_t lo = -1;
    int64_t hi = -1;
    int64_t cnt = 0;
    for (int64_t i = 0; i < rank; i++) {
        if (((axisMask >> static_cast<uint64_t>(i)) & 1UL) != 0UL) {
            if (lo < 0) {
                lo = i;
            }
            hi = i;
            cnt++;
        }
    }
    if (loOut != nullptr) {
        *loOut = lo;
    }
    if (hiOut != nullptr) {
        *hiOut = hi;
    }
    return hi - lo + 1 == cnt;
}

} // namespace l2_normalize_grad

struct L2NormalizeGradCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_L2_NORMALIZE_GRAD_TILING_H
