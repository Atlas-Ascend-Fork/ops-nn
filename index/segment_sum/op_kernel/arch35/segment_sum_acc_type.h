/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SEGMENT_SUM_ACC_TYPE_H
#define SEGMENT_SUM_ACC_TYPE_H

#include <type_traits>
#include "kernel_operator.h"

// 段内求和的累加类型：float16/bfloat16 输入以 fp32 累加，其余按输入 dtype 精确累加。
// 长段顺序累加若直接用 16 位浮点，中间结果每次舍入到大数吃小数（1.0 + 2^-8 恒为 1.0），
// 与 fp32 累加参考的偏差随段长发散；fp32/int 输入保持原行为不变。
template <typename T>
struct SegmentSumIsHalfLike {
    static constexpr bool value = std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value;
};

template <typename T>
using SegmentSumAccType = typename std::conditional<SegmentSumIsHalfLike<T>::value, float, T>::type;

#endif // SEGMENT_SUM_ACC_TYPE_H
