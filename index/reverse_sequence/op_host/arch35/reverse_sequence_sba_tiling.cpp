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
 * \file reverse_sequence_sba_tiling.cpp
 * \brief
 */

#include "reverse_sequence_sba_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"
#include "error_util.h"
#include "../op_kernel/arch35/reverse_sequence_struct.h"

using namespace AscendC;
using namespace ge;

namespace optiling {
using namespace ReverseSequence;

static constexpr int64_t DIM_A1 = 0;
static constexpr int64_t DIM_S = 1;
static constexpr int64_t DIM_B = 2;
static constexpr int64_t DIM_A = 3;
static constexpr int64_t SBA_RESERVED_SIZE = 131072; // 128k
static constexpr int64_t TYPE_A1SBA = 9;

bool ReverseSequenceSBATiling::IsCapable()
{
    // 本类 InitializationVars 的左移归一化仅适配 3 元 SBA 布局 [S,B,A],
    // 禁止接手 A1SBA 形态(应由 A1SBATiling 处理), 否则 A1SBATiling 拒绝的
    // A1SBA 形状会以错乱维度(aDim/bDim/sDim 错位)进入 DMA 路径, 导致 kernel 输出错误
    if (inputData_.comBineType == TYPE_A1SBA) {
        return false;
    }
    return ReverseSequenceSBACommonTiling::IsCapable();
}

void ReverseSequenceSBATiling::InitializationVars()
{
    OP_LOGD("ReverseSequenceSBATiling::InitializationVars begin");
    oneBlockNum_ = Ops::Base::GetUbBlockSize(context_) / inputData_.xDtypeSize;
    availableUb_ = ubSize_ / inputData_.xDtypeSize;
    sbaResvervedNum_ = SBA_RESERVED_SIZE / inputData_.xDtypeSize;
    inputData_.inputDim[DIM_A] = inputData_.inputDim[DIM_A - 1];
    inputData_.inputDim[DIM_B] = inputData_.inputDim[DIM_B - 1];
    inputData_.inputDim[DIM_S] = inputData_.inputDim[DIM_S - 1];
    inputData_.inputDim[DIM_A1] = 1;
}

REGISTER_TILING_TEMPLATE("ReverseSequence", ReverseSequenceSBATiling, 8);

} // namespace optiling
