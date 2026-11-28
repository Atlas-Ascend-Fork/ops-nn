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
 * \file reverse_sequence_a1sba_tiling.cpp
 * \brief
 */

#include "reverse_sequence_a1sba_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "platform/platform_info.h"
#include "error_util.h"
#include "index/reverse_sequence/op_kernel/arch35/reverse_sequence_struct.h"

using namespace AscendC;
using namespace ge;

namespace optiling {
using namespace ReverseSequence;

static constexpr int64_t SBA_RESERVED_SIZE = 131072; // 128k
static constexpr int64_t TYPE_A1SBA = 9;

bool ReverseSequenceA1SBATiling::IsCapable()
{
    // 本类按 4 元 [A1,S,B,A] 布局处理, 仅接 A1SBA 形态;
    // 3 元 SBA 布局 [S,B,A] 交由 SBATiling 左移归一化处理, 避免本类越位读取未填充的 inputDim[DIM_A]
    if (inputData_.comBineType != TYPE_A1SBA) {
        return false;
    }
    return ReverseSequenceSBACommonTiling::IsCapable();
}

void ReverseSequenceA1SBATiling::InitializationVars()
{
    OP_LOGD("ReverseSequenceA1SBATiling::InitializationVars begin");
    oneBlockNum_ = Ops::Base::GetUbBlockSize(context_) / inputData_.xDtypeSize;
    availableUb_ = ubSize_ / inputData_.xDtypeSize;
    sbaResvervedNum_ = SBA_RESERVED_SIZE / inputData_.xDtypeSize;
}

REGISTER_TILING_TEMPLATE("ReverseSequence", ReverseSequenceA1SBATiling, 4);

} // namespace optiling
