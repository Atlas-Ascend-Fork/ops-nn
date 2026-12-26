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
 * \file inplace_apply_adagrad_tiling_arch35.h
 * \brief
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_INPLACE_APPLY_ADAGRAD_TILING_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_INPLACE_APPLY_ADAGRAD_TILING_H

#include "op_host/tiling_base.h"
#include "../../op_kernel/inplace_apply_adagrad_struct.h"

using namespace InplaceApplyAdagradTilingData;
namespace optiling {
struct InplaceApplyAdagradCompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

class InplaceApplyAdagradTiling {
public:
    explicit InplaceApplyAdagradTiling(gert::TilingContext* context) : tilingContext_(context) {};

    ge::graphStatus RunTiling();

protected:
    ge::graphStatus SetTilingData();
    bool CheckIsScalar(int32_t inputIdx);
    ge::graphStatus CheckShape();
    ge::graphStatus CheckDtype();
    ge::graphStatus DoUpdateSlotsTiling();
    ge::graphStatus DoNonUpdateSlotsTiling();

private:
    ge::DataType varDtype_ = ge::DT_FLOAT;
    InplaceApplyAdagradTilingDataStruct* tiling_ = nullptr;
    gert::TilingContext* tilingContext_;
    uint64_t schMode = 0;
    uint64_t updateSlots = 0;
};
} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_INPLACE_APPLY_ADAGRAD_TILING_H
