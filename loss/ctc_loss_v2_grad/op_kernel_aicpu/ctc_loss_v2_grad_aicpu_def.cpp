/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "../../../common/inc/aicpu/aicpu_op_def.h"

namespace ops {
class CTCLossV2Grad : public OpDef {
public:
    explicit CTCLossV2Grad(const char* name) : OpDef(name)
    {
        this->Input("grad_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Input("log_probs").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Input("targets").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT64});
        this->Input("input_lengths").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT64});
        this->Input("target_lengths").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT64});
        this->Input("neg_log_likelihood").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Input("log_alpha").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_DOUBLE});
        this->Output("grad").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_DOUBLE});

        ApplyNnAicpuDefaultCfg(*this);
    }
};

OP_ADD(CTCLossV2Grad);
} // namespace ops
