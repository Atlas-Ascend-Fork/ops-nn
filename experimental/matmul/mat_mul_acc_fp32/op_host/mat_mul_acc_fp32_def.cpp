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
 * \file mat_mul_acc_fp32_def.cpp
 * \brief mat_mul_acc_fp32 def
 *
 *   acc[M, N] = a[M, K] @ b[K, N]      fp16 in, fp32 accumulator out
 *
 * The distinguishing contract: **inputs are fp16, the output is a first-class
 * fp32 accumulator**. A conventional MatMul keeps the output dtype tied to the
 * input dtype (fp16 in -> fp16 out), forcing any downstream epilogue
 * (activation / dequantise / residual add) to operate on an already-rounded
 * result. Exposing the fp32 accumulator lets the caller chain its epilogue in
 * fp32 and round exactly once.
 */

#include "register/op_def_registry.h"

namespace ops {
class MatMulAccFp32 : public OpDef {
public:
    explicit MatMulAccFp32(const char* name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("acc")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        // A2/A3 are registered by SoC name (ascend910b / ascend910_93), matching batch_mat_mul_v3 & fused_mat_mul.
        // DAV_* arch constants are for the 950/350 generation; do not use DAV_2201 here.
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
    }
};

OP_ADD(MatMulAccFp32);
} // namespace ops
