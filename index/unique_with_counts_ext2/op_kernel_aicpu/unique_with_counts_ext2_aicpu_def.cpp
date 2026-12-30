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
class UniqueWithCountsExt2 : public OpDef {
public:
    explicit UniqueWithCountsExt2(const char* name) : OpDef(name)
    {
        const std::vector<ge::DataType> types = {
            ge::DT_DOUBLE, ge::DT_FLOAT,  ge::DT_FLOAT16, ge::DT_UINT8, ge::DT_INT8, ge::DT_UINT16, ge::DT_INT16,
            ge::DT_INT32,  ge::DT_UINT32, ge::DT_UINT64,  ge::DT_INT64, ge::DT_BOOL, ge::DT_BF16};
        const std::vector<ge::DataType> indexTypes = {ge::DT_INT32, ge::DT_INT64};
        this->Input("x").ParamType(REQUIRED).DataType(types);
        this->Input("axis").ParamType(REQUIRED).DataType(indexTypes);
        this->Output("y").ParamType(REQUIRED).DataType(types);
        this->Output("idx").ParamType(REQUIRED).DataType(indexTypes);
        this->Output("count").ParamType(REQUIRED).DataType(indexTypes);
        this->Output("inverse_idx").ParamType(REQUIRED).DataType(indexTypes);
        this->Attr("out_idx").AttrType(OPTIONAL).Int(ge::DT_INT64);
        this->Attr("sorted").AttrType(OPTIONAL).Bool(false);
        this->Attr("return_inverse").AttrType(OPTIONAL).Bool(false);
        ApplyNnAicpuDefaultCfg(*this);
        this->AICPU().ExtendCfgInfo(OP_INFO_SUB_TYPE_OF_INFERSHAPE.c_str(), DEFAULT_SUB_TYPE_OF_INFERSHAPE_3.c_str());
    }
};

OP_ADD(UniqueWithCountsExt2);
} // namespace ops
