/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file confusion_matrix_ladder_def.cpp
 * \brief ConfusionMatrixLadder operator definition
 */

#include "register/op_def_registry.h"

namespace ops {

#define CM_LABEL_DTYPES                                                                                              \
    {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, \
     ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, \
     ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, \
     ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, \
     ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64}

#define CM_PREDICTIONS_DTYPES                                                                                        \
    {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, \
     ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, \
     ge::DT_INT64, ge::DT_INT64, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, \
     ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, \
     ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64}

#define CM_WEIGHTS_DTYPES                                                                                            \
    {ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_FLOAT, ge::DT_FLOAT, \
     ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_FLOAT, \
     ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, \
     ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32, ge::DT_INT64, ge::DT_INT64, \
     ge::DT_INT64, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT}

#define CM_OUTPUT_DTYPES                                                                                             \
    {ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, \
     ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, \
     ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, \
     ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, \
     ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT}

#define CM_ND_FORMATS                                                                          \
    {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, \
     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, \
     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, \
     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, \
     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, \
     ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}

class ConfusionMatrixLadder : public OpDef {
public:
    explicit ConfusionMatrixLadder(const char* name) : OpDef(name)
    {
        this->Input("labels")
            .ParamType(REQUIRED)
            .DataType(CM_LABEL_DTYPES)
            .Format(CM_ND_FORMATS)
            .UnknownShapeFormat(CM_ND_FORMATS)
            .AutoContiguous();
        this->Input("predictions")
            .ParamType(REQUIRED)
            .DataType(CM_PREDICTIONS_DTYPES)
            .Format(CM_ND_FORMATS)
            .UnknownShapeFormat(CM_ND_FORMATS)
            .AutoContiguous();
        this->Input("weights")
            .ParamType(OPTIONAL)
            .DataType(CM_WEIGHTS_DTYPES)
            .Format(CM_ND_FORMATS)
            .UnknownShapeFormat(CM_ND_FORMATS)
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType(CM_OUTPUT_DTYPES)
            .Format(CM_ND_FORMATS)
            .UnknownShapeFormat(CM_ND_FORMATS)
            .InitValue(0)
            .AutoContiguous();
        this->Attr("num_classes").AttrType(OPTIONAL).Int(-1);
        this->Attr("dtype").AttrType(OPTIONAL).String("int32");
        this->AICore().AddConfig("ascend910b");
    }
};
OP_ADD(ConfusionMatrixLadder);

#undef CM_LABEL_DTYPES
#undef CM_PREDICTIONS_DTYPES
#undef CM_WEIGHTS_DTYPES
#undef CM_OUTPUT_DTYPES
#undef CM_ND_FORMATS

} // namespace ops
