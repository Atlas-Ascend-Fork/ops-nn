/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Tu Yuanhang <@TuYHAAAAAA>
 * - Su Tonghua <@sutonghua>
 */

#include <initializer_list>
#include "register/op_def_registry.h"

namespace ops {
namespace {
template <typename Config>
void SetTensorTypes(Config& config, std::initializer_list<ge::DataType> inputs,
                    std::initializer_list<ge::DataType> outputs, std::initializer_list<ge::Format> formats)
{
    config.Input("x").ParamType(REQUIRED).DataType(inputs).Format(formats).UnknownShapeFormat(formats).AutoContiguous();
    config.Output("y")
        .ParamType(REQUIRED)
        .DataType(outputs)
        .Format(formats)
        .UnknownShapeFormat(formats)
        .AutoContiguous();
}

void SetCoreFlags(OpAICoreConfig& config)
{
    config.DynamicCompileStaticFlag(true)
        .DynamicFormatFlag(false)
        .DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true)
        .NeedCheckSupportFlag(false)
        .PrecisionReduceFlag(true);
}
} // namespace

class SoftmaxV2 : public OpDef {
public:
    explicit SoftmaxV2(const char* name) : OpDef(name)
    {
        // The public schema includes DOUBLE. Only register executable AI Core pairs below.
        SetTensorTypes(*this, {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_DOUBLE, ge::DT_FLOAT16},
                       {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_DOUBLE, ge::DT_FLOAT},
                       {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        // Keep the first two positions compatible with the aclnnSoftmax launcher.
        this->Attr("axes").AttrType(OPTIONAL).ListInt({-1});
        this->Attr("half_to_float").AttrType(OPTIONAL).Bool(false);
        this->Attr("dim").AttrType(OPTIONAL).Int();

        OpAICoreConfig cfg910b;
        SetTensorTypes(cfg910b, {ge::DT_FLOAT, ge::DT_FLOAT16}, {ge::DT_FLOAT, ge::DT_FLOAT16},
                       {ge::FORMAT_ND, ge::FORMAT_ND});
        SetCoreFlags(cfg910b);
        this->AICore().AddConfig("ascend910b", cfg910b);

        OpAICoreConfig cfg950;
        SetTensorTypes(cfg950, {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16},
                       {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT},
                       {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        SetCoreFlags(cfg950);
        this->AICore().AddConfig("ascend950", cfg950);
    }
};
OP_ADD(SoftmaxV2);
} // namespace ops
