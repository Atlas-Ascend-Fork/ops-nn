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
 * \file fused_extend_conv2d_def.cpp
 * \brief FusedExtendConv2D operator definition: input, output and attribute registration.
 */

#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_arch_helper.h"
namespace ops {
class FusedExtendConv2D : public OpDef {
public:
    explicit FusedExtendConv2D(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("filter")
            .ParamType(REQUIRED)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("bias")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("x2")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("relu_weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("relu_value")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("scale_deq")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("scale_req")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Input("offset_req")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});
        this->Output("y_req")
            .ParamType(REQUIRED)
            .DataType({ge::DT_MAX})
            .Format({ge::FORMAT_END})
            .UnknownShapeFormat({ge::FORMAT_END});

        this->Attr("strides").AttrType(REQUIRED).ListInt();
        this->Attr("pads").AttrType(OPTIONAL).ListInt({0, 0, 0, 0});
        this->Attr("dilations").AttrType(OPTIONAL).ListInt({1, 1, 1, 1});
        this->Attr("groups").AttrType(OPTIONAL).Int(1);
        this->Attr("data_format").AttrType(OPTIONAL).String("NCHW");
        this->Attr("offset_x").AttrType(OPTIONAL).Int(0);
        this->Attr("round_mode").AttrType(OPTIONAL).String("rint");
        this->Attr("pad_mode").AttrType(OPTIONAL).String("SPECIFIC");
        this->Attr("op_impl_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("dual_output").AttrType(OPTIONAL).Bool(false);
        this->Attr("y_dtype").AttrType(OPTIONAL).Int(-1);
        this->Attr("y_req_dtype").AttrType(OPTIONAL).Int(-1);
        this->Attr("act_type").AttrType(OPTIONAL).String("none");
        this->Attr("fuse_type").AttrType(OPTIONAL).String("none");

        SetAscendConfig5162();
    }

private:
    // Keep the dtype / format lists empty; OpSelectFormat supplies the port dtype and format lists.
    void SetAscendConfig5162()
    {
        OpAICoreConfig config5162("ascend5162");
        config5162.Input("x").ParamType(REQUIRED).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Input("filter").ParamType(REQUIRED).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Input("bias").ParamType(OPTIONAL).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Input("x2").ParamType(OPTIONAL).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Input("relu_weight").ParamType(OPTIONAL).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Input("relu_value").ParamType(OPTIONAL).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Input("scale_deq").ParamType(OPTIONAL).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Input("scale_req").ParamType(OPTIONAL).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Input("offset_req").ParamType(OPTIONAL).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Output("y").ParamType(REQUIRED).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.Output("y_req").ParamType(REQUIRED).DataType({}).Format({}).UnknownShapeFormat({});
        config5162.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "fused_extend_conv2d")
            .ExtendCfgInfo("opInterface.value", "fused_extend_conv2d")
            .ExtendCfgInfo("jitCompile.flag", "false");
        this->AICore().AddConfig("ascend5162", config5162);
    }
};

OP_ADD(FusedExtendConv2D);
} // namespace ops
