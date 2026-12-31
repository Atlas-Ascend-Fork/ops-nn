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
 * \file npu_fused_add_rms_norm_onnx_plugin.cpp
 * \brief ONNX plugin for FusedAddRmsNorm.
 */
#include "plugin_util.h"
#include "register/register.h"
#include "graph/operator.h"
#include "nlohmann/json.hpp"

namespace domi {
using json = nlohmann::json;

static constexpr float kDefaultEpsilon = 1e-6F;
static constexpr float kDefaultScale = 1.0F;

// 对应 ONNX AttributeProto::FLOAT
static constexpr int64_t ONNX_ATTRIBUTE_TYPE_FLOAT = 1;

static Status ParseParamsNpuFusedAddRmsNorm(const ge::Operator& op_src, ge::Operator& op_dest)
{
    float epsilon = kDefaultEpsilon;
    float scale = kDefaultScale;

    // epsilon / scale 各自单次遍历，命中首个同名属性后即 return 或 break（类型不符亦 break），
    // 故同名属性重复出现时只有第一个生效；第一个同名属性类型不是 FLOAT 时按属性缺失处理，
    // 且后面的同名属性同样不再生效。
    bool epsilon_found = false;
    bool scale_found = false;

    ge::AscendString attrs_string;
    if (op_src.GetAttr("attribute", attrs_string) == ge::GRAPH_SUCCESS) {
        try {
            const char* attrs_cstr = attrs_string.GetString();
            if (attrs_cstr == nullptr) {
                OP_LOGE(GetOpName(op_dest).c_str(), "attribute string is null.");
                return FAILED;
            }
            json attrs = json::parse(attrs_cstr);
            if (attrs.contains("attribute") && attrs["attribute"].is_array()) {
                for (json& attr : attrs["attribute"]) {
                    if (!attr.is_object()) {
                        continue;
                    }
                    const std::string attr_name = attr.value("name", "");
                    if (attr_name == "epsilon" && !epsilon_found) {
                        epsilon_found = true;
                    } else if (attr_name == "scale" && !scale_found) {
                        scale_found = true;
                    } else {
                        continue;
                    }
                    // 类型不符时按属性缺失处理，保留默认值
                    if (attr.value("type", 0) != ONNX_ATTRIBUTE_TYPE_FLOAT) {
                        continue;
                    }
                    float attr_value = 0.0f;
                    if (!GetOnnxFloatAttr(attr, attr_value)) {
                        OP_LOGE(GetOpName(op_dest).c_str(), "invalid %s value.", attr_name.c_str());
                        return FAILED;
                    }
                    if (attr_name == "epsilon") {
                        epsilon = attr_value;
                    } else {
                        scale = attr_value;
                    }
                }
            }
        } catch (const nlohmann::json::exception& exception) {
            OP_LOGE(GetOpName(op_dest).c_str(), "JSON parse error: %s", exception.what());
            return FAILED;
        } catch (...) {
            OP_LOGE(GetOpName(op_dest).c_str(), "Unexpected exception while parsing ONNX attributes.");
            return FAILED;
        }
    }

    op_dest.SetAttr("epsilon", epsilon);
    op_dest.SetAttr("scale", scale);
    return SUCCESS;
}

// register npu_fused_add_rms_norm op info to GE
REGISTER_CUSTOM_OP("FusedAddRmsNorm")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("npu::1::NPUFusedAddRmsNorm"), ge::AscendString("ai.onnx::11::NPUFusedAddRmsNorm"),
         ge::AscendString("ai.onnx::12::NPUFusedAddRmsNorm"), ge::AscendString("ai.onnx::13::NPUFusedAddRmsNorm"),
         ge::AscendString("ai.onnx::14::NPUFusedAddRmsNorm"), ge::AscendString("ai.onnx::15::NPUFusedAddRmsNorm"),
         ge::AscendString("ai.onnx::16::NPUFusedAddRmsNorm"), ge::AscendString("ai.onnx::17::NPUFusedAddRmsNorm"),
         ge::AscendString("ai.onnx::18::NPUFusedAddRmsNorm")})
    .ParseParamsByOperatorFn(ParseParamsNpuFusedAddRmsNorm)
    .ImplyType(ImplyType::TVM);
} // namespace domi
