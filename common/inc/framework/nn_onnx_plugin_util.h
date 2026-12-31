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
 * \file nn_onnx_plugin_util.h
 * \brief ONNX 插件公共辅助函数。
 */

#ifndef NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H
#define NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "graph/operator.h"
#include "log/log.h"
#include "plugin_util.h"
#include "stub_ops.h"
#include "register/register_error_codes.h"

namespace domi {

// 统一从源算子取节点名。判断取名是否成功只看 GetName 的返回码，不看字符串内容：
// 节点名允许就是字符串 "None"，按字面量比对会把合法节点误判为取名失败。
// 取名失败时返回 FAILED，避免把空名字写进 name 属性、静默生成同名子图节点。
inline Status GetOpNameChecked(const ge::Operator& op, std::string& name)
{
    ge::AscendString op_name;
    if (op.GetName(op_name) != ge::GRAPH_SUCCESS || op_name.GetString() == nullptr) {
        OP_LOGE("OnnxPlugin", "get op name from source operator failed.");
        return FAILED;
    }
    name = op_name.GetString();
    return SUCCESS;
}

// ONNX 节点声明的输入/输出个数在本接口下没有直接等价物：
// ParseParams 阶段 op_src 的输入/输出描述通常尚未挂接（GetInputsSize()/GetOutputsSize() 为 0），
// GE OnnxModelParser 在调用 ParseParamsByOperatorFn 前会将 ONNX NodeProto 的输入/输出名字列表
// 挂载为源 Operator 的 "input"/"output" 字符串列表属性，其长度与原 node->input_size()/output_size() 等价；
// 未挂载该属性时（如框架 UT 构造裸 Operator）回退到描述符计数，0 亦为合法空输入节点计数。
inline int GetOnnxInputCount(const ge::Operator& source)
{
    std::vector<ge::AscendString> names;
    if (source.GetAttr("input", names) == ge::GRAPH_SUCCESS) {
        return static_cast<int>(names.size());
    }
    return static_cast<int>(source.GetInputsSize());
}

inline int GetOnnxOutputCount(const ge::Operator& source)
{
    std::vector<ge::AscendString> names;
    if (source.GetAttr("output", names) == ge::GRAPH_SUCCESS) {
        return static_cast<int>(names.size());
    }
    return static_cast<int>(source.GetOutputsSize());
}

template <typename T>
inline ge::Tensor Vec2Tensor(std::vector<T>& vals, const std::vector<int64_t>& dims, ge::DataType dtype,
                             ge::Format format = ge::FORMAT_ND)
{
    ge::Shape shape(dims);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(vals.data()), vals.size() * sizeof(T));
    return tensor;
}

template <typename T>
inline ge::Tensor CreateScalar(T val, ge::DataType dtype, ge::Format format = ge::FORMAT_ND)
{
    std::vector<int64_t> dims_scalar = {};
    ge::Shape shape(dims_scalar);
    ge::TensorDesc desc(shape, format, dtype);
    ge::Tensor tensor(desc, reinterpret_cast<uint8_t*>(&val), sizeof(T));
    return tensor;
}

inline ge::Operator DequantizeInt8Accumulator(const std::string& name, ge::Operator& input, float scale)
{
    // Use a numeric FP32 scale instead of the product-specific AscendDequant encoding.
    auto fp32 = ge::op::Cast((name + "_cast_fp32").c_str()).set_input_x(input).set_attr_dst_type(ge::DT_FLOAT);
    auto scaleConst = ge::op::Const((name + "_scale").c_str()).set_attr_value(CreateScalar(scale, ge::DT_FLOAT));
    auto scaled = ge::op::Mul((name + "_mul").c_str()).set_input_x1(fp32).set_input_x2(scaleConst);
    return ge::op::Cast(name.c_str()).set_input_x(scaled).set_attr_dst_type(ge::DT_FLOAT16);
}

inline Status ChangeFormatFromOnnx(ge::Operator& op, const int idx, ge::Format format, bool is_input)
{
    if (is_input) {
        ge::TensorDesc org_tensor = op.GetInputDesc(idx);
        org_tensor.SetOriginFormat(format);
        org_tensor.SetFormat(format);
        const auto inputStatus = op.UpdateInputDesc(idx, org_tensor);
        if (inputStatus != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "change input format failed.");
            return FAILED;
        }
    } else {
        ge::TensorDesc org_tensor_y = op.GetOutputDesc(idx);
        org_tensor_y.SetOriginFormat(format);
        org_tensor_y.SetFormat(format);
        const auto outputStatus = op.UpdateOutputDesc(idx, org_tensor_y);
        if (outputStatus != ge::GRAPH_SUCCESS) {
            OP_LOGE(GetOpName(op).c_str(), "change output format failed.");
            return FAILED;
        }
    }
    return SUCCESS;
}

} // namespace domi

#endif // NN_FRAMEWORK_ONNX_PLUGIN_UTIL_H
