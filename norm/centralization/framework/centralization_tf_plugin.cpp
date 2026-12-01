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
 * \file centralization_tf_plugin.cpp
 * \brief TensorFlow parser registration for Centralization.
 */
#include <cstdint>
#include <vector>

#include "google/protobuf/descriptor.h"
#include "google/protobuf/message.h"
#include "register/register.h"

namespace domi {
namespace {
using google::protobuf::FieldDescriptor;
using google::protobuf::Message;

// Field numbers from TensorFlow's NodeDef.attr, AttrValue.list and ListValue.i protobuf schema.
constexpr int NODE_DEF_ATTR_FIELD = 5;
constexpr int ATTR_VALUE_LIST_FIELD = 1;
constexpr int LIST_VALUE_INT_FIELD = 3;

const Message* FindTfAxes(const Message& node)
{
    const auto* attrs = node.GetDescriptor()->FindFieldByNumber(NODE_DEF_ATTR_FIELD);
    if (attrs == nullptr || !attrs->is_map()) {
        return nullptr;
    }
    const auto* key = attrs->message_type()->map_key();
    const auto* value = attrs->message_type()->map_value();
    const auto* reflection = node.GetReflection();
    for (int i = 0; i < reflection->FieldSize(node, attrs); ++i) {
        const auto& entry = reflection->GetRepeatedMessage(node, attrs, i);
        const auto* entryReflection = entry.GetReflection();
        if (entryReflection->GetString(entry, key) == "axes") {
            return &entryReflection->GetMessage(entry, value);
        }
    }
    return nullptr;
}

Status ParseCentralization(const Message* node, ge::Operator& op)
{
    const auto* axes = node == nullptr ? nullptr : FindTfAxes(*node);
    if (axes == nullptr) {
        return FAILED;
    }
    const auto* list = axes->GetDescriptor()->FindFieldByNumber(ATTR_VALUE_LIST_FIELD);
    if (list == nullptr || !axes->GetReflection()->HasField(*axes, list)) {
        return FAILED;
    }
    const auto& values = axes->GetReflection()->GetMessage(*axes, list);
    std::vector<const FieldDescriptor*> fields;
    values.GetReflection()->ListFields(values, &fields);
    if (fields.empty()) {
        // Generic TF mapping skips empty lists, leaving the GE default of {-1} in place.
        op.SetAttr("axes", std::vector<int64_t>{});
    } else if (fields.size() != 1 || fields.front()->number() != LIST_VALUE_INT_FIELD) {
        return FAILED;
    }
    return AutoMappingFn(node, op);
}
} // namespace

REGISTER_CUSTOM_OP("Centralization")
    .FrameworkType(TENSORFLOW)
    .OriginOpType("Centralization")
    .ParseParamsFn(ParseCentralization)
    .ImplyType(ImplyType::TVM);
} // namespace domi
