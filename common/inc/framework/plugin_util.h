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
 * \file plugin_util.h
 * \brief
 */

#ifndef FRAMEWORK_PLUGIN_UTIL_H
#define FRAMEWORK_PLUGIN_UTIL_H

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <set>
#include <string>

#include "log/log.h"
#include "graph/ascend_string.h"
#include "acl/acl_base_rt.h" /* aclrtGetSocName */

namespace domi {

inline bool StrToFloat(const std::string& str, float& value)
{
    if (str.empty()) {
        return false;
    }
    errno = 0;
    char* end_ptr = nullptr;
    const float parsed = std::strtof(str.c_str(), &end_ptr);
    if (end_ptr != str.c_str() + str.size()) {
        return false;
    }
    // 下溢到可表示的非零 FP32 次正规数时标准库也会置 ERANGE，仅拒绝上溢或下溢归零。
    if (errno == ERANGE && (parsed == HUGE_VALF || parsed == -HUGE_VALF || parsed == 0.0F)) {
        return false;
    }
    value = parsed;
    return true;
}

// GE 可能省略值为零的 f 字段。调用方先确认属性名和 FLOAT 类型。
// 保持公共头文件独立于 JSON 实现，其他插件无需引入 JSON 头文件。
template <typename Json>
inline bool GetOnnxFloatAttr(const Json& attr, float& value)
{
    if (!attr.is_object()) {
        return false;
    }
    const auto field = attr.find("f");
    if (field == attr.end()) {
        value = 0.0F;
        return true;
    }
    if (field->is_string()) {
        return StrToFloat(field->template get_ref<const std::string&>(), value);
    }
    // 用 JSON 数字的十进制表示复用 StrToFloat 的溢出和下溢检查。
    return field->is_number() && StrToFloat(field->dump(), value);
}

/*!
 * \brief 还原属性 JSON 中按 protobuf CEscape 序列化的原始字节（\n \r \t \\ \' \" 及三位八进制 \ooo）。
 */
inline std::string UnescapeOnnxString(const std::string& str)
{
    if (str.find('\\') == std::string::npos) {
        return str;
    }
    std::string out;
    out.reserve(str.size());
    for (size_t i = 0U; i < str.size(); ++i) {
        const char ch = str[i];
        if (ch != '\\' || i + 1U >= str.size()) {
            out.push_back(ch);
            continue;
        }
        const char esc = str[++i];
        switch (esc) {
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case '\\':
                out.push_back('\\');
                break;
            case '\'':
                out.push_back('\'');
                break;
            case '"':
                out.push_back('"');
                break;
            default: {
                if (esc >= '0' && esc <= '7') {
                    int value = esc - '0';
                    size_t digits = 1U;
                    while (i + 1U < str.size() && digits < 3U && str[i + 1U] >= '0' && str[i + 1U] <= '7') {
                        value = value * 8 + (str[++i] - '0');
                        ++digits;
                    }
                    out.push_back(static_cast<char>(value & 0xFF));
                } else {
                    out.push_back('\\');
                    out.push_back(esc);
                }
                break;
            }
        }
    }
    return out;
}

template <typename T>
inline std::string GetOpName(const T& op)
{
    ge::AscendString op_ascend_name;
    ge::graphStatus ret = op.GetName(op_ascend_name);
    if (ret != ge::GRAPH_SUCCESS) {
        std::string op_name = "None";
        return op_name;
    }
    return op_ascend_name.GetString();
}

/**
 * 判断是否应将TF算子映射到本仓Inplace实现（按SoC前缀白名单判定，查询失败视为否）
 */
inline bool ShouldUseInplaceOpMapping()
{
    const char* const socName = aclrtGetSocName();
    if (socName == nullptr) { /* 查询失败保守回退 */
        return false;
    }
    const std::string soc(socName);
    const static std::set<std::string> inplaceSocPrefixes = {"Ascend950", "Ascend960"};
    return std::find_if(inplaceSocPrefixes.begin(), inplaceSocPrefixes.end(), [&soc](const auto& prefix) {
               return soc.compare(0, prefix.size(), prefix) == 0;
           }) != inplaceSocPrefixes.end();
}

} // namespace domi

#endif // FRAMEWORK_PLUGIN_UTIL_H
