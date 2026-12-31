/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 用例说明：FusedAddRmsNorm（ONNX 侧算子名 NPUFusedAddRmsNorm）onnx 插件 protobuf 解耦迁移的
 * 行为契约。
 *
 * 覆盖对象：experimental/norm/fused_add_rms_norm/framework/npu_fused_add_rms_norm_onnx_plugin.cpp
 * （迁移前函数名 domi::ParseParamsNpuFusedAddRmsNorm，迁移后保持同名，UT 直接调用
 *   domi::ParseParamsNpuFusedAddRmsNorm(const ge::Operator&, ge::Operator&)；
 *   内部辅助 GetOptionalFloatAttr 的逐字语义一并覆盖）。
 *
 * 迁移须保持的语义（逐条对照迁移前源码 ParseParamsNpuFusedAddRmsNorm / GetOptionalFloatAttr）：
 *   - 可选 float 属性 epsilon / scale（仅 type=FLOAT，即 JSON type=1），内置默认值
 *     1e-6F / 1.0F（常量 kDefaultEpsilon / kDefaultScale，非 protobuf 缺省）；
 *   - GetOptionalFloatAttr 只认**第一个**同名属性：
 *       类型不是 FLOAT → break，按缺失处理取默认值，且后面的同名属性同样不再生效；
 *       是 FLOAT → 取该属性值返回（f 支持 JSON 字符串和数字，StrToFloat 解析失败 → FAILED）；
 *   - "属性存在但 f 键缺省"= 值为 0.0（proto3 省略零值，迁移前 attr.f() 同样取到 0.0），
 *     **不得**落回内置默认值 —— 与"属性缺失"是两种不同场景；
 *   - 两个属性相互独立；负值/任意浮点值原样写出，无范围校验；
 *   - 属性缺失 / 无 attribute 键 / attribute 非数组 / 空数组：双默认值，SUCCESS；
 *   - 非法 attribute JSON → FAILED；f 为非法字符串、非数值类型或超出 FP32 表示范围 → FAILED。
 * 覆盖边界说明（UT 不覆盖，迁移落仓时须保留）：
 *   - 迁移前 opSrc == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即 ge::Operator）；
 *   - 本插件不使用 DynamicInputRegister / DynamicOutputRegister。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/npu_fused_add_rms_norm_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// 把一个 JSON 字符串塞进 op_src 的 "attribute" 属性（模拟 GE 传给插件的解耦后形态）
ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 校验 op_dest 上名为 name 的属性存在、C++ 存储类型为 float、数值等于 expect
void ExpectFloatAttr(const ge::Operator& op_dest, const char* name, float expect)
{
    float value = 0.0f;
    ASSERT_EQ(op_dest.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(value, expect);
}
} // namespace

// 正常解析——epsilon/scale 均为 FLOAT 属性时按值写出（f 为字符串承载）
TEST(OnnxNpuFusedAddRmsNormPluginTest, ParseBothAttrs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"epsilon","type":1,"f":"0.25"},{"name":"scale","type":1,"f":"2.5"}]})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 0.25f);
    ExpectFloatAttr(op_dest, "scale", 2.5f);
}

TEST(OnnxNpuFusedAddRmsNormPluginTest, ParseNumericFloatAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"epsilon","type":1,"f":2.5e-1},{"name":"scale","type":1,"f":2}]})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    ASSERT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 0.25f);
    ExpectFloatAttr(op_dest, "scale", 2.0f);
}

// 负值/科学计数法原样写出，无范围校验
TEST(OnnxNpuFusedAddRmsNormPluginTest, ParseNegativeAndScientificValues)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"epsilon","type":1,"f":"-1e-05"},{"name":"scale","type":1,"f":"-2.5"}]})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", -1e-5f);
    ExpectFloatAttr(op_dest, "scale", -2.5f);
}

// 属性缺失（空 attribute 数组）——双内置默认值 1e-6F / 1.0F
TEST(OnnxNpuFusedAddRmsNormPluginTest, UseDefaultsWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
    ExpectFloatAttr(op_dest, "scale", 1.0f);
}

// op_src 上没有 "attribute" 键——同样双默认值
TEST(OnnxNpuFusedAddRmsNormPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
    ExpectFloatAttr(op_dest, "scale", 1.0f);
}

// 属性存在但 f 键缺省（proto3 省略值为 0 的标量）→ 取 0.0，不落回默认值；
// 另一个属性缺失时仍用默认值（两属性相互独立）
TEST(OnnxNpuFusedAddRmsNormPluginTest, MissingFKeyMeansZeroNotDefault)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"epsilon","type":1}]})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 0.0f);
    ExpectFloatAttr(op_dest, "scale", 1.0f);
}

// 第一个同名属性 type 不是 FLOAT → 按缺失处理取默认值，且后面的同名属性不再生效
// （迁移前 GetOptionalFloatAttr 的 break 语义）
TEST(OnnxNpuFusedAddRmsNormPluginTest, TypeMismatchUsesDefaultAndStopsAtFirstMatch)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"epsilon","type":2,"i":9},{"name":"epsilon","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "epsilon", 1e-6f);
}

// 同名属性重复出现时**只有第一个生效**（与其它插件"后者覆盖"的约定不同，逐字对齐
// 迁移前 GetOptionalFloatAttr 的 return/break 语义）
TEST(OnnxNpuFusedAddRmsNormPluginTest, FirstDuplicateWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1,"f":"3.0"},{"name":"scale","type":1,"f":"4.0"}]})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::SUCCESS);
    ExpectFloatAttr(op_dest, "scale", 3.0f);
}

// 非法 attribute JSON → FAILED（迁移后显式新增的失败分支）
TEST(OnnxNpuFusedAddRmsNormPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::FAILED);
}

// f 承载不是合法数值字符串 → StrToFloat 失败 → FAILED
TEST(OnnxNpuFusedAddRmsNormPluginTest, ReturnFailedWhenFStringNotNumeric)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"scale","type":1,"f":"abc"}]})");
    ge::Operator op_dest = CreateOperator("fused_add_rms_norm");

    EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::FAILED);
}

TEST(OnnxNpuFusedAddRmsNormPluginTest, RejectInvalidFloatAttributes)
{
    for (const char* field : {"null", "false", "[]", "{}", "1e100", "1e-100"}) {
        SCOPED_TRACE(field);
        std::string attrs = R"({"attribute":[{"name":"scale","type":1,"f":)";
        ge::Operator op_src = CreateSourceOperator(attrs + field + "}]}");
        ge::Operator op_dest = CreateOperator("fused_add_rms_norm");
        EXPECT_EQ(domi::ParseParamsNpuFusedAddRmsNorm(op_src, op_dest), domi::FAILED);
    }
}
