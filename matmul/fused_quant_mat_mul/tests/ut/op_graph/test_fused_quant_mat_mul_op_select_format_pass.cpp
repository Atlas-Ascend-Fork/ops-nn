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
 * \file test_fused_quant_mat_mul_op_select_format_pass.cpp
 * \brief FusedQuantMatMul OpSelectFormat dtype and format contract tests.
 */

#include <array>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include "register/op_impl_registry.h"

// listFqmmWeightNZ is selected only when OpCheckContext reports a Const x2, which a UT cannot build, so the
// source file is included to reach both tables (same approach as test_conv2d_v2_op_select_format_pass.cpp).
#include "../../../op_graph/fused_quant_mat_mul_op_graph.cpp"

namespace {

using DtFmtTable = std::vector<std::array<OpCheckHelper::DtFmtSpec, OpCheckHelper::END>>;

constexpr size_t WEIGHT_NZ_ROWS = 16U;
constexpr size_t NON_CONST_WEIGHT_ROWS = 24U;
constexpr size_t TENSOR_COUNT = 12U;

const std::array<std::string, TENSOR_COUNT> tensorKeys = {"input0", "input1", "input2", "input3", "input4",  "input5",
                                                          "input6", "input7", "input8", "input9", "input10", "output0"};
const std::array<std::string, TENSOR_COUNT> tensorNames = {
    "x1", "x2", "bias", "x1_scale", "x2_scale", "y_scale", "x1_offset", "x2_offset", "y_offset", "x2_table", "x3", "y"};

std::vector<std::string> SplitByComma(const std::string& values)
{
    std::vector<std::string> result;
    std::istringstream input(values);
    for (std::string value; std::getline(input, value, ',');) {
        result.push_back(value);
    }
    return result;
}

nlohmann::json RunOpSelectFormat()
{
    ge::AscendString result;
    EXPECT_EQ(optiling::FqmmOpSelectFormat(nullptr, result), ge::GRAPH_SUCCESS);
    const char* text = result.GetString();
    EXPECT_NE(text, nullptr);
    return text == nullptr ? nlohmann::json() : nlohmann::json::parse(text);
}

void ExpectFloat32X3(const DtFmtTable& table)
{
    for (const auto& row : table) {
        ASSERT_GT(row.size(), OpCheckHelper::X3);
        EXPECT_EQ(row[OpCheckHelper::X3].dtype, "float32");
        EXPECT_EQ(row[OpCheckHelper::X3].format, "ND");
    }
}

void ExpectNoDuplicateRows(const DtFmtTable& table)
{
    std::set<std::string> keys;
    for (const auto& row : table) {
        std::string key;
        for (const auto& spec : row) {
            key += spec.dtype + "," + spec.format + "," + spec.unknownshapeFormat + ";";
        }
        EXPECT_TRUE(keys.insert(key).second) << key;
    }
}

TEST(FusedQuantMatMulOpSelectFormat, X3IsFloat32InEveryRowOfBothTables)
{
    ASSERT_EQ(OpCheckHelper::listFqmmWeightNZ.size(), WEIGHT_NZ_ROWS);
    ASSERT_EQ(OpCheckHelper::listFqmm.size(), NON_CONST_WEIGHT_ROWS);
    ExpectFloat32X3(OpCheckHelper::listFqmmWeightNZ);
    ExpectFloat32X3(OpCheckHelper::listFqmm);
}

TEST(FusedQuantMatMulOpSelectFormat, TablesHaveNoDuplicateRows)
{
    ExpectNoDuplicateRows(OpCheckHelper::listFqmmWeightNZ);
    ExpectNoDuplicateRows(OpCheckHelper::listFqmm);
}

TEST(FusedQuantMatMulOpSelectFormat, ConstWeightTableOffersOnlyFractalNzWeights)
{
    for (const auto& row : OpCheckHelper::listFqmmWeightNZ) {
        ASSERT_GT(row.size(), OpCheckHelper::X2);
        EXPECT_EQ(row[OpCheckHelper::X2].format, "FRACTAL_NZ");
        EXPECT_EQ(row[OpCheckHelper::X2].unknownshapeFormat, "FRACTAL_NZ");
    }
}

TEST(FusedQuantMatMulOpSelectFormat, NonConstWeightTableKeepsNdAndFractalNzWeights)
{
    std::set<std::string> formats;
    for (const auto& row : OpCheckHelper::listFqmm) {
        ASSERT_GT(row.size(), OpCheckHelper::X2);
        formats.insert(row[OpCheckHelper::X2].format);
    }
    const std::set<std::string> expected = {"ND", "FRACTAL_NZ"};
    EXPECT_EQ(formats, expected);
}

TEST(FusedQuantMatMulOpSelectFormat, EmitsCompleteAlignedTensorColumns)
{
    const auto json = RunOpSelectFormat();
    ASSERT_EQ(json.size(), TENSOR_COUNT);
    for (size_t i = 0; i < TENSOR_COUNT; ++i) {
        SCOPED_TRACE(tensorKeys[i]);
        ASSERT_TRUE(json.contains(tensorKeys[i]));
        const auto& tensor = json.at(tensorKeys[i]);
        EXPECT_EQ(tensor.at("name"), tensorNames[i]);
        const auto dtypes = SplitByComma(tensor.at("dtype").get<std::string>());
        const auto formats = SplitByComma(tensor.at("format").get<std::string>());
        const auto unknownShapeFormats = SplitByComma(tensor.at("unknownshape_format").get<std::string>());
        EXPECT_EQ(dtypes.size(), NON_CONST_WEIGHT_ROWS);
        EXPECT_EQ(formats.size(), NON_CONST_WEIGHT_ROWS);
        EXPECT_EQ(unknownShapeFormats.size(), NON_CONST_WEIGHT_ROWS);
        EXPECT_EQ(formats, unknownShapeFormats);
    }
}

TEST(FusedQuantMatMulOpSelectFormat, EntryEmitsFloat32X3ForNonConstWeight)
{
    const auto json = RunOpSelectFormat();
    ASSERT_TRUE(json.contains("input10"));
    const auto x3 = SplitByComma(json.at("input10").at("dtype").get<std::string>());
    ASSERT_EQ(x3.size(), NON_CONST_WEIGHT_ROWS);
    const std::set<std::string> expected = {"float32"};
    EXPECT_EQ(std::set<std::string>(x3.begin(), x3.end()), expected);
}
} // namespace
