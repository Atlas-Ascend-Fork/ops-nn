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
 * \file test_matmul_fp32_infershape.cpp
 * \brief MatmulFp32 InferShape UT - y=[M, N] derivation with transpose attrs, K 对齐/bias 形状校验与失败分支，
 *        以及 InferDataType 输出 dtype 验证
 */

#include <gtest/gtest.h>
#include "infershape_case_executor.h"

using TensorDesc = gert::InfershapeContextPara::TensorDescription;
using OpAttr = gert::InfershapeContextPara::OpAttr;

class MatmulFp32Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MatmulFp32Infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MatmulFp32Infershape TearDown" << std::endl; }
};

static gert::InfershapeContextPara MakePara(const gert::StorageShape& x1, const gert::StorageShape& x2,
                                            bool transposeX1, bool transposeX2,
                                            const gert::StorageShape* bias = nullptr)
{
    std::vector<TensorDesc> inputs = {
        TensorDesc(x1, ge::DT_FLOAT, ge::FORMAT_ND),
        TensorDesc(x2, ge::DT_FLOAT, ge::FORMAT_ND),
    };
    if (bias != nullptr) {
        inputs.emplace_back(TensorDesc(*bias, ge::DT_FLOAT, ge::FORMAT_ND));
    }
    std::vector<TensorDesc> outputs = {
        TensorDesc(gert::StorageShape(), ge::DT_FLOAT, ge::FORMAT_ND),
    };
    std::vector<OpAttr> attrs = {
        OpAttr("transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(transposeX1)),
        OpAttr("transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(transposeX2)),
    };
    return gert::InfershapeContextPara("MatmulFp32", inputs, outputs, attrs);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_no_transpose)
{
    auto para = MakePara({{16, 32}, {16, 32}}, {{32, 48}, {32, 48}}, false, false);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_transpose_x1)
{
    auto para = MakePara({{32, 16}, {32, 16}}, {{32, 48}, {32, 48}}, true, false);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_transpose_x2)
{
    auto para = MakePara({{16, 32}, {16, 32}}, {{48, 32}, {48, 32}}, false, true);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_transpose_both)
{
    auto para = MakePara({{32, 16}, {32, 16}}, {{48, 32}, {48, 32}}, true, true);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_x1_rank_lt_2_fail)
{
    auto para = MakePara({{16}, {16}}, {{32, 48}, {32, 48}}, false, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_x2_rank_lt_2_fail)
{
    auto para = MakePara({{16, 32}, {16, 32}}, {{48}, {48}}, false, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_rank3_fail)
{
    // 算子仅支持 2-D（tiling 明确 x1DimNum != 2 拦截）；3 维输入判失败，防 batch 维丢失
    auto para = MakePara({{2, 16, 32}, {2, 16, 32}}, {{32, 48}, {32, 48}}, false, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_k_mismatch_fail)
{
    // x1 [16, 32] K=32；x2 [48, 64] K=48 → K 不一致判失败
    auto para = MakePara({{16, 32}, {16, 32}}, {{48, 64}, {48, 64}}, false, false);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_bias_misaligned_fail)
{
    // bias 提供但形状 {5} ≠ N=48 → 判失败
    gert::StorageShape bias = {5, 5};
    auto para = MakePara({{16, 32}, {16, 32}}, {{32, 48}, {32, 48}}, false, false, &bias);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_infershape_bias_ok)
{
    // bias 1-D [N=48] → 通过，y=[16, 48]
    gert::StorageShape bias = {48, 48};
    auto para = MakePara({{16, 32}, {16, 32}}, {{32, 48}, {32, 48}}, false, false, &bias);
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 48}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatmulFp32Infershape, matmul_fp32_inferdtype_outputs_float)
{
    const auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("MatmulFp32");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    ge::DataType x1Dtype = ge::DT_FLOAT;
    ge::DataType x2Dtype = ge::DT_FLOAT;
    ge::DataType yDtype = ge::DT_FLOAT;
    auto holder = gert::InferDataTypeContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1}, {1})
                      .InputDataTypes({&x1Dtype, &x2Dtype})
                      .OutputDataTypes({&yDtype})
                      .Build();
    auto context = holder.GetContext<gert::InferDataTypeContext>();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}
