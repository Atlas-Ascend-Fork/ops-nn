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
 * \file test_mat_mul_acc_fp32_infershape.cpp
 * \brief infershape UT for MatMulAccFp32: acc=[M,N], dtype always fp32.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infer_shape_context_faker.h"
#include "infershape_case_executor.h"

class MatMulAccFp32Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MatMulAccFp32Infershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MatMulAccFp32Infershape TearDown" << std::endl; }
};

TEST_F(MatMulAccFp32Infershape, matmul_acc_fp32_square_test)
{
    gert::InfershapeContextPara para("MatMulAccFp32",
                                     {
                                         {{{512, 512}, {512, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{512, 512}, {512, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {512, 512},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatMulAccFp32Infershape, matmul_acc_fp32_rect_test)
{
    gert::InfershapeContextPara para("MatMulAccFp32",
                                     {
                                         {{{256, 1024}, {256, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{1024, 128}, {1024, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {256, 128},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatMulAccFp32Infershape, matmul_acc_fp32_small_n_test)
{
    gert::InfershapeContextPara para("MatMulAccFp32",
                                     {
                                         {{{1024, 2048}, {1024, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{2048, 128}, {2048, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024, 128},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatMulAccFp32Infershape, matmul_acc_fp32_empty_m_test)
{
    gert::InfershapeContextPara para("MatMulAccFp32",
                                     {
                                         {{{0, 512}, {0, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{512, 256}, {512, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {0, 256},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatMulAccFp32Infershape, matmul_acc_fp32_1x1_test)
{
    gert::InfershapeContextPara para("MatMulAccFp32",
                                     {
                                         {{{1, 16}, {1, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{16, 1}, {16, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 1},
    };
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
