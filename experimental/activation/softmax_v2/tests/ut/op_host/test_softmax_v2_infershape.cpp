/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "infershape_case_executor.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"

class Softmaxv2Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Softmaxv2Infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Softmaxv2Infershape TearDown" << std::endl; }
};

TEST_F(Softmaxv2Infershape, softmaxv2_infershape_test_float)
{
    gert::InfershapeContextPara infershapeContextPara("SoftmaxV2",
                                                      {
                                                          {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {{"dim", Ops::NN::AnyValue::CreateFrom<int64_t>(1)}});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 4, 4, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Softmaxv2Infershape, softmaxv2_infershape_test_float16)
{
    gert::InfershapeContextPara infershapeContextPara("SoftmaxV2",
                                                      {
                                                          {{{8, 256}, {8, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{8, 256}, {8, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 256},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Softmaxv2Infershape, softmaxv2_infershape_axes_rank_one)
{
    gert::InfershapeContextPara params("SoftmaxV2", {{{{137}, {137}}, ge::DT_BF16, ge::FORMAT_ND}},
                                       {{{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}},
                                       {{"axes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({-1})}});
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, {{137}});
}

TEST_F(Softmaxv2Infershape, softmaxv2_infershape_axes_rank_eight)
{
    gert::StorageShape input = {{1, 2, 3, 4, 5, 6, 7, 8}, {1, 2, 3, 4, 5, 6, 7, 8}};
    gert::InfershapeContextPara params("SoftmaxV2", {{input, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                       {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                       {{"axes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({-2})},
                                        {"half_to_float", Ops::NN::AnyValue::CreateFrom<bool>(true)}});
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, {{1, 2, 3, 4, 5, 6, 7, 8}});
}
