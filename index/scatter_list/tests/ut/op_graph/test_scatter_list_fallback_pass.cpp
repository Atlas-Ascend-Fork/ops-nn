/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>

#include <gtest/gtest.h>

#include "base/context_builder/op_kernel_run_context_builder.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../../../op_graph/scatter_list_fallback.cpp"

namespace {

void ExpectSingleFallbackError(gert::OpExecuteContext* context, const char* reason)
{
    auto& manager = ErrorManager::GetInstance();
    (void)manager.GetRawErrorMessages();

    EXPECT_EQ(fallback::ScatterListHostExecuteFunc(context), ge::GRAPH_FAILED);
    const auto reports = manager.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id.substr(0, 3), "EZ9");
    EXPECT_NE(reports[0].error_message.find(reason), std::string::npos) << reports[0].error_message;
}

TEST(ScatterListFallback, ReportsMissingExecutionContext)
{
    ExpectSingleFallbackError(nullptr, "Execution context is unavailable");
}

TEST(ScatterListFallback, ReportsMissingOutputTensor)
{
    gert::Tensor var;
    gert::Tensor indices;
    gert::Tensor updates;
    auto holder = gert::OpKernelContextBuilder()
                      .OpType("ScatterList")
                      .OpName("ScatterList")
                      .IOInstanceNum({1, 1, 1, 0}, {1})
                      .Inputs({&var, &indices, &updates, nullptr})
                      .Build();
    ASSERT_NE(holder.GetContext(), nullptr);

    ExpectSingleFallbackError(reinterpret_cast<gert::OpExecuteContext*>(holder.GetContext()),
                              "Output tensor 0 is unavailable");
}

} // namespace
