/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "op_impl_registry.h"
#include "../../../op_host/foreach_tiling_class.h"

class ForeachUtilsTilingTest : public testing::Test {};

TEST_F(ForeachUtilsTilingTest, register_common_tiling_functions)
{
    const char* ops[] = {"ForeachAddList", "ForeachMulScalar", "ForeachRoundOffNumber", "ForeachSubScalar"};
    for (const char* op : ops) {
        const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op);
        ASSERT_NE(impl, nullptr) << op;
        EXPECT_NE(impl->tiling, nullptr) << op;
        EXPECT_NE(impl->tiling_parse, nullptr) << op;
    }
}

TEST_F(ForeachUtilsTilingTest, reports_missing_compute_node_info)
{
    gert::TilingContext context{};
    ASSERT_EQ(context.GetComputeNodeInfo(), nullptr);

    optiling::ForeachCommonTiling tiling(&context);
    auto& manager = ErrorManager::GetInstance();
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(tiling.Init(optiling::ZERO_OP_CODE, optiling::ForeachInputType::TYPE_TENSORS,
                          optiling::ForeachReturnType::TYPE_INPLACE),
              ge::GRAPH_FAILED);
    const auto reports = manager.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id.substr(0, 3), "EZ9");
    EXPECT_NE(reports[0].error_message.find("Compute node information is unavailable during tiling"), std::string::npos)
        << reports[0].error_message;
}
