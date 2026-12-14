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

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "base/registry/op_impl_space_registry_v2.h"

TEST(IndexCheckInferDataTypeTest, rejects_missing_framework_context)
{
    gert::OpImplSpaceRegistryV2 registry;
    gert::OppSoDesc graphSo({ge::AscendString(INDEX_CHECK_GRAPH_REGISTRY_SO)}, "index_check_graph_ut");
    ASSERT_EQ(registry.AddSoToRegistry(graphSo), ge::GRAPH_SUCCESS);
    const auto* impl = registry.GetOpImpl("IndexCheck");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    auto& manager = ErrorManager::GetInstance();
    (void)manager.GetRawErrorMessages();
    EXPECT_EQ(impl->infer_datatype(nullptr), ge::GRAPH_FAILED);

    const auto reports = manager.GetRawErrorMessages();
    ASSERT_FALSE(reports.empty());
    EXPECT_EQ(reports.front().error_id, "EZ9999");
    EXPECT_NE(reports.front().error_message.find("dtype-inference context is null"), std::string::npos);
}
