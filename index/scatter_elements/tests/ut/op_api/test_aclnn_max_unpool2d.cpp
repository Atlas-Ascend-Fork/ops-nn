/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <gtest/gtest.h>

#include "../../../op_api/aclnn_max_unpool2d.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

TEST(MaxUnpool2dApiTest, rejects_nonpositive_output_size)
{
    const auto self = TensorDesc({1, 1, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    const auto indices = TensorDesc({1, 1, 2, 2}, ACL_INT64, ACL_FORMAT_NCHW);
    const auto outputSize = IntArrayDesc(std::vector<int64_t>{4, -4});
    const auto out = TensorDesc({1, 1, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto ut = OP_API_UT(aclnnMaxUnpool2d, INPUT(self, indices, outputSize), OUTPUT(out));
    auto& manager = ErrorManager::GetInstance();
    manager.GenWorkStreamIdDefault();
    (void)manager.GetRawErrorMessages();

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    const auto reports = manager.GetRawErrorMessages();
    const auto firstOpReport = std::find_if(reports.begin(), reports.end(),
                                            [](const auto& item) { return item.error_id.compare(0, 2, "EZ") == 0; });
    ASSERT_NE(firstOpReport, reports.end());
    EXPECT_EQ(firstOpReport->error_id, "EZ1001");
    EXPECT_NE(firstOpReport->error_message.find("outputSize[1] must be positive, but got -4"), std::string::npos);
}
