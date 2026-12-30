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
 * \file test_repeat_interleave_infershape.cpp
 * \brief
 */

#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tensor.h"
#include "op_impl_registry.h"
#include "../../../op_graph/repeat_interleave_proto.h"

namespace {
constexpr int64_t DEFAULT_AXIS = 1000;

class RepeatInterleave : public testing::Test {
protected:
    template <typename T>
    void CheckShape(const gert::Shape& xShape, const gert::Shape& repeatsShape, std::vector<T> values,
                    const gert::Shape& expected, int64_t axis = DEFAULT_AXIS,
                    ge::graphStatus status = ge::GRAPH_SUCCESS)
    {
        const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("RepeatInterleave");
        ASSERT_NE(impl, nullptr);
        ASSERT_NE(impl->infer_shape, nullptr);
        const auto repeatType = sizeof(T) == sizeof(int32_t) ? ge::DT_INT32 : ge::DT_INT64;
        gert::StorageShape xStorage;
        xStorage.MutableOriginShape() = xShape;
        xStorage.MutableStorageShape() = xShape;
        gert::StorageShape repeatsStorage;
        repeatsStorage.MutableOriginShape() = repeatsShape;
        repeatsStorage.MutableStorageShape() = repeatsShape;
        gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
        gert::Tensor x(xStorage, format, gert::TensorPlacement::kOnHost, ge::DT_FLOAT16, nullptr);
        gert::Tensor repeats(repeatsStorage, format, gert::TensorPlacement::kOnHost, repeatType,
                             values.empty() ? nullptr : values.data());

        gert::OpInferShapeContextBuilder builder;
        builder.OpType("RepeatInterleave").OpName("repeat_interleave_shape").IONum(2, 1);
        builder.InputTensors({&x, &repeats}).AppendAttr(axis);
        builder.OutputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(impl->infer_shape(context), status);
        if (status == ge::GRAPH_SUCCESS) {
            ASSERT_NE(context->GetOutputShape(0), nullptr);
            EXPECT_EQ(*context->GetOutputShape(0), expected);
        }
    }
};

TEST_F(RepeatInterleave, RepeatInterleave_infershape_test)
{
    CheckShape<int32_t>({64}, {1}, {}, {-2}, 0);
    CheckShape<int32_t>({2, 3}, {1}, {2}, {4, 3}, 0);
    CheckShape<int64_t>({2, 3}, {3}, {1, 0, 3}, {2, 4}, -1);
    CheckShape<int32_t>({2, 3}, {1}, {2}, {}, 2, ge::GRAPH_FAILED);
    CheckShape<int32_t>({-2}, {1}, {2}, {-2}, 0);
}

TEST_F(RepeatInterleave, DefaultAxisBroadcastsScalarAndSingleton)
{
    CheckShape<int32_t>({2, 3, 4}, {}, {3}, {72});
    CheckShape<int64_t>({2, 3}, {1}, {4}, {24});
    CheckShape<int32_t>({}, {}, {5}, {5});
    CheckShape<int64_t>({2, 3}, {}, {0}, {0});
    CheckShape<int32_t>({2, 3}, {1}, {0}, {0});
}

TEST_F(RepeatInterleave, DefaultAxisSumsVector)
{
    CheckShape<int32_t>({2, 3}, {6}, {1, 0, 4, 2, 0, 1}, {8});
    CheckShape<int64_t>({2, 2}, {4}, {0, 2, 3, 4}, {9});
}

TEST_F(RepeatInterleave, DefaultAxisRejectsInvalidRepeats)
{
    CheckShape<int32_t>({2, 3}, {3}, {2, 2, 2}, {}, DEFAULT_AXIS, ge::GRAPH_FAILED);
    CheckShape<int64_t>({2, 3}, {7}, {}, {}, DEFAULT_AXIS, ge::GRAPH_FAILED);
    CheckShape<int32_t>({2, 3}, {2, 3}, {1, 2, 3, 4, 5, 6}, {}, DEFAULT_AXIS, ge::GRAPH_FAILED);
    CheckShape<int32_t>({2}, {2}, {-1, 1}, {}, DEFAULT_AXIS, ge::GRAPH_FAILED);
    const auto maxLen = std::numeric_limits<int64_t>::max();
    CheckShape<int64_t>({maxLen, 2}, {}, {1}, {}, DEFAULT_AXIS, ge::GRAPH_FAILED);
    CheckShape<int64_t>({2}, {}, {maxLen}, {}, DEFAULT_AXIS, ge::GRAPH_FAILED);
    CheckShape<int64_t>({2}, {2}, {maxLen, 1}, {}, DEFAULT_AXIS, ge::GRAPH_FAILED);
}

TEST_F(RepeatInterleave, DefaultAxisAlwaysHasRankOne)
{
    CheckShape<int32_t>({2, -1, -1}, {}, {3}, {-1});
    CheckShape<int64_t>({-2}, {1}, {2}, {-1});
    CheckShape<int32_t>({2, -1}, {4}, {1, 2, 0, 3}, {6});
    CheckShape<int32_t>({2, 3}, {6}, {}, {-1});
    CheckShape<int64_t>({2, 3}, {-1}, {}, {-1});
    CheckShape<int32_t>({2, 3}, {-2}, {}, {-1});
}
} // namespace
