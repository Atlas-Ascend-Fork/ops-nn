/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../active_rotated_filter/examples/active_rotated_filter_example.h"
#include "../op_graph/active_rotated_filter_grad_proto.h"

int main()
{
    return aicpu_example::Run([](aicpu_example::GraphExample& graph) {
        auto yGrad = graph.Input<float>("y_grad", {2, 2, 1, 2}, ge::DT_FLOAT, {1, 2, 3, 4, 5, 6, 7, 8});
        auto indices = graph.Input<int64_t>("indices", {1, 1, 2, 2}, ge::DT_INT64, {1, 2, 2, 1});
        auto op = ge::op::ActiveRotatedFilterGrad("active_rotated_filter_grad")
                      .set_input_y_grad(yGrad)
                      .set_input_indices(indices);
        graph.Execute(op,
                      {ge::TensorDesc(ge::Shape(std::vector<int64_t>{1, 2, 1, 1, 2}), ge::FORMAT_ND, ge::DT_FLOAT)});
        graph.Expect<float>(0, {7, 7, 11, 11});
    });
}
