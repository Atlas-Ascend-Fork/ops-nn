/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "graph/types.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "op_host/op_const_def_nn.h"
#include "../../../op_host/op_tiling/weight_quant_batch_matmul_v2_checker_for_mmads8s4.h"

namespace {
struct CheckerCase {
    int64_t m = 16;
    int64_t k = 128;
    int64_t n = 64;
};

gert::Shape MakeShape(const std::vector<int64_t>& dims)
{
    gert::Shape shape;
    for (auto dim : dims) {
        shape.AppendDim(dim);
    }
    return shape;
}

ge::graphStatus RunChecker(const CheckerCase& c)
{
    gert::StorageShape xShape;
    xShape.MutableOriginShape() = MakeShape({c.m, c.k});
    xShape.MutableStorageShape() = MakeShape({c.m, c.k});
    gert::StorageShape weightShape;
    weightShape.MutableOriginShape() = MakeShape({c.k, c.n});
    weightShape.MutableStorageShape() = MakeShape({c.k, c.n});
    gert::StorageShape scaleShape;
    scaleShape.MutableOriginShape() = MakeShape({1, c.n});
    scaleShape.MutableStorageShape() = MakeShape({1, c.n});
    gert::StorageShape outputShape;
    outputShape.MutableOriginShape() = MakeShape({c.m, c.n});
    outputShape.MutableStorageShape() = MakeShape({c.m, c.n});

    auto rawTilingData = gert::TilingData::CreateCap(4096);
    EXPECT_NE(rawTilingData, nullptr);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    uint64_t dummyCompileInfo = 0U;

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(7, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &weightShape, &scaleShape, nullptr, nullptr, nullptr, nullptr})
                      .OutputShapes({&outputShape})
                      .CompileInfo(&dummyCompileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"transpose_x", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_weight", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"antiquant_group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
                                  {"inner_precise", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                      .TilingData(rawTilingData.get())
                      .SetOpType("WeightQuantBatchMatmulV2")
                      .Build();
    auto tilingContext = holder.GetContext<gert::TilingContext>();
    EXPECT_NE(tilingContext, nullptr);
    optiling::WeightQuantBatchMatmulV2Checker4MmadS8S4 checker(tilingContext);
    return checker.Check();
}
} // namespace

TEST(WeightQuantBatchMatmulV2Checker4MmadS8S4Test, AcceptsKNOver65535)
{
    CheckerCase c;
    c.k = 65600;
    c.n = 65600;
    EXPECT_EQ(RunChecker(c), ge::GRAPH_SUCCESS);
}

TEST(WeightQuantBatchMatmulV2Checker4MmadS8S4Test, RejectsMDimOverInt32)
{
    CheckerCase c;
    c.m = 2147483648LL;
    EXPECT_EQ(RunChecker(c), ge::GRAPH_FAILED);
}

TEST(WeightQuantBatchMatmulV2Checker4MmadS8S4Test, RejectsKDimOverInt32)
{
    CheckerCase c;
    c.k = 2147483648LL;
    EXPECT_EQ(RunChecker(c), ge::GRAPH_FAILED);
}

TEST(WeightQuantBatchMatmulV2Checker4MmadS8S4Test, RejectsNDimOverInt32)
{
    CheckerCase c;
    c.n = 2147483648LL;
    EXPECT_EQ(RunChecker(c), ge::GRAPH_FAILED);
}
