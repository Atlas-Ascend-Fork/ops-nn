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
#include "any_value.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../../index/op_host/arch35/index_tiling.h"
#include "../../../../../index/op_kernel/arch35/index_tiling_data.h"

namespace {
struct OffsetCase {
    const char* name;
    ge::DataType dtype;
    int64_t selfOffset;
    int64_t valueOffset;
    uint64_t width;
};

class IndexPutV2OffsetTiling : public testing::Test {
protected:
    void Run(const OffsetCase& test, int64_t cols, bool accumulate, bool nonContinuous, const char* arch,
             ge::DataType indexDtype, bool indicesView = false, bool broadcastValues = false)
    {
        optiling::IndexCompileInfo compileInfo{};
        compileInfo.core_num = 64;
        compileInfo.ubSize = 196608;
        fe::PlatFormInfos platform;
        platform.Init();
        std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
        GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":196608,"CORE_NUM":64}})", socInfos, aicoreSpec, intrinsics);
        platform.SetPlatformRes("SoCInfo", socInfos);
        platform.SetPlatformRes("AICoreSpec", aicoreSpec);
        platform.SetCoreNumByCoreType("AICore");
        std::map<std::string, std::string> version = {{"NpuArch", arch}};
        platform.SetPlatformRes("version", version);
        const gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
        // Larger backing storage must not determine iteration counts or strides.
        gert::TensorV2 x({{4, cols}, {8, cols}}, format, gert::kOnHost, test.dtype, nullptr, nullptr,
                         gert::Stride({nonContinuous ? 2 * cols : cols, 1}), test.selfOffset);
        gert::TensorV2 value({{2, cols}, {4, cols}}, format, gert::kOnHost, test.dtype, nullptr, nullptr,
                             gert::Stride({broadcastValues ? 0 : cols, 1}), test.valueOffset);
        int64_t mask[] = {1, 0};
        gert::TensorV2 sizes({{2}, {2}}, format, gert::kOnHost, ge::DT_INT64, mask, nullptr);
        gert::TensorV2 strides({{2}, {2}}, format, gert::kOnHost, ge::DT_INT64, mask, nullptr);
        gert::TensorV2 indices({{2}, {indicesView ? 4 : 2}}, format, gert::kOnHost, indexDtype, nullptr, nullptr,
                               gert::Stride({1}), indicesView ? 1 : 0);
        gert::StorageShape output({4, cols}, {4, cols});
        auto data = gert::TilingData::CreateCap(4096);
        auto wsHolder = gert::ContinuousVector::Create<size_t>(1);
        auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
        auto holder = gert::TilingContextFaker()
                          .SetOpType("IndexPutV2")
                          .IrInstanceNum({1, 1, 1, 1, 1}, {1})
                          .InputTensors({&x, &value, &sizes, &strides, &indices})
                          .OutputShapes({&output})
                          .NodeOutputTd(0, test.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeAttrs({{"accumulate", Ops::NN::AnyValue::CreateFrom<bool>(accumulate)}})
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platform))
                          .TilingData(data.get())
                          .Workspace(ws)
                          .Build();
        auto context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        ASSERT_TRUE(context->InputIsView(0));
        ASSERT_TRUE(context->InputIsView(1));
        ASSERT_EQ(context->GetInputOffset(0), test.selfOffset);
        ASSERT_EQ(context->GetInputOffset(1), test.valueOffset);
        auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("IndexPutV2");
        ASSERT_NE(impl, nullptr);
        auto status = impl->tiling(context);
        if (test.selfOffset < 0 || test.valueOffset < 0) {
            EXPECT_NE(status, ge::GRAPH_SUCCESS);
            return;
        }
        ASSERT_EQ(status, ge::GRAPH_SUCCESS);
        const uint64_t accKey = accumulate ? 524288 : 0;
        if (nonContinuous || broadcastValues) {
            EXPECT_EQ(context->GetTilingKey(), 262144 + accKey);
            auto result = reinterpret_cast<const Index::IndexNonContinuousTilingData*>(
                context->GetRawTilingData()->GetData());
            EXPECT_EQ(result->inputLength, 4 * cols);
            EXPECT_EQ(result->outputLength, 2 * cols);
            return;
        }
        const uint64_t elementBytes = ge::GetSizeByDataType(test.dtype);
        const uint64_t width = accumulate ? elementBytes : test.width;
        const uint64_t factor = width / elementBytes;
        EXPECT_EQ(context->GetTilingKey(), width + accKey);
        auto result = reinterpret_cast<const Index::IndexSimtTilingData*>(context->GetRawTilingData()->GetData());
        EXPECT_EQ(result->inputLength, 4 * cols / factor);
        EXPECT_EQ(result->outputLength, 2 * cols / factor);
        EXPECT_EQ(result->inputShape[0], 4);
        EXPECT_EQ(result->inputShape[1], cols / factor);
        EXPECT_EQ(result->indexSize, 2);
    }
};

class IndexPutV2OffsetAlignment : public IndexPutV2OffsetTiling, public testing::WithParamInterface<OffsetCase> {};

TEST_P(IndexPutV2OffsetAlignment, SimtChecksBothOffsets)
{
    for (auto arch : {"3510", "9201", "9202"}) {
        for (auto indexDtype : {ge::DT_INT32, ge::DT_INT64}) {
            SCOPED_TRACE(arch);
            SCOPED_TRACE(static_cast<int>(indexDtype));
            Run(GetParam(), 8, false, false, arch, indexDtype);
        }
    }
}

TEST_F(IndexPutV2OffsetTiling, AccumulateKeepsOriginalWidth)
{
    for (const auto& test : {OffsetCase{"half", ge::DT_FLOAT16, 1, 2, 2}, OffsetCase{"float", ge::DT_FLOAT, 4, 1, 4}}) {
        SCOPED_TRACE(test.name);
        Run(test, 8, true, false, "3510", ge::DT_INT64);
    }
}

TEST_F(IndexPutV2OffsetTiling, NonContinuousKeepsOriginalShape)
{
    for (bool accumulate : {false, true}) {
        SCOPED_TRACE(accumulate);
        Run({"noncontiguous_view", ge::DT_FLOAT16, 1, 2, 2}, 8, accumulate, true, "3510", ge::DT_INT64);
    }
}

TEST_F(IndexPutV2OffsetTiling, IndicesViewsUseLogicalLength)
{
    for (auto arch : {"3510", "9201", "9202"}) {
        for (auto indexDtype : {ge::DT_INT32, ge::DT_INT64}) {
            SCOPED_TRACE(arch);
            SCOPED_TRACE(static_cast<int>(indexDtype));
            Run({"indices_view", ge::DT_FLOAT16, 0, 0, 16}, 8, false, false, arch, indexDtype, true);
        }
    }
}

TEST_F(IndexPutV2OffsetTiling, BroadcastValuesWithOffsetUseNonContinuousKernel)
{
    for (bool accumulate : {false, true}) {
        SCOPED_TRACE(accumulate);
        Run({"broadcast_values", ge::DT_FLOAT16, 0, 1, 2}, 8, accumulate, false, "3510", ge::DT_INT64, false, true);
    }
}

INSTANTIATE_TEST_SUITE_P(
    Alignment, IndexPutV2OffsetAlignment,
    testing::Values(
        OffsetCase{"zero", ge::DT_FLOAT16, 0, 0, 16}, OffsetCase{"aligned", ge::DT_FLOAT16, 8, 8, 16},
        OffsetCase{"self_eight_bytes", ge::DT_FLOAT16, 4, 8, 8},
        OffsetCase{"value_eight_bytes", ge::DT_FLOAT16, 8, 4, 8},
        OffsetCase{"self_four_bytes", ge::DT_FLOAT16, 2, 8, 4}, OffsetCase{"value_four_bytes", ge::DT_FLOAT16, 8, 2, 4},
        OffsetCase{"self_unaligned", ge::DT_FLOAT16, 1, 0, 2}, OffsetCase{"value_unaligned", ge::DT_FLOAT16, 0, 1, 2},
        OffsetCase{"both_offsets", ge::DT_FLOAT16, 4, 2, 4}, OffsetCase{"byte_no_promotion", ge::DT_UINT8, 1, 0, 1},
        OffsetCase{"byte_two_bytes", ge::DT_UINT8, 2, 0, 2}, OffsetCase{"float_unaligned", ge::DT_FLOAT, 1, 0, 4},
        OffsetCase{"bf16_unaligned", ge::DT_BF16, 0, 1, 2}, OffsetCase{"bool_unaligned", ge::DT_BOOL, 0, 1, 1},
        OffsetCase{"int32_aligned", ge::DT_INT32, 4, 4, 16}, OffsetCase{"int64_unaligned", ge::DT_INT64, 0, 1, 8},
        OffsetCase{"negative_self", ge::DT_FLOAT16, -1, 0, 0}, OffsetCase{"negative_value", ge::DT_FLOAT16, 0, -1, 0}),
    [](const testing::TestParamInfo<OffsetCase>& info) { return info.param.name; });
} // namespace
