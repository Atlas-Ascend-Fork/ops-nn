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
#include <initializer_list>
#include <vector>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/index_tiling.h"
#include "../../../../op_kernel/arch35/index_tiling_key.h"
#include "../../../../op_graph/experimental_index_proto.h"

namespace Index {
class IndexFastTiling : public testing::Test {
protected:
    void RunTiling(int64_t columns, int64_t rows, uint32_t indexCount, uint64_t expectedKey)
    {
        int64_t mask[] = {1, indexCount == 2 ? 1 : 0};
        gert::Tensor x({{16, columns}, {16, columns}}, format, gert::TensorPlacement::kOnHost, ge::DT_FLOAT, nullptr);
        gert::Tensor sizes({{2}, {2}}, format, gert::TensorPlacement::kOnHost, ge::DT_INT64, mask);
        gert::Tensor strides({{2}, {2}}, format, gert::TensorPlacement::kOnHost, ge::DT_INT64, nullptr);
        gert::Tensor indices({{rows}, {rows}}, format, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr);
        std::vector<gert::Tensor*> inputs = {&x, &sizes, &strides, &indices};
        if (indexCount == 2) {
            inputs.push_back(&indices);
        }
        gert::StorageShape y = indexCount == 2 ? gert::StorageShape{{rows}, {rows}} :
                                                 gert::StorageShape{{rows, columns}, {rows, columns}};
        RunWithInputs(inputs, y, ge::GRAPH_SUCCESS, expectedKey);
    }

    void RunWithInputs(const std::vector<gert::Tensor*>& inputs, gert::StorageShape& y, ge::graphStatus expected,
                       uint64_t expectedKey = 0)
    {
        const uint32_t indexCount = static_cast<uint32_t>(inputs.size() - 3);
        auto impl = gert::OpImplRegistry::GetInstance().GetOpImpl("Index");
        ASSERT_NE(impl, nullptr);
        fe::PlatFormInfos platform;
        platform.Init();
        optiling::IndexCompileInfo compileInfo{};
        auto param = gert::TilingData::CreateCap(4096);
        auto workspace = gert::ContinuousVector::Create<size_t>(1);
        ASSERT_NE(param, nullptr);
        ASSERT_NE(workspace, nullptr);

        auto holder = gert::TilingContextFaker()
                          .SetOpType("Index")
                          .IrInstanceNum({1, 1, 1, indexCount}, {1})
                          .InputTensors(inputs)
                          .OutputShapes({&y})
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(&platform)
                          .TilingData(param.get())
                          .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                          .Build();
        auto context = holder.GetContext<gert::TilingContext>();
        auto info = context->GetPlatformInfo();
        ASSERT_NE(info, nullptr);
        std::map<std::string, std::string> soc;
        std::map<std::string, std::string> spec;
        std::map<std::string, std::string> intrinsics;
        GetPlatFormInfos(R"({"hardware_info":{"CORE_NUM":64,"vector_core_cnt":64,"UB_SIZE":196608}})", soc, spec,
                         intrinsics);
        info->SetPlatformRes("SoCInfo", soc);
        info->SetPlatformRes("AICoreSpec", spec);
        info->SetCoreNumByCoreType("AICore");
        info->SetPlatformRes("version", version);

        ASSERT_EQ(impl->tiling(context), expected);
        if (expected != ge::GRAPH_SUCCESS) {
            return;
        }
        ASSERT_EQ(context->GetTilingKey(), expectedKey);
        blocks = context->GetBlockDim();
        const auto* raw = context->GetRawTilingData();
        if (expectedKey == GET_TPL_TILING_KEY(INDEX_TPL_B32, 0, 1, 0, 1, 0, 0, 0)) {
            ASSERT_EQ(raw->GetDataSize(), sizeof(IndexNonContinuousTilingData));
            const auto* view = reinterpret_cast<const IndexNonContinuousTilingData*>(raw->GetData());
            EXPECT_EQ(view->indexStride1[0], 1);
            EXPECT_EQ(view->indexStride2[0], 2);
        } else if (expectedKey == GET_TPL_TILING_KEY(INDEX_TPL_B32, 0, 0, 0, 1, 0, 0, 1)) {
            ASSERT_EQ(raw->GetDataSize(), sizeof(IndexNoConBroadcastTilingData));
            const auto* view = reinterpret_cast<const IndexNoConBroadcastTilingData*>(raw->GetData());
            EXPECT_EQ(view->indexBcStride[1][0], 0);
            EXPECT_EQ(view->indexBcStride[1][1], 2);
        } else if (raw->GetDataSize() == sizeof(IndexFastTilingData)) {
            data = *reinterpret_cast<const IndexFastTilingData*>(raw->GetData());
        }
    }

    void CheckInvalid(std::initializer_list<int64_t> input, std::initializer_list<int64_t> index,
                      std::initializer_list<int64_t> output, std::vector<int64_t> mask)
    {
        const int64_t length = static_cast<int64_t>(mask.size());
        gert::Tensor x({input, input}, format, gert::kOnHost, ge::DT_FLOAT, nullptr);
        gert::Tensor sizes({{length}, {length}}, format, gert::kOnHost, ge::DT_INT64, mask.data());
        gert::Tensor strides({{2}, {2}}, format, gert::kOnHost, ge::DT_INT64, nullptr);
        gert::Tensor first({{1}, {1}}, format, gert::kOnHost, ge::DT_INT64, nullptr);
        gert::Tensor second({index, index}, format, gert::kOnHost, ge::DT_INT64, nullptr);
        gert::StorageShape y = {output, output};
        RunWithInputs({&x, &sizes, &strides, &first, &second}, y, ge::GRAPH_FAILED);
    }

    void CheckMixedStrides(std::initializer_list<int64_t> firstShape, std::initializer_list<int64_t> output,
                           uint64_t expectedKey)
    {
        int64_t mask[] = {1, 1};
        gert::Tensor x({{2, 2}, {2, 2}}, format, gert::kOnHost, ge::DT_FLOAT, nullptr);
        gert::Tensor sizes({{2}, {2}}, format, gert::kOnHost, ge::DT_INT64, mask);
        gert::Tensor strides({{2}, {2}}, format, gert::kOnHost, ge::DT_INT64, nullptr);
        // The INT32 cast produces an ordinary INT64 tensor. Only the second index retains a view.
        gert::Tensor first({firstShape, firstShape}, format, gert::kOnHost, ge::DT_INT64, nullptr);
        gert::TensorV2 second({{2}, {4}}, format, gert::kOnHost, ge::DT_INT64, nullptr, nullptr, gert::Stride({2}), 0);
        gert::StorageShape y = {output, output};
        RunWithInputs({&x, &sizes, &strides, &first, reinterpret_cast<gert::Tensor*>(&second)}, y, ge::GRAPH_SUCCESS,
                      expectedKey);
    }

    gert::StorageFormat format{ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()};
    std::map<std::string, std::string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    IndexFastTilingData data{};
    uint32_t blocks = 0;
};

TEST_F(IndexFastTiling, Index_AC_tiling_point_gather)
{
    RunTiling(32, 4096, 2, GET_TPL_TILING_KEY(INDEX_TPL_B32, 0, 1, 1, 0, 0, 0, 0));
    EXPECT_EQ(data.mode, kModePointGather);
    EXPECT_EQ(data.width, 32);
    EXPECT_EQ(blocks, 32U);
}

TEST_F(IndexFastTiling, Index_AC_tiling_point_limit_falls_back_to_full_load)
{
    RunTiling(32, 4097, 2, GET_TPL_TILING_KEY(INDEX_TPL_B32, INDEX_FULL_LOAD_2D_MASK_1, 0, 0, 0, 0, 0, 0));
}

TEST_F(IndexFastTiling, Index_AC_tiling_point_full_load_without_950_fast_path)
{
    version = {{"Short_SoC_version", "Ascend910B"}, {"NpuArch", "2201"}};
    RunTiling(32, 4096, 2, GET_TPL_TILING_KEY(INDEX_TPL_B32, INDEX_FULL_LOAD_2D_MASK_1, 0, 0, 0, 0, 0, 0));
}

TEST_F(IndexFastTiling, Index_AC_tiling_split_row_gather)
{
    RunTiling(8192, 4, 1, GET_TPL_TILING_KEY(0, 0, 1, 1, 0, 0, 0, 0));
    EXPECT_EQ(data.mode, kModeRowGather);
    EXPECT_EQ(data.slices, 2U);
    EXPECT_EQ(blocks, 8U);
}

TEST_F(IndexFastTiling, Index_AC_tiling_wide_gather)
{
    RunTiling(262144, 128, 1, GET_TPL_TILING_KEY(0, 0, 1, 1, 0, 0, 1, 0));
    EXPECT_EQ(data.mode, kModeWideGather);
    EXPECT_EQ(data.tilesPerRow, 16);
    EXPECT_EQ(data.rows * data.rowBytes, 128 * 1024 * 1024);
    EXPECT_EQ(blocks, 28U);
}

TEST_F(IndexFastTiling, Index_AC_tiling_batch_gather)
{
    RunTiling(256, 513, 1, GET_TPL_TILING_KEY(0, 0, 1, 1, 0, 0, 1, 0));
    EXPECT_EQ(data.mode, kModeBatchGather);
    EXPECT_EQ(data.rowBytes, 1024);
    EXPECT_EQ(data.tileBytes, 65536U);
    EXPECT_EQ(blocks, 64U);
}

TEST_F(IndexFastTiling, index_unsupported_view_ranks_require_materialization)
{
    int64_t mask[] = {1, 1};
    gert::Tensor x({{2, 2}, {2, 2}}, format, gert::kOnHost, ge::DT_FLOAT, nullptr);
    gert::TensorV2 view({{2, 2}, {2, 2}}, format, gert::kOnHost, ge::DT_FLOAT, nullptr, nullptr, gert::Stride({1, 2}),
                        0);
    gert::Tensor sizes({{2}, {2}}, format, gert::kOnHost, ge::DT_INT64, mask);
    gert::Tensor strides({{2}, {2}}, format, gert::kOnHost, ge::DT_INT64, nullptr);
    for (auto shape : std::vector<gert::StorageShape>{{{}, {}}, {{1, 1, 1, 1, 2}, {1, 1, 1, 1, 2}}}) {
        gert::Tensor index(shape, format, gert::kOnHost, ge::DT_INT64, nullptr);
        RunWithInputs({reinterpret_cast<gert::Tensor*>(&view), &sizes, &strides, &index, &index}, shape,
                      ge::GRAPH_FAILED);
        RunWithInputs({&x, &sizes, &strides, &index, &index}, shape, ge::GRAPH_SUCCESS,
                      GET_TPL_TILING_KEY(INDEX_TPL_B32, 0, 1, 1, 0, 0, 0, 0));
        EXPECT_EQ(data.mode, kModePointGather);
    }
}

TEST_F(IndexFastTiling, index_mixed_strides)
{
    CheckMixedStrides({2}, {2}, GET_TPL_TILING_KEY(INDEX_TPL_B32, 0, 1, 0, 1, 0, 0, 0));
    CheckMixedStrides({2, 1}, {2, 2}, GET_TPL_TILING_KEY(INDEX_TPL_B32, 0, 0, 0, 1, 0, 0, 1));
}

TEST_F(IndexFastTiling, index_rejects_rank_nine_before_dispatch)
{
    const std::initializer_list<int64_t> rankNine = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    CheckInvalid(rankNine, {1}, {1}, {1, 1});
    CheckInvalid({2, 2}, rankNine, {1}, {1, 1});
    CheckInvalid({2, 2}, {1}, rankNine, {1, 1});
    CheckInvalid({2, 2, 3}, {1, 1, 1, 1, 1, 1, 1, 1}, {1}, {1, 1});
}

TEST_F(IndexFastTiling, index_rejects_invalid_masks_before_dispatch)
{
    for (const auto& mask : std::vector<std::vector<int64_t>>{{}, {0, 0}, {1}, {1, 1, 1}, {1, -1, 1}, {1, 1, 0, 0}}) {
        CheckInvalid({2, 2, 3}, {1}, {1, 3}, mask);
    }
    CheckInvalid({2, 2, 3}, {1}, {0, 3}, {1});
}

TEST_F(IndexFastTiling, index_partial_scalar_with_short_mask)
{
    int64_t mask[] = {1, 1};
    gert::Tensor x({{2, 2, 3}, {2, 2, 3}}, format, gert::kOnHost, ge::DT_FLOAT, nullptr);
    gert::Tensor sizes({{2}, {2}}, format, gert::kOnHost, ge::DT_INT64, mask);
    gert::Tensor strides({{1}, {1}}, format, gert::kOnHost, ge::DT_INT64, nullptr);
    gert::Tensor scalar({{}, {}}, format, gert::kOnHost, ge::DT_INT64, nullptr);
    gert::StorageShape y = {{3}, {3}};
    RunWithInputs({&x, &sizes, &strides, &scalar, &scalar}, y, ge::GRAPH_SUCCESS,
                  GET_TPL_TILING_KEY(INDEX_TPL_B32, 0, 0, 0, 0, 0, 0, 0));
}
} // namespace Index
