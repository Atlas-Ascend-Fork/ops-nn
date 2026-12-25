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
 * \file test_sorted_sparse_segment_mean_grad_tiling.cpp
 * \brief dynamic tiling test of sorted_sparse_segment_mean_grad
 */
#include <iostream>
#include <vector>
#include "securec.h"
#include "log/log.h"
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/sorted_sparse_segment_mean_grad_tiling_base.h"
#include "../../../../op_host/arch35/sorted_sparse_segment_mean_grad_tiling_simt_tiling.h"

using namespace ut_util;
using namespace ge;

class SortedSparseSegmentMeanGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SortedSparseSegmentMeanGradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SortedSparseSegmentMeanGradTiling TearDown" << std::endl; }
};

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}, gert::kFollowing, dtype,
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

static void RunTilingTest(gert::StorageShape xShape, gert::StorageShape sortedIndicesShape,
                          gert::StorageShape preLocationIndicesShape, gert::StorageShape segmentIdsShape,
                          gert::StorageShape outputDim0Shape, gert::StorageShape yShape, ge::DataType xDtype,
                          ge::DataType sortedIndicesDtype, ge::DataType preLocationIndicesDtype,
                          ge::DataType segmentIdsDtype, ge::DataType yDtype, ge::DataType outputDim0Dtype,
                          int32_t outputDim0Value, bool expectSuccess,
                          std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& constTensors,
                          uint64_t ubBytes = 253952, uint64_t* tilingKey = nullptr, uint32_t* blockDim = nullptr,
                          SortedSparseSegmentMeanGradSimtTilingData* tilingData = nullptr)
{
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": )" +
                                 std::to_string(ubBytes) + R"(, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64}
                            })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;

    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::SortedSparseSegmentMeanGradCompileInfo compile_info;
    compile_info.ubSize = ubBytes;
    compile_info.coreNum = 64;

    std::string op_type("SortedSparseSegmentMeanGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    int32_t outputDim0Data[1] = {outputDim0Value};
    SetConstInput(4, outputDim0Dtype, outputDim0Data, 1, constTensors);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes(
                          {&xShape, &sortedIndicesShape, &preLocationIndicesShape, &segmentIdsShape, &outputDim0Shape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, sortedIndicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, preLocationIndicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, segmentIdsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, outputDim0Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(constTensors)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (expectSuccess) {
        EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    } else {
        EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
    }
    if (tilingKey != nullptr) {
        *tilingKey = tiling_context->GetTilingKey();
    }
    if (blockDim != nullptr) {
        *blockDim = tiling_context->GetBlockDim();
    }
    if (tilingData != nullptr) {
        auto* rawTilingData = tiling_context->GetRawTilingData();
        ASSERT_NE(rawTilingData, nullptr);
        ASSERT_GE(rawTilingData->GetDataSize(), sizeof(SortedSparseSegmentMeanGradSimtTilingData));
        ASSERT_EQ(memcpy_s(tilingData, sizeof(SortedSparseSegmentMeanGradSimtTilingData), rawTilingData->GetData(),
                           sizeof(SortedSparseSegmentMeanGradSimtTilingData)),
                  EOK);
    }
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_simt_tiling_float_int32_int32_int32)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, true, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, outter_size_within_step_of_uint32_max_uses_uint64_outter)
{
    const int64_t outterStep = 64 * 2048;
    gert::StorageShape x = {{8, 4}, {8, 4}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{128, 4}, {128, 4}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    uint64_t tilingKey = 0;

    gert::StorageShape indices_fit = {{4294967295 - outterStep}, {4294967295 - outterStep}};
    RunTilingTest(x, indices_fit, indices_fit, indices_fit, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 128, true, constTensors, 253952, &tilingKey);
    EXPECT_EQ(tilingKey, 300U);

    gert::StorageShape indices_overflow = {{4294967295 - outterStep + 1}, {4294967295 - outterStep + 1}};
    RunTilingTest(x, indices_overflow, indices_overflow, indices_overflow, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 128, true, constTensors, 253952, &tilingKey);
    EXPECT_EQ(tilingKey, 301U);
}

TEST_F(SortedSparseSegmentMeanGradTiling, segment_num_within_step_of_int32_max_uses_count_int64_key)
{
    const int64_t countStep = 64 * 2048;
    gert::StorageShape indices = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{128, 4}, {128, 4}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    uint64_t tilingKey = 0;

    gert::StorageShape x_fit = {{2147483647 - countStep, 4}, {2147483647 - countStep, 4}};
    RunTilingTest(x_fit, indices, indices, indices, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 128, true, constTensors, 253952, &tilingKey);
    EXPECT_EQ(tilingKey, 200U);

    gert::StorageShape x_overflow = {{2147483647 - countStep + 1, 4}, {2147483647 - countStep + 1, 4}};
    RunTilingTest(x_overflow, indices, indices, indices, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 128, true, constTensors, 253952, &tilingKey);
    EXPECT_EQ(tilingKey, 210U);
}

TEST_F(SortedSparseSegmentMeanGradTiling, segment_num_over_int32_max_with_int32_segment_ids_uses_count_int64_key)
{
    gert::StorageShape indices = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{128, 4}, {128, 4}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    uint64_t tilingKey = 0;

    gert::StorageShape x = {{2147483648, 4}, {2147483648, 4}};
    RunTilingTest(x, indices, indices, indices, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
                  ge::DT_FLOAT, ge::DT_INT32, 128, true, constTensors, 253952, &tilingKey);
    EXPECT_EQ(tilingKey, 210U);
}

TEST_F(SortedSparseSegmentMeanGradTiling, platform_ub_boundary_reports_internal_error_once)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sortedIndices = {{8}, {8}};
    gert::StorageShape preLocationIndices = {{8}, {8}};
    gert::StorageShape segmentIds = {{8}, {8}};
    gert::StorageShape outputDim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    constexpr uint64_t dcacheBytes = 128 * 1024;
    constexpr uint64_t minimumUbBytes = dcacheBytes + 33280;
    auto& manager = ErrorManager::GetInstance();
    for (const auto ubBytes : {dcacheBytes - 1, minimumUbBytes - 1, minimumUbBytes}) {
        SCOPED_TRACE(ubBytes);
        (void)manager.GetRawErrorMessages();
        std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
        RunTilingTest(x, sortedIndices, preLocationIndices, segmentIds, outputDim0, y, ge::DT_FLOAT, ge::DT_INT32,
                      ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, ubBytes == minimumUbBytes,
                      constTensors, ubBytes);
        const auto errors = manager.GetRawErrorMessages();
        if (ubBytes == minimumUbBytes) {
            EXPECT_TRUE(errors.empty());
        } else {
            ASSERT_EQ(errors.size(), 1U);
            EXPECT_EQ(errors[0].error_id, "EZ9999");
            EXPECT_NE(errors[0].error_message.find(std::to_string(ubBytes) + " bytes"), std::string::npos);
            EXPECT_NE(errors[0].error_message.find(std::to_string(minimumUbBytes) + " bytes"), std::string::npos);
        }
    }
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_simt_tiling_float16_int32_int32_int32)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT16, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT32, 4, true, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_simt_tiling_bf16_int32_int32_int32)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_BF16, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_BF16, ge::DT_INT32, 4, true, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_simt_tiling_float_int64_int32_int64)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT64,
                  ge::DT_INT32, ge::DT_INT64, ge::DT_FLOAT, ge::DT_INT32, 4, true, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_simt_tiling_float_int32_int64_int32)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT64, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, true, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_simt_tiling_failed_unsupported_dtype)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_DOUBLE, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_DOUBLE, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_x_dim0_le_zero)
{
    gert::StorageShape x = {{0, 64}, {0, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_x_shape_size_le_zero)
{
    gert::StorageShape x = {{8, 0}, {8, 0}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 0}, {4, 0}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_y_dtype_mismatch)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT16, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_x_y_dimnum_mismatch)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64, 3}, {4, 64, 3}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_x_y_shape_mismatch)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 32}, {4, 32}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_indices_dimnum_ne_1)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8, 2}, {8, 2}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_indices_shape_size_le_zero)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{0}, {0}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_unsupported_indices_dtype)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_FLOAT,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling,
       sorted_sparse_segment_mean_grad_tiling_failed_indices_segment_ids_shape_size_mismatch)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{10}, {10}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_segment_ids_dimnum_ne_1)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{2, 4}, {2, 4}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_unsupported_segment_ids_dtype)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_output_dim0_shape_size_ne_1)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{2}, {2}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_output_dim0_dtype_ne_int32)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_FLOAT, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling,
       sorted_sparse_segment_mean_grad_tiling_failed_indices_indices_location_shape_size_mismatch)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{10}, {10}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_segment_mean_grad_tiling_failed_indices_location_dimnum_ne_1)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{2, 4}, {2, 4}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

TEST_F(SortedSparseSegmentMeanGradTiling,
       sorted_sparse_segment_mean_grad_tiling_failed_unsupported_indices_location_dtype)
{
    gert::StorageShape x = {{8, 64}, {8, 64}};
    gert::StorageShape sorted_indices = {{8}, {8}};
    gert::StorageShape pre_location_indices = {{8}, {8}};
    gert::StorageShape segment_ids = {{8}, {8}};
    gert::StorageShape output_dim0 = {{1}, {1}};
    gert::StorageShape y = {{4, 64}, {4, 64}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    RunTilingTest(x, sorted_indices, pre_location_indices, segment_ids, output_dim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 4, false, constTensors);
}

// 可配置faker选项：用于构造输入desc/shape缺失、compileInfo缺失等错误分支场景
struct SortedSparseFakerOptions {
    bool setInputDesc[5] = {true, true, true, true, true}; // 各输入desc是否设置
    int64_t nullFromIndex = -1;                            // 从该输入开始(含)置空shape：-1表示不置空
    bool setConstInput = true;                             // 是否设置output_dim0常量输入tensor
};

static void RunSortedSparseNullCase(const SortedSparseFakerOptions& opt, const char* expectedErrorId,
                                    bool nullWorkspace = false, uint32_t coreCount = 64)
{
    gert::StorageShape xShape = {{8, 64}, {8, 64}};
    gert::StorageShape sortedIndicesShape = {{8}, {8}};
    gert::StorageShape preLocationIndicesShape = {{8}, {8}};
    gert::StorageShape segmentIdsShape = {{8}, {8}};
    gert::StorageShape outputDim0Shape = {{1}, {1}};
    gert::StorageShape yShape = {{4, 64}, {4, 64}};
    ge::DataType xDtype = ge::DT_FLOAT;
    ge::DataType sortedIndicesDtype = ge::DT_INT32;
    ge::DataType preLocationIndicesDtype = ge::DT_INT32;
    ge::DataType segmentIdsDtype = ge::DT_INT32;
    ge::DataType yDtype = ge::DT_FLOAT;
    ge::DataType outputDim0Dtype = ge::DT_INT32;
    int32_t outputDim0Value = 4;

    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64}
                            })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    soc_infos["ai_core_cnt"] = std::to_string(coreCount);
    soc_infos["vector_core_cnt"] = std::to_string(coreCount);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::SortedSparseSegmentMeanGradCompileInfo compile_info;

    std::string op_type("SortedSparseSegmentMeanGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    if (opt.setConstInput) {
        int32_t outputDim0Data[1] = {outputDim0Value};
        SetConstInput(4, outputDim0Dtype, outputDim0Data, 1, constTensors);
    }

    gert::StorageShape* shapePtrs[5] = {&xShape, &sortedIndicesShape, &preLocationIndicesShape, &segmentIdsShape,
                                        &outputDim0Shape};
    gert::StorageShape* inputPtrs[5];
    for (int i = 0; i < 5; i++) {
        inputPtrs[i] = (opt.nullFromIndex >= 0 && i >= opt.nullFromIndex) ? nullptr : shapePtrs[i];
    }
    gert::StorageShape* yShapePtr = &yShape;

    gert::TilingContextFaker tilingFaker;
    tilingFaker.SetOpType(op_type)
        .NodeIoNum(5, 1)
        .IrInstanceNum({1, 1, 1, 1, 1})
        .InputShapes({inputPtrs[0], inputPtrs[1], inputPtrs[2], inputPtrs[3], inputPtrs[4]})
        .OutputShapes({yShapePtr})
        .PlatformInfo(reinterpret_cast<char*>(&platform_info))
        .TilingData(param.get())
        .CompileInfo(&compile_info);
    if (!nullWorkspace) {
        tilingFaker.Workspace(ws_size);
    }
    if (opt.setConstInput) {
        tilingFaker.ConstInput(constTensors);
    }
    ge::DataType inputDtypes[5] = {xDtype, sortedIndicesDtype, preLocationIndicesDtype, segmentIdsDtype,
                                   outputDim0Dtype};
    for (int i = 0; i < 5; i++) {
        if (opt.nullFromIndex >= 0 && i >= opt.nullFromIndex) {
            continue;
        }
        tilingFaker.NodeInputTd(i, inputDtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    tilingFaker.NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = tilingFaker.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    (void)ErrorManager::GetInstance().GetRawErrorMessages();

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);

    const auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, expectedErrorId);
    if (coreCount == 0) {
        EXPECT_NE(errors[0].error_message.find("positive platform AIV core count"), std::string::npos);
    }
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_tiling_x_shape_null_failed)
{
    SortedSparseFakerOptions opt;
    opt.nullFromIndex = 0;
    RunSortedSparseNullCase(opt, "EZ0004");
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_tiling_sorted_indices_shape_null_failed)
{
    SortedSparseFakerOptions opt;
    opt.nullFromIndex = 1;
    RunSortedSparseNullCase(opt, "EZ0004");
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_tiling_segment_ids_shape_null_failed)
{
    SortedSparseFakerOptions opt;
    opt.nullFromIndex = 3;
    RunSortedSparseNullCase(opt, "EZ0004");
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_tiling_output_dim0_shape_null_failed)
{
    SortedSparseFakerOptions opt;
    opt.nullFromIndex = 4;
    RunSortedSparseNullCase(opt, "EZ0004");
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_tiling_output_dim0_tensor_null_failed)
{
    SortedSparseFakerOptions opt;
    opt.setConstInput = false;
    RunSortedSparseNullCase(opt, "EZ0004");
}

TEST_F(SortedSparseSegmentMeanGradTiling, sorted_sparse_tiling_workspace_null_failed)
{
    SortedSparseFakerOptions opt;
    RunSortedSparseNullCase(opt, "EZ9999", true);
}

TEST_F(SortedSparseSegmentMeanGradTiling, rejects_zero_platform_core_count)
{
    RunSortedSparseNullCase(SortedSparseFakerOptions{}, "EZ9999", false, 0);
}

TEST_F(SortedSparseSegmentMeanGradTiling, inner_core_split_tiling)
{
    gert::StorageShape x = {{8, 128}, {8, 128}};
    gert::StorageShape sortedIndices = {{8}, {8}};
    gert::StorageShape preLocationIndices = {{8}, {8}};
    gert::StorageShape segmentIds = {{8}, {8}};
    gert::StorageShape outputDim0 = {{1}, {1}};
    gert::StorageShape y = {{1, 128}, {1, 128}};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> constTensors;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    SortedSparseSegmentMeanGradSimtTilingData tilingData{};
    RunTilingTest(x, sortedIndices, preLocationIndices, segmentIds, outputDim0, y, ge::DT_FLOAT, ge::DT_INT32,
                  ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, ge::DT_INT32, 1, true, constTensors, 253952, &tilingKey,
                  &blockDim, &tilingData);
    EXPECT_GT(tilingKey, 0U);
    EXPECT_EQ(blockDim, 64U);
    EXPECT_EQ(tilingData.innerCore, 64);
    EXPECT_EQ(tilingData.perCoreInnerSize, 2);
    EXPECT_EQ(tilingData.resCoreInnerSize, 0);
}

namespace {
class TestableSortedSparseBase : public optiling::SortedSparseSegmentMeanGradBaseTiling {
public:
    using SortedSparseSegmentMeanGradBaseTiling::DoLibApiTiling;
    using SortedSparseSegmentMeanGradBaseTiling::DoOpTiling;
    using SortedSparseSegmentMeanGradBaseTiling::GetTilingKey;
    using SortedSparseSegmentMeanGradBaseTiling::GetWorkspaceSize;
    using SortedSparseSegmentMeanGradBaseTiling::IsCapable;
    using SortedSparseSegmentMeanGradBaseTiling::PostTiling;
    using SortedSparseSegmentMeanGradBaseTiling::SortedSparseSegmentMeanGradBaseTiling;
};
} // namespace

TEST_F(SortedSparseSegmentMeanGradTiling, base_virtual_methods)
{
    TestableSortedSparseBase tiling(nullptr);
    EXPECT_TRUE(tiling.IsCapable());
    EXPECT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.DoLibApiTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.GetTilingKey(), 0U);
    EXPECT_EQ(tiling.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.PostTiling(), ge::GRAPH_SUCCESS);
}
