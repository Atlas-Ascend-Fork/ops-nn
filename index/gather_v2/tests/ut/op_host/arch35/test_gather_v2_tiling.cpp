/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <fstream>

#include <gtest/gtest.h>

#include "array_ops.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/gather_v2_tiling_arch35.h"
#include "test_cube_util.h"
#include "graph/graph.h"
#include "../../../../op_host/arch35/gather_v2_tiling.h"
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace ge;

class GatherV2TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GatherV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GatherV2Tiling TearDown" << std::endl; }
};

static string to_string(const std::stringstream& tiling_data)
{
    auto data = tiling_data.str();
    string result;
    int64_t tmp = 0;
    for (size_t i = 0; i < data.length(); i += sizeof(int64_t)) {
        memcpy(&tmp, data.c_str() + i, sizeof(tmp));
        result += std::to_string(tmp);
        result += " ";
    }

    return result;
}

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    static int64_t offset = 0;
    gert::Tensor tensor({{data_size}, {data_size}},         // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, // format
                        gert::kFollowing,                   // placement
                        dtype,                              // dt
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    offset += sizeof(T) * data_size;
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

TEST_F(GatherV2TilingTest, gather_v2_simt_tiling_1)
{
    gert::StorageShape params_shape = {{2, 5}, {2, 5}};
    gert::StorageShape indices_shape = {{2, 3}, {2, 3}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{2, 3, 5}, {2, 3, 5}};
    ge::DataType params_dtype = ge::DT_INT32;
    ge::DataType indices_dtype = ge::DT_INT32;

    int64_t axis = 0;
    int64_t batch_dims = 0;

    int64_t deq_data[1] = {0};
    deq_data[0] = axis;
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> axis_tensors;
    SetConstInput(2, DT_INT32, deq_data, 1, axis_tensors);

    string compile_info_string = R"({
 	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
 	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
 	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
 	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
 	                           "CORE_NUM": 64}
 	                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&params_shape, &indices_shape, &axis_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(axis_tensors)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 2000000004);

    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    std::cout << tiling_data_result << std::endl;
}

TEST_F(GatherV2TilingTest, gather_v2_simt_tiling_2)
{
    gert::StorageShape params_shape = {{11, 69}, {11, 69}};
    gert::StorageShape indices_shape = {{5, 3, 16, 7, 3, 1, 7}, {5, 3, 16, 7, 3, 1, 7}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{5, 3, 16, 7, 3, 1, 7, 69}, {5, 3, 16, 7, 3, 1, 7, 69}};
    ge::DataType params_dtype = ge::DT_FLOAT16;
    ge::DataType indices_dtype = ge::DT_INT32;

    int64_t axis = 0;
    int64_t batch_dims = 0;

    int64_t deq_data[1] = {0};
    deq_data[0] = axis;
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> axis_tensors;
    SetConstInput(2, DT_INT32, deq_data, 1, axis_tensors);

    string compile_info_string = R"({
 	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
 	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
 	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
 	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
 	                           "CORE_NUM": 64}
 	                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&params_shape, &indices_shape, &axis_shape})
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(axis_tensors)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 3000); // 新增SIMD模板收编

    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    std::cout << tiling_data_result << std::endl;
}

static void GatherV2ViewSetTilingInputTd(gert::TilingContext* tiling_context, ge::DataType xDtype,
                                         ge::DataType indicesDtype)
{
    auto* compute_node_info = tiling_context->GetComputeNodeInfo();
    ASSERT_NE(compute_node_info, nullptr);
    compute_node_info->MutableInputTdInfo(0)->SetDataType(xDtype);
    compute_node_info->MutableInputTdInfo(0)->SetOriginFormat(ge::FORMAT_ND);
    compute_node_info->MutableInputTdInfo(0)->SetStorageFormat(ge::FORMAT_ND);
    compute_node_info->MutableInputTdInfo(1)->SetDataType(indicesDtype);
    compute_node_info->MutableInputTdInfo(1)->SetOriginFormat(ge::FORMAT_ND);
    compute_node_info->MutableInputTdInfo(1)->SetStorageFormat(ge::FORMAT_ND);
    compute_node_info->MutableInputTdInfo(2)->SetDataType(ge::DT_INT32);
    compute_node_info->MutableInputTdInfo(2)->SetOriginFormat(ge::FORMAT_ND);
    compute_node_info->MutableInputTdInfo(2)->SetStorageFormat(ge::FORMAT_ND);
}

// x为视图输入(offset=4, 偏移字节8对齐8字节位宽), FP16位宽提升到B64
TEST_F(GatherV2TilingTest, gather_v2_simt_tiling_view_offset_aligned)
{
    gert::StorageShape x_view_shape = {{2, 8}, {2, 16}};
    gert::StorageShape indices_shape = {{3}, {3}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{3, 8}, {3, 8}};
    ge::DataType params_dtype = ge::DT_FLOAT16;
    ge::DataType indices_dtype = ge::DT_INT64;

    int64_t axis = 0;
    int64_t batch_dims = 0;
    int32_t axis_data[1] = {0};

    string compile_info_string = R"({
	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
	                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TensorV2 x_tensor(x_view_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, params_dtype, nullptr, nullptr, gert::Stride({16, 1}), 4);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, indices_dtype, nullptr, nullptr);
    gert::TensorV2 axis_tensor(axis_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                               gert::TensorPlacement::kOnHost, ge::DT_INT32, axis_data, nullptr);
    std::vector<gert::TensorV2*> input_tensors = {&x_tensor, &indices_tensor, &axis_tensor};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(input_tensors)
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    GatherV2ViewSetTilingInputTd(tiling_context, params_dtype, indices_dtype);

    EXPECT_TRUE(tiling_context->InputIsView(0));
    EXPECT_EQ(tiling_context->GetInputOffset(0), 4);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // offset字节(4*2=8)可整除8字节位宽, FP16提升到B64
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 2000000008);
}

// x为视图输入(offset=1, 偏移字节2无法整除4/8字节位宽), FP16保持B16不提升
TEST_F(GatherV2TilingTest, gather_v2_simt_tiling_view_offset_unaligned)
{
    gert::StorageShape x_view_shape = {{2, 8}, {2, 16}};
    gert::StorageShape indices_shape = {{3}, {3}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{3, 8}, {3, 8}};
    ge::DataType params_dtype = ge::DT_FLOAT16;
    ge::DataType indices_dtype = ge::DT_INT64;

    int64_t batch_dims = 0;
    int32_t axis_data[1] = {0};

    string compile_info_string = R"({
	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
	                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TensorV2 x_tensor(x_view_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, params_dtype, nullptr, nullptr, gert::Stride({16, 1}), 1);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, indices_dtype, nullptr, nullptr);
    gert::TensorV2 axis_tensor(axis_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                               gert::TensorPlacement::kOnHost, ge::DT_INT32, axis_data, nullptr);
    std::vector<gert::TensorV2*> input_tensors = {&x_tensor, &indices_tensor, &axis_tensor};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(input_tensors)
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    GatherV2ViewSetTilingInputTd(tiling_context, params_dtype, indices_dtype);

    EXPECT_TRUE(tiling_context->InputIsView(0));
    EXPECT_EQ(tiling_context->GetInputOffset(0), 1);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // offset字节(1*2=2)无法整除4/8字节位宽, FP16保持B16不做位宽提升
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 2000000002);
}

// x为视图输入且dtype为INT8(offset=2, 偏移字节2可整除2字节位宽), INT8提升到B16
TEST_F(GatherV2TilingTest, gather_v2_simt_tiling_view_int8_offset)
{
    gert::StorageShape x_view_shape = {{2, 2}, {2, 4}};
    gert::StorageShape indices_shape = {{3}, {3}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{3, 2}, {3, 2}};
    ge::DataType params_dtype = ge::DT_INT8;
    ge::DataType indices_dtype = ge::DT_INT64;

    int64_t batch_dims = 0;
    int32_t axis_data[1] = {0};

    string compile_info_string = R"({
	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
	                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TensorV2 x_tensor(x_view_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, params_dtype, nullptr, nullptr, gert::Stride({4, 1}), 2);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, indices_dtype, nullptr, nullptr);
    gert::TensorV2 axis_tensor(axis_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                               gert::TensorPlacement::kOnHost, ge::DT_INT32, axis_data, nullptr);
    std::vector<gert::TensorV2*> input_tensors = {&x_tensor, &indices_tensor, &axis_tensor};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(input_tensors)
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    GatherV2ViewSetTilingInputTd(tiling_context, params_dtype, indices_dtype);

    EXPECT_TRUE(tiling_context->InputIsView(0));
    EXPECT_EQ(tiling_context->GetInputOffset(0), 2);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // 尾轴字节2只满足B16整除条件, INT8提升到B16
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 2000000002);
}

// 960平台(isAscend96) x为视图输入(offset=8, 偏移字节16可整除16字节位宽), B128分支偏移校验
TEST_F(GatherV2TilingTest, gather_v2_simt_tiling_960dt_view_offset)
{
    gert::StorageShape x_view_shape = {{2, 8}, {2, 16}};
    gert::StorageShape indices_shape = {{3}, {3}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{3, 8}, {3, 8}};
    ge::DataType params_dtype = ge::DT_FLOAT16;
    ge::DataType indices_dtype = ge::DT_INT64;

    int64_t batch_dims = 0;
    int32_t axis_data[1] = {0};

    string compile_info_string = R"({
	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
	                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend960DT"}, {"NpuArch", "9201"}};
    map<string, string> npu_arch = {{"NpuArch", "9201"}};

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TensorV2 x_tensor(x_view_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, params_dtype, nullptr, nullptr, gert::Stride({16, 1}), 8);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, indices_dtype, nullptr, nullptr);
    gert::TensorV2 axis_tensor(axis_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                               gert::TensorPlacement::kOnHost, ge::DT_INT32, axis_data, nullptr);
    std::vector<gert::TensorV2*> input_tensors = {&x_tensor, &indices_tensor, &axis_tensor};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(input_tensors)
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", npu_arch);
    GatherV2ViewSetTilingInputTd(tiling_context, params_dtype, indices_dtype);

    EXPECT_TRUE(tiling_context->InputIsView(0));
    EXPECT_EQ(tiling_context->GetInputOffset(0), 8);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    // offset字节(8*2=16)可整除16字节位宽, B128分支校验通过后提升到B64
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 2000000008);
}

static void CheckEmptyBatchTiling(int64_t batchDims, ge::graphStatus expectedStatus)
{
    gert::StorageShape params_shape = {{0, 4}, {0, 4}};
    gert::StorageShape indices_shape = {{0}, {0}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{0, 4}, {0, 4}};
    ge::DataType params_dtype = ge::DT_FLOAT16;
    ge::DataType indices_dtype = ge::DT_INT32;

    int32_t axis_data[1] = {1};

    string compile_info_string = R"({
	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
	                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TensorV2 x_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, params_dtype, nullptr, nullptr);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, indices_dtype, nullptr, nullptr);
    gert::TensorV2 axis_tensor(axis_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                               gert::TensorPlacement::kOnHost, ge::DT_INT32, axis_data, nullptr);
    std::vector<gert::TensorV2*> input_tensors = {&x_tensor, &indices_tensor, &axis_tensor};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(input_tensors)
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batchDims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    GatherV2ViewSetTilingInputTd(tiling_context, params_dtype, indices_dtype);

    auto& errorManager = ErrorManager::GetInstance();
    (void)errorManager.GetRawErrorMessages();
    EXPECT_EQ(tiling_func(tiling_context), expectedStatus);
    if (expectedStatus == ge::GRAPH_FAILED) {
        const auto reports = errorManager.GetRawErrorMessages();
        ASSERT_EQ(reports.size(), 1U);
        EXPECT_EQ(reports[0].error_id, "EZ0026");
        EXPECT_EQ(reports[0].args_map.at("param_name"), "batch_dims");
        EXPECT_EQ(reports[0].args_map.at("incorrect_value"), "2");
        return;
    }
    // batchSize_为0走gatherSize_=0分支, ySize_=0走空跑tiling, needCoreNum_置1避免除零
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, 3000000000UL);

    auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
    std::cout << tiling_data_result << std::endl;
}

TEST_F(GatherV2TilingTest, gather_v2_empty_batch_tiling) { CheckEmptyBatchTiling(1, ge::GRAPH_SUCCESS); }

TEST_F(GatherV2TilingTest, reports_batch_dims_above_indices_rank) { CheckEmptyBatchTiling(2, ge::GRAPH_FAILED); }

// 按自然对齐计算tiling buffer内字段偏移(scatter UT同款范式), 用于断言SimdTwoDim tiling结果
static size_t SimdTwoDimFieldOffset(const std::vector<optiling::FieldInfo>& fields, const std::string& name)
{
    size_t offset = 0;
    for (const auto& field : fields) {
        const std::string dtype(field.dtype_);
        size_t baseSize = 0;
        if (dtype == "bool" || dtype == "int8_t" || dtype == "uint8_t") {
            baseSize = 1;
        } else if (dtype == "int16_t" || dtype == "uint16_t") {
            baseSize = 2;
        } else if (dtype == "int32_t" || dtype == "uint32_t" || dtype == "float") {
            baseSize = 4;
        } else if (dtype == "int64_t" || dtype == "uint64_t" || dtype == "double") {
            baseSize = 8;
        } else {
            return std::numeric_limits<size_t>::max();
        }
        const size_t alignSize = std::min<size_t>(baseSize, 8);
        offset = (offset + alignSize - 1) / alignSize * alignSize;
        if (name == field.name_) {
            return offset;
        }
        offset += baseSize;
    }
    return std::numeric_limits<size_t>::max();
}

static int64_t ReadSimdTwoDimField(const uint8_t* bytes, size_t offset, size_t size)
{
    int64_t value = 0;
    memcpy(&value, bytes + offset, size);
    return value;
}

// SIMD two-dim列分核场景: 索引数(10)不足分核(blockFactor==0)时按尾轴列方向二次分核。
// x [100, 2048] fp32尾轴8192B按8字节位宽提升后innerSize_=1024, aivNum_=64时
// colCoreNum=64/10=6, normalColCoreInners=ceil(1024/6)=171, 尾列不整除tailColCoreInners=169, needCoreNum=60
TEST_F(GatherV2TilingTest, gather_v2_simd_two_dim_col_split_tiling)
{
    gert::StorageShape params_shape = {{100, 2048}, {100, 2048}};
    gert::StorageShape indices_shape = {{10}, {10}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{10, 2048}, {10, 2048}};
    ge::DataType params_dtype = ge::DT_FLOAT;
    ge::DataType indices_dtype = ge::DT_INT32;

    int64_t batch_dims = 0;
    int32_t axis_data[1] = {0};

    string compile_info_string = R"({
	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
	                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TensorV2 x_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, params_dtype, nullptr, nullptr);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, indices_dtype, nullptr, nullptr);
    gert::TensorV2 axis_tensor(axis_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                               gert::TensorPlacement::kOnHost, ge::DT_INT32, axis_data, nullptr);
    std::vector<gert::TensorV2*> input_tensors = {&x_tensor, &indices_tensor, &axis_tensor};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(input_tensors)
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    GatherV2ViewSetTilingInputTd(tiling_context, params_dtype, indices_dtype);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling_context->GetTilingKey(), 1000000299UL);

    auto* raw_tiling = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling, nullptr);
    optiling::GatherV2TilingDataSimdTwoDim tilingDef;
    const auto fields = tilingDef.GetFieldInfo();
    const auto* tiling_bytes = static_cast<const uint8_t*>(raw_tiling->GetData());
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "gatherSize"), sizeof(int64_t)), 10);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "innerSize"), sizeof(int64_t)), 1024);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "blockFactor"), sizeof(int64_t)), 0);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "tailBlockFactor"), sizeof(int64_t)), 10);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "colCoreNum"), sizeof(int16_t)), 6);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "normalColCoreInners"), sizeof(int64_t)),
              171);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "tailColCoreInners"), sizeof(int64_t)),
              169);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "needCoreNum"), sizeof(int16_t)), 60);
}

// SIMD two-dim行足够场景: 索引数(200)足够分核(blockFactor=200/64=3>0), 不做列方向二次分核,
// colCoreNum=1, 列片保持整行(normalColCoreInners=tailColCoreInners=innerSize_=1024), needCoreNum=64
TEST_F(GatherV2TilingTest, gather_v2_simd_two_dim_rows_enough_tiling)
{
    gert::StorageShape params_shape = {{100, 2048}, {100, 2048}};
    gert::StorageShape indices_shape = {{200}, {200}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{200, 2048}, {200, 2048}};
    ge::DataType params_dtype = ge::DT_FLOAT;
    ge::DataType indices_dtype = ge::DT_INT32;

    int64_t batch_dims = 0;
    int32_t axis_data[1] = {0};

    string compile_info_string = R"({
	         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
	                           "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
	                           "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
	                           "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
	                           "CORE_NUM": 64}
                           })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TensorV2 x_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, params_dtype, nullptr, nullptr);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, indices_dtype, nullptr, nullptr);
    gert::TensorV2 axis_tensor(axis_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                               gert::TensorPlacement::kOnHost, ge::DT_INT32, axis_data, nullptr);
    std::vector<gert::TensorV2*> input_tensors = {&x_tensor, &indices_tensor, &axis_tensor};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(input_tensors)
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    GatherV2ViewSetTilingInputTd(tiling_context, params_dtype, indices_dtype);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling_context->GetTilingKey(), 1000000299UL);

    auto* raw_tiling = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling, nullptr);
    optiling::GatherV2TilingDataSimdTwoDim tilingDef;
    const auto fields = tilingDef.GetFieldInfo();
    const auto* tiling_bytes = static_cast<const uint8_t*>(raw_tiling->GetData());
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "gatherSize"), sizeof(int64_t)), 200);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "innerSize"), sizeof(int64_t)), 1024);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "blockFactor"), sizeof(int64_t)), 3);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "tailBlockFactor"), sizeof(int64_t)), 8);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "colCoreNum"), sizeof(int16_t)), 1);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "normalColCoreInners"), sizeof(int64_t)),
              1024);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "tailColCoreInners"), sizeof(int64_t)),
              1024);
    EXPECT_EQ(ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "needCoreNum"), sizeof(int16_t)), 64);
}

// LastGather 路径尾核裁减回归：x int64 {128}、indices {N}、axis=0 走 LastGather（tilingKey=1100000008）。
// 核数 aivNum 由平台 CORE_NUM 决定：初分 coreInCols=min(ceil(N/minCols), aivNum)、gFactor=ceil(N/coreInCols)，
// 修复后须重算 coreInCols=ceil(N/gFactor)；修复前不重算，末核有效列数 = N - (coreInCols-1)*gFactor 可能 <= 0，
// 内核保护直接 return 丢数据。
static void CheckLastGatherTailCoreTiling(int64_t gatherSize, int16_t expectCoreInCols, int16_t expectNeedCoreNum,
                                          int64_t expectGFactor, int64_t expectTailCols, int64_t aivNum)
{
    gert::StorageShape params_shape = {{128}, {128}};
    gert::StorageShape indices_shape = {{gatherSize}, {gatherSize}};
    gert::StorageShape axis_shape = {{1}, {1}};
    gert::StorageShape y_shape = {{gatherSize}, {gatherSize}};
    ge::DataType params_dtype = ge::DT_INT64;
    ge::DataType indices_dtype = ge::DT_INT32;

    int64_t batch_dims = 0;
    int32_t axis_data[1] = {0};

    std::string compile_info_string =
        R"json({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
            "CORE_NUM": )json" +
        std::to_string(aivNum) + "}}";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::GatherV2CompileInfo compile_info;

    std::string op_type("GatherV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    gert::TensorV2 x_tensor(params_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                            gert::TensorPlacement::kOnHost, params_dtype, nullptr, nullptr);
    gert::TensorV2 indices_tensor(indices_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                                  gert::TensorPlacement::kOnHost, indices_dtype, nullptr, nullptr);
    gert::TensorV2 axis_tensor(axis_shape, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()},
                               gert::TensorPlacement::kOnHost, ge::DT_INT32, axis_data, nullptr);
    std::vector<gert::TensorV2*> input_tensors = {&x_tensor, &indices_tensor, &axis_tensor};
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputTensors(input_tensors)
                      .OutputShapes({&y_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indices_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"batch_dims", Ops::NN::AnyValue::CreateFrom<int64_t>(batch_dims)},
                                  {"negative_index_support", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    GatherV2ViewSetTilingInputTd(tiling_context, params_dtype, indices_dtype);

    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling_context->GetTilingKey(), 1100000008UL);

    auto* raw_tiling = tiling_context->GetRawTilingData();
    ASSERT_NE(raw_tiling, nullptr);
    optiling::GatherV2LastTilingData tilingDef;
    const auto fields = tilingDef.GetFieldInfo();
    const auto* tiling_bytes = static_cast<const uint8_t*>(raw_tiling->GetData());
    const int16_t coreInCols = static_cast<int16_t>(
        ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "coreInCols"), sizeof(int16_t)));
    const int16_t needCoreNum = static_cast<int16_t>(
        ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "needCoreNum"), sizeof(int16_t)));
    const int64_t gFactor = ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "gFactor"),
                                                sizeof(int64_t));
    const int64_t gatherSizeInTiling = ReadSimdTwoDimField(tiling_bytes, SimdTwoDimFieldOffset(fields, "gatherSize"),
                                                           sizeof(int64_t));
    EXPECT_EQ(gatherSizeInTiling, gatherSize);
    EXPECT_EQ(coreInCols, expectCoreInCols);
    // 本场景 outerSize_=1，needCoreNum 等于 coreInCols，但两者语义独立，单独给出期望值
    EXPECT_EQ(needCoreNum, expectNeedCoreNum);
    EXPECT_EQ(gFactor, expectGFactor);
    EXPECT_EQ(tiling_context->GetBlockDim(), static_cast<uint32_t>(expectNeedCoreNum));
    // GatherV2LastTilingData 无尾核列数字段，只能按内核 gather_v2_simd_last_gather.h 的公式反推：
    // curGatherFactor_ = gatherSize - (coreInCols - 1) * gFactor，<= 0 时内核直接 return。
    const int64_t tailCoreCols = gatherSizeInTiling - (static_cast<int64_t>(coreInCols) - 1) * gFactor;
    EXPECT_EQ(tailCoreCols, expectTailCols);
    EXPECT_GT(tailCoreCols, 0);
}

// 非整除场景（128 AIV）：8193 个索引、minCols=64，初分 gFactor=65，尾核裁减后 coreInCols=needCoreNum=127，尾核 3 列
TEST_F(GatherV2TilingTest, gather_v2_last_gather_tail_core_drop_when_not_divisible)
{
    CheckLastGatherTailCoreTiling(8193, 127, 127, 65, 3, 128);
}

// 整除场景（128 AIV）：8192 个索引时 gFactor=64 可整除，coreInCols=needCoreNum=128 全部保留，尾核 64 列
TEST_F(GatherV2TilingTest, gather_v2_last_gather_keep_all_cores_when_divisible)
{
    CheckLastGatherTailCoreTiling(8192, 128, 128, 64, 64, 128);
}

// 真机 A5 核数场景（72 AIV）：4609 个索引、minCols=64，初分 coreInCols=min(ceil(4609/64)=73, 72)=72，
// gFactor=ceil(4609/72)=65，修复前尾核 4609-71*65=-6（507035/UB 越界），修复后 coreInCols=ceil(4609/65)=71，尾核 59 列
TEST_F(GatherV2TilingTest, gather_v2_last_gather_tail_core_drop_72_aiv)
{
    CheckLastGatherTailCoreTiling(4609, 71, 71, 65, 59, 72);
}

// 真机 A5 核数场景（72 AIV）整除对照：4608 个索引时 gFactor=64 整除，72 核全部保留，尾核 64 列
TEST_F(GatherV2TilingTest, gather_v2_last_gather_keep_all_cores_72_aiv)
{
    CheckLastGatherTailCoreTiling(4608, 72, 72, 64, 64, 72);
}
