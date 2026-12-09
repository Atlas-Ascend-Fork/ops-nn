/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_index_put_with_sort_v2.cpp
 * \brief
 */

#include <iostream>
#include <map>
#include <string>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "base/err_mgr.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/index_put_with_sort_v2_tiling_arch35.h"
#include "../../../../op_host/arch35/index_put_with_sort_v2_simd_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int32_t)) {
        result += std::to_string((reinterpret_cast<const int32_t*>(tiling_data->GetData())[i / sizeof(int32_t)]));
        result += " ";
    }
    return result;
}

class IndexPutWithSortV2ImportTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "IndexPutWithSortV2ImportTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "IndexPutWithSortV2ImportTiling TearDown" << std::endl; }
};

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder = std::unique_ptr<uint8_t[]>(
        new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}},         // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}}, // format
                        gert::kFollowing,                   // placement
                        dtype,                              // dtype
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
struct IndexPutWithSortV2CompileInfo {};

TEST_F(IndexPutWithSortV2ImportTiling, index_put_with_sort_v2_tiling_001)
{
    // dlog_setlevel(0, 0, 0);
    gert::StorageShape input_shape = {{32904, 2048}, {32904, 2048}};
    gert::StorageShape input1_shape = {{3965}, {3965}};
    gert::StorageShape input2_shape = {{3965}, {3965}};
    gert::StorageShape input3_shape = {{3965, 2048}, {3965, 2048}};
    gert::StorageShape out_shape = {{32904, 2048}, {32904, 2048}};

    string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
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
    IndexPutWithSortV2CompileInfo compile_info;

    std::string op_type("IndexPutWithSortV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(4, 1)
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

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&input_shape, &input1_shape, &input2_shape, &input3_shape})
                      .OutputShapes({&out_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeAttrs({{"indexed_size", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 0})},
                                  {"indexed_size", Ops::NN::AnyValue::CreateFrom<std::string>("True")}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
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
    // dlog_setlevel((0, 3, 0));
}

namespace {
ge::graphStatus RunIndexPutWithSortV2Tiling(const gert::StorageShape& selfShape,
                                            const gert::StorageShape& linearIndexShape,
                                            const gert::StorageShape& posIdxShape,
                                            const gert::StorageShape& valuesShape, const gert::StorageShape& outShape,
                                            const std::vector<int64_t>& indexedSizes)
{
    string compileInfoString = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64}
                        })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    IndexPutWithSortV2CompileInfo compileInfo;

    std::string opType("IndexPutWithSortV2");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(4, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    if (parseContext == nullptr || parseContext->GetPlatformInfo() == nullptr ||
        !parseContext->GetPlatformInfo()->Init()) {
        return ge::GRAPH_FAILED;
    }
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    if (opImpl->tiling_parse != nullptr &&
        opImpl->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    if (param == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::StorageShape self = selfShape;
    gert::StorageShape linearIndex = linearIndexShape;
    gert::StorageShape posIdx = posIdxShape;
    gert::StorageShape values = valuesShape;
    gert::StorageShape out = outShape;
    std::vector<int64_t> sizes = indexedSizes;
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&self, &linearIndex, &posIdx, &values})
                      .OutputShapes({&out})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeAttrs({{"indexed_sizes", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(sizes)},
                                  {"accumulate", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(workspace)
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    if (context == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return opImpl->tiling(context);
}
} // namespace

TEST_F(IndexPutWithSortV2ImportTiling, tiling_rejects_self_rank_above_max_dim)
{
    gert::StorageShape selfShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape linearIndexShape = {{4}, {4}};
    gert::StorageShape posIdxShape = {{4}, {4}};
    gert::StorageShape valuesShape = {{4, 128}, {4, 128}};
    gert::StorageShape outShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};

    EXPECT_EQ(RunIndexPutWithSortV2Tiling(selfShape, linearIndexShape, posIdxShape, valuesShape, outShape, {1, 0}),
              ge::GRAPH_FAILED);
}

TEST_F(IndexPutWithSortV2ImportTiling, tiling_rejects_indexed_sizes_above_max_dim)
{
    gert::StorageShape selfShape = {{8, 128}, {8, 128}};
    gert::StorageShape linearIndexShape = {{4}, {4}};
    gert::StorageShape posIdxShape = {{4}, {4}};
    gert::StorageShape valuesShape = {{4, 128}, {4, 128}};
    gert::StorageShape outShape = {{8, 128}, {8, 128}};

    EXPECT_EQ(RunIndexPutWithSortV2Tiling(selfShape, linearIndexShape, posIdxShape, valuesShape, outShape,
                                          {1, 0, 0, 0, 0, 0, 0, 0, 0}),
              ge::GRAPH_FAILED);
}

TEST_F(IndexPutWithSortV2ImportTiling, simd_is_capable_rejects_self_dim_num_above_max_dim)
{
    gert::StorageShape selfShape = {{8, 128}, {8, 128}};
    gert::StorageShape linearIndexShape = {{4}, {4}};
    gert::StorageShape posIdxShape = {{4}, {4}};
    gert::StorageShape valuesShape = {{4, 128}, {4, 128}};
    gert::StorageShape outShape = {{8, 128}, {8, 128}};
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    IndexPutWithSortV2CompileInfo compileInfo;
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(param, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("IndexPutWithSortV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&selfShape, &linearIndexShape, &posIdxShape, &valuesShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);

    optiling::IndexPutWithSortV2SIMDTiling tiling(context);
    tiling.selfDimNum_ = 9;
    tiling.indexedDimSize_ = 2;
    EXPECT_FALSE(tiling.IsCapable());
}

TEST_F(IndexPutWithSortV2ImportTiling, simd_check_indexed_sizes_pattern_rejects_missing_input_shape)
{
    gert::StorageShape selfShape = {{8, 128}, {8, 128}};
    gert::StorageShape linearIndexShape = {{4}, {4}};
    gert::StorageShape posIdxShape = {{4}, {4}};
    gert::StorageShape valuesShape = {{4, 128}, {4, 128}};
    gert::StorageShape outShape = {{8, 128}, {8, 128}};
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    IndexPutWithSortV2CompileInfo compileInfo;
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(param, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("IndexPutWithSortV2")
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&selfShape, &linearIndexShape, &posIdxShape, &valuesShape})
                      .OutputShapes({&outShape})
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get()))
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context, nullptr);
    auto* nodeInfo = reinterpret_cast<gert::ComputeNodeInfo*>(const_cast<void*>(context->context_.compute_node_info));
    ASSERT_NE(nodeInfo, nullptr);
    nodeInfo->inputs_num_ = 0;
    ASSERT_EQ(context->GetInputShape(0), nullptr);

    optiling::IndexPutWithSortV2SIMDTiling tiling(context);
    tiling.selfDimNum_ = 2;
    EXPECT_FALSE(tiling.CheckIndexedSizesPattern());
}

TEST_F(IndexPutWithSortV2ImportTiling, tiling_rejects_empty_indexed_sizes)
{
    gert::StorageShape selfShape = {{8, 128}, {8, 128}};
    gert::StorageShape linearIndexShape = {{4}, {4}};
    gert::StorageShape posIdxShape = {{4}, {4}};
    gert::StorageShape valuesShape = {{4, 128}, {4, 128}};
    gert::StorageShape outShape = {{8, 128}, {8, 128}};

    EXPECT_EQ(RunIndexPutWithSortV2Tiling(selfShape, linearIndexShape, posIdxShape, valuesShape, outShape,
                                          std::vector<int64_t>{}),
              ge::GRAPH_FAILED);
}

TEST_F(IndexPutWithSortV2ImportTiling, tiling_rejects_indexed_sizes_longer_than_self_rank)
{
    gert::StorageShape selfShape = {{8, 128}, {8, 128}};
    gert::StorageShape linearIndexShape = {{4}, {4}};
    gert::StorageShape posIdxShape = {{4}, {4}};
    gert::StorageShape valuesShape = {{4, 128}, {4, 128}};
    gert::StorageShape outShape = {{8, 128}, {8, 128}};

    EXPECT_EQ(RunIndexPutWithSortV2Tiling(selfShape, linearIndexShape, posIdxShape, valuesShape, outShape, {1, 0, 0}),
              ge::GRAPH_FAILED);
}

// 负向用例：self rank 9D 超出 [1, 8] 合法范围。根因层应产出唯一 EZ0012 正式首错
// （param_name=self / incorrect_dim=9D / reason 含合法范围），外层不重复上报。
TEST_F(IndexPutWithSortV2ImportTiling, self_rank_above_max_dim_reports_single_ez0012_error)
{
    gert::StorageShape selfShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};
    gert::StorageShape linearIndexShape = {{4}, {4}};
    gert::StorageShape posIdxShape = {{4}, {4}};
    gert::StorageShape valuesShape = {{4, 128}, {4, 128}};
    gert::StorageShape outShape = {{2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2}};

    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_EQ(RunIndexPutWithSortV2Tiling(selfShape, linearIndexShape, posIdxShape, valuesShape, outShape, {1, 0}),
              ge::GRAPH_FAILED);
    const auto messages = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(messages.size(), 1U);
    const auto& message = messages.front();
    ASSERT_NE(message.error_id, nullptr);
    EXPECT_EQ(std::string(message.error_id.get()), "EZ0012");
    std::map<std::string, std::string> arguments;
    for (size_t i = 0; i < message.args_key.size(); ++i) {
        ASSERT_NE(message.args_key[i], nullptr);
        ASSERT_NE(message.args_value[i], nullptr);
        EXPECT_TRUE(arguments.emplace(message.args_key[i].get(), message.args_value[i].get()).second);
    }
    EXPECT_EQ(arguments.at("param_name"), "self");
    EXPECT_EQ(arguments.at("incorrect_dim"), "9D");
    EXPECT_NE(arguments.at("reason").find("[1, 8]"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
