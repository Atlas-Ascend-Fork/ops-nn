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
#include <fstream>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "ut_op_common.h"
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../op_host/swi_glu_quant_tiling.h"
#include "../../../op_graph/swi_glu_quant_proto.h"
#include "tiling/platform/platform_ascendc.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SwiGluQuantTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SwiGluQuantTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SwiGluQuantTiling TearDown" << std::endl; }
};

namespace {

struct SwiGluQuantTilingDataHead {
    uint32_t groupLen;
    uint32_t rowLen;
    uint32_t colLen;
    uint32_t rowLenPerHeadCore;
    uint32_t rowLenPerTailCore;
};
static_assert(sizeof(SwiGluQuantTilingDataHead) == 5U * sizeof(uint32_t),
              "SwiGluQuantTilingDataHead must mirror the first five tiling data fields");
static_assert(offsetof(SwiGluQuantTilingDataHead, rowLen) == sizeof(uint32_t),
              "SwiGluQuantTilingDataHead.rowLen offset must match the tiling data layout");
static_assert(offsetof(SwiGluQuantTilingDataHead, colLen) == 2U * sizeof(uint32_t),
              "SwiGluQuantTilingDataHead.colLen offset must match the tiling data layout");
static_assert(offsetof(SwiGluQuantTilingDataHead, rowLenPerHeadCore) == 3U * sizeof(uint32_t),
              "SwiGluQuantTilingDataHead.rowLenPerHeadCore offset must match the tiling data layout");

void RunSwiGluQuantTiling(const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs, uint64_t expectTilingKey,
                          int64_t expectDstType, int64_t expectGroupListType,
                          const gert::StorageShape* inputShapeOverride = nullptr,
                          const gert::StorageShape* outShapeOverride = nullptr,
                          const gert::StorageShape* scaleShapeOverride = nullptr,
                          ge::graphStatus expectStatus = ge::GRAPH_SUCCESS,
                          const std::function<void(const SwiGluQuantTilingDataHead&)>& checkTilingData = nullptr,
                          bool clearPlatform = false)
{
    gert::StorageShape input_shape = {{256, 512}, {256, 512}};
    gert::StorageShape smooth_scales_shape = {{16, 256}, {16, 256}};
    gert::StorageShape offset_shape = {{16}, {16}};
    gert::StorageShape groupIndex_shape = {{16}, {16}};
    gert::StorageShape out_shape = {{256, 256}, {256, 256}};
    gert::StorageShape scale_shape = {{256}, {256}};
    if (inputShapeOverride != nullptr) {
        input_shape = *inputShapeOverride;
    }
    // smooth_scales is [G, N] with N == x.shape[-1] / 2; keep it consistent with overridden x shapes.
    const size_t xDimNum = input_shape.GetStorageShape().GetDimNum();
    const int64_t xLastDim = input_shape.GetStorageShape().GetDim(xDimNum - 1);
    const int64_t groupLen = groupIndex_shape.GetStorageShape().GetDim(0);
    smooth_scales_shape = {{groupLen, xLastDim / 2}, {groupLen, xLastDim / 2}};
    if (outShapeOverride != nullptr) {
        out_shape = *outShapeOverride;
    }
    if (scaleShapeOverride != nullptr) {
        scale_shape = *scaleShapeOverride;
    }

    string compile_info_string = R"({
          "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                            "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 40}
                            })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::cout << "GetPlatFormInfos" << soc_infos.size() << " " << aicore_spec.size() << " " << intrinsics.size()
              << std::endl;

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::SwiGluQuantCompileInfo compile_info;

    std::string op_type("SwiGluQuant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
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

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("SwiGluQuant")
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&input_shape, &smooth_scales_shape, &offset_shape, &groupIndex_shape})
                      .OutputShapes({&out_shape, &scale_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    if (clearPlatform) {
        auto* kernelContext = holder.GetContext<gert::KernelContext>();
        ASSERT_NE(kernelContext, nullptr);
        auto* nodeInfo = tiling_context->GetComputeNodeInfo();
        ASSERT_NE(nodeInfo, nullptr);
        const size_t platformIndex = nodeInfo->GetInputsNum() + nodeInfo->GetOutputsNum() + 1;
        auto* platformInput = kernelContext->MutableInput(platformIndex);
        ASSERT_NE(platformInput, nullptr);
        platformInput->Set(nullptr, nullptr);
        ASSERT_EQ(tiling_context->GetPlatformInfo(), nullptr);
    } else {
        ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                    intrinsics);
    }

    ge::graphStatus ret = tiling_func(tiling_context);
    ASSERT_EQ(ret, expectStatus);
    if (ret != ge::GRAPH_SUCCESS) {
        return;
    }
    EXPECT_EQ(tiling_context->GetTilingKey(), expectTilingKey);
    // CheckAttrs 将 V2 属性（或回退默认值）写入 compileInfo
    EXPECT_EQ(compile_info.dstType, expectDstType);
    EXPECT_EQ(compile_info.groupListType, expectGroupListType);
    if (checkTilingData != nullptr) {
        auto* rawTilingData = tiling_context->GetRawTilingData();
        ASSERT_NE(rawTilingData, nullptr);
        ASSERT_GE(rawTilingData->GetDataSize(), sizeof(SwiGluQuantTilingDataHead));
        auto* tilingHead = reinterpret_cast<const SwiGluQuantTilingDataHead*>(rawTilingData->GetData());
        ASSERT_NE(tilingHead, nullptr);
        checkTilingData(*tilingHead);
    }
}

} // namespace

TEST_F(SwiGluQuantTiling, swi_glu_quant_tiling_002)
{
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         206U, static_cast<int64_t>(ge::DT_INT8), 0);
}

TEST_F(SwiGluQuantTiling, v1_missing_v2_attrs_falls_back_to_defaults)
{
    // V1 图/旧 IR 只携带 activate_left/quant_mode，不携带 V2 的 group_list_type/dst_type；
    // tiling 应与 infershape 一致，回退到 op def 默认值而不是 GRAPH_FAILED。
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")}},
                         206U, static_cast<int64_t>(ge::DT_INT8), 0);
}

TEST_F(SwiGluQuantTiling, last_dim_at_contract_limit_succeeds)
{
    constexpr int64_t lastDim = 8192;
    gert::StorageShape inputShape = {{1, lastDim}, {1, lastDim}};
    gert::StorageShape outShape = {{1, lastDim / 2}, {1, lastDim / 2}};
    gert::StorageShape scaleShape = {{1}, {1}};
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         206U, static_cast<int64_t>(ge::DT_INT8), 0, &inputShape, &outShape, &scaleShape,
                         ge::GRAPH_SUCCESS, [](const SwiGluQuantTilingDataHead& data) {
                             EXPECT_EQ(data.rowLen, 1U);
                             EXPECT_EQ(data.colLen, 4096U);
                         });
}

TEST_F(SwiGluQuantTiling, huge_last_dim_rejected)
{
    constexpr int64_t lastDim = (int64_t{1} << 31) + 2;
    gert::StorageShape inputShape = {{1, lastDim}, {1, lastDim}};
    gert::StorageShape outShape = {{1, lastDim / 2}, {1, lastDim / 2}};
    gert::StorageShape scaleShape = {{1}, {1}};
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         0U, 0, 0, &inputShape, &outShape, &scaleShape, ge::GRAPH_FAILED);
}

TEST_F(SwiGluQuantTiling, last_dim_over_contract_limit_rejected)
{
    constexpr int64_t lastDim = 8194;
    gert::StorageShape inputShape = {{1, lastDim}, {1, lastDim}};
    gert::StorageShape outShape = {{1, lastDim / 2}, {1, lastDim / 2}};
    gert::StorageShape scaleShape = {{1}, {1}};
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         0U, 0, 0, &inputShape, &outShape, &scaleShape, ge::GRAPH_FAILED);
}

TEST_F(SwiGluQuantTiling, huge_row_len_rejected)
{
    constexpr int64_t rowLen = (int64_t{1} << 32) + 9;
    gert::StorageShape inputShape = {{rowLen, 2}, {rowLen, 2}};
    gert::StorageShape outShape = {{rowLen, 1}, {rowLen, 1}};
    gert::StorageShape scaleShape = {{rowLen}, {rowLen}};
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         0U, 0, 0, &inputShape, &outShape, &scaleShape, ge::GRAPH_FAILED);
}

TEST_F(SwiGluQuantTiling, row_len_valid_same_last_dim_succeeds)
{
    constexpr int64_t rowLen = 256;
    gert::StorageShape inputShape = {{rowLen, 2}, {rowLen, 2}};
    gert::StorageShape outShape = {{rowLen, 1}, {rowLen, 1}};
    gert::StorageShape scaleShape = {{rowLen}, {rowLen}};
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         206U, static_cast<int64_t>(ge::DT_INT8), 0, &inputShape, &outShape, &scaleShape,
                         ge::GRAPH_SUCCESS, [](const SwiGluQuantTilingDataHead& data) {
                             EXPECT_EQ(data.rowLen, 256U);
                             EXPECT_EQ(data.colLen, 1U);
                         });
}

TEST_F(SwiGluQuantTiling, row_len_at_uint32_limit_uses_64bit_division)
{
    constexpr int64_t rowLen = std::numeric_limits<uint32_t>::max();
    gert::StorageShape inputShape = {{rowLen, 2}, {rowLen, 2}};
    gert::StorageShape outShape = {{rowLen, 1}, {rowLen, 1}};
    gert::StorageShape scaleShape = {{rowLen}, {rowLen}};
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         206U, static_cast<int64_t>(ge::DT_INT8), 0, &inputShape, &outShape, &scaleShape,
                         ge::GRAPH_SUCCESS, [](const SwiGluQuantTilingDataHead& data) {
                             EXPECT_EQ(data.rowLen, std::numeric_limits<uint32_t>::max());
                             EXPECT_GT(data.rowLenPerHeadCore, 0U);
                         });
}

TEST_F(SwiGluQuantTiling, multi_dim_row_len_overflow_rejected)
{
    constexpr int64_t dim = int64_t{1} << 30;
    gert::StorageShape inputShape = {{dim, dim, 16, 512}, {dim, dim, 16, 512}};
    gert::StorageShape outShape = {{dim, dim, 16, 256}, {dim, dim, 16, 256}};
    gert::StorageShape scaleShape = {{dim, dim, 16}, {dim, dim, 16}};
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         0U, 0, 0, &inputShape, &outShape, &scaleShape, ge::GRAPH_FAILED);
}

TEST_F(SwiGluQuantTiling, dynamic_row_len_rejected)
{
    gert::StorageShape inputShape = {{-1, 512}, {-1, 512}};
    gert::StorageShape outShape = {{-1, 256}, {-1, 256}};
    gert::StorageShape scaleShape = {{-1}, {-1}};
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         0U, 0, 0, &inputShape, &outShape, &scaleShape, ge::GRAPH_FAILED);
}

TEST_F(SwiGluQuantTiling, missing_optional_quant_mode_uses_dynamic_default)
{
    // quant_mode 缺失、activate_left 显式 false；应按 OpDef 默认 dynamic 继续 tiling。
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)}}, 206U,
                         static_cast<int64_t>(ge::DT_INT8), 0);
}

TEST_F(SwiGluQuantTiling, null_platform_info_returns_failed)
{
    RunSwiGluQuantTiling({{"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                          {"quant_mode", Ops::NN::AnyValue::CreateFrom<std::string>("dynamic")},
                          {"group_list_type", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                          {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_INT8)}},
                         0U, 0, 0, nullptr, nullptr, nullptr, ge::GRAPH_FAILED, nullptr, true);
}
