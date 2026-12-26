/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <initializer_list>
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "../../../../op_host/arch35/inplace_apply_adagrad_tiling_arch35.h"
#include "../../../../op_kernel/arch35/inplace_apply_adagrad_tiling_key.h"

using namespace ge;
using namespace ut_util;

class InplaceApplyAdagradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAdagradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InplaceApplyAdagradTiling TearDown" << std::endl; }
};

static string TilingData2Str(const gert::TilingData* tilingDataV)
{
    auto data = tilingDataV->GetData();
    string result;
    for (size_t i = 0; i < tilingDataV->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tilingDataV->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

static void InitPlatForm(fe::PlatFormInfos& platformInfo, map<string, string>& socInfos,
                         map<string, string>& aicoreSpec, map<string, string>& intrinsics)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    platformInfo.Init();
}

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

static void DoTest(gert::StorageShape& var, gert::StorageShape& accum, gert::StorageShape& lr, gert::StorageShape& grad,
                   gert::StorageShape& var_out, gert::StorageShape& accum_out, ge::DataType varDtype, ge::Format format,
                   bool updateSlots, bool useLocking, const string& expectData = "",
                   ge::graphStatus expectedStatus = ge::GRAPH_SUCCESS)
{
    optiling::InplaceApplyAdagradCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;

    fe::PlatFormInfos platformInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    InitPlatForm(platformInfo, socInfos, aicoreSpec, intrinsics);

    std::string opType("InplaceApplyAdagrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(8192);
    ASSERT_NE(param, nullptr);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 2)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&var, &accum, &lr, &grad})
                      .OutputShapes({&var_out, &accum_out})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, varDtype, format, format)
                      .NodeInputTd(1, varDtype, format, format)
                      .NodeInputTd(2, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, varDtype, format, format)
                      .NodeOutputTd(0, varDtype, format, format)
                      .NodeOutputTd(1, varDtype, format, format)
                      .NodeAttrs({{"update_slots", Ops::NN::AnyValue::CreateFrom<bool>(updateSlots)},
                                  {"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(useLocking)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_NE(tilingFunc, nullptr);
    ASSERT_EQ(tilingFunc(tilingContext), expectedStatus);
    if (expectedStatus != ge::GRAPH_SUCCESS) {
        return;
    }

    auto* raw = tilingContext->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    ASSERT_EQ(raw->GetDataSize(), sizeof(InplaceApplyAdagradTilingDataStruct));
    const auto& data = static_cast<const InplaceApplyAdagradTilingDataStruct*>(raw->GetData())->baseTiling;
    EXPECT_EQ(data.dim0, var.GetStorageShape().GetShapeSize());
    if (data.dim0 == 0) {
        const uint64_t slots = updateSlots ? UPDATE_SLOTS_TPL_TRUE : UPDATE_SLOTS_TPL_FALSE;
        EXPECT_EQ(tilingContext->GetTilingKey(), GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0, slots));
        EXPECT_EQ(tilingContext->GetBlockDim(), 1U);
        EXPECT_EQ(data.blockNum, 1);
        ASSERT_EQ(wsSize->GetSize(), 1U);
        EXPECT_EQ(static_cast<const size_t*>(wsSize->GetData())[0], 0U);
    } else {
        EXPECT_GT(tilingContext->GetBlockDim(), 0U);
    }
    if (!expectData.empty()) {
        EXPECT_EQ(TilingData2Str(raw), expectData);
    }
}

#define RUN_TEST_WITH_SHAPE(...)                                                                                     \
    do {                                                                                                             \
        gert::StorageShape var = {{__VA_ARGS__}, {__VA_ARGS__}};                                                     \
        gert::StorageShape accum = {{__VA_ARGS__}, {__VA_ARGS__}};                                                   \
        gert::StorageShape lr = {{1}, {1}};                                                                          \
        gert::StorageShape grad = {{__VA_ARGS__}, {__VA_ARGS__}};                                                    \
        gert::StorageShape var_out = {{__VA_ARGS__}, {__VA_ARGS__}};                                                 \
        gert::StorageShape accum_out = {{__VA_ARGS__}, {__VA_ARGS__}};                                               \
        DoTest(var, accum, lr, grad, var_out, accum_out, varDtype, dataFormat, updateSlots, useLocking, expectData); \
    } while (0)

TEST_F(InplaceApplyAdagradTilingTest, inplace_apply_adagrad_tiling_1000)
{
    auto varDtype = ge::DT_FLOAT;
    auto dataFormat = ge::FORMAT_ND;
    bool updateSlots = false;
    bool useLocking = false;
    string expectData = "3840 23914377904132 1024 4 1 1 1024 768 5568 1 ";
    RUN_TEST_WITH_SHAPE(768, 5);
}

TEST_F(InplaceApplyAdagradTilingTest, AcceptsScalarRankEightAndRankNine)
{
    gert::StorageShape lr = {{1}, {1}};
    const std::initializer_list<int64_t> shapes[] = {{}, {1, 1, 1, 1, 1, 1, 1, 16}, {1, 1, 1, 1, 1, 1, 1, 1, 16}};
    for (auto shape : shapes) {
        gert::StorageShape var = {shape, shape};
        for (bool update : {false, true}) {
            DoTest(var, var, lr, var, var, var, ge::DT_FLOAT, ge::FORMAT_ND, update, false);
        }
    }
}

TEST_F(InplaceApplyAdagradTilingTest, RejectsMismatchedRankNineInputs)
{
    std::initializer_list<int64_t> shape = {1, 1, 1, 1, 1, 1, 1, 1, 16};
    gert::StorageShape var = {shape, shape};
    gert::StorageShape peer = {{16}, {16}};
    gert::StorageShape lr = {{1}, {1}};
    DoTest(var, peer, lr, var, var, var, ge::DT_FLOAT, ge::FORMAT_ND, true, false, "", ge::GRAPH_FAILED);
    DoTest(var, var, lr, peer, var, var, ge::DT_FLOAT, ge::FORMAT_ND, true, false, "", ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdagradTilingTest, EmptyTensorUsesOneIdleBlock)
{
    gert::StorageShape lr = {{1}, {1}};
    const std::initializer_list<int64_t> shapes[] = {{0}, {0, 128}, {128, 0}, {2, 0, 4}, {2, 3, 0, 5}, {2, 3, 4, 0}};
    for (auto shape : shapes) {
        gert::StorageShape var = {shape, shape};
        for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
            for (bool update : {false, true}) {
                DoTest(var, var, lr, var, var, var, dtype, ge::FORMAT_ND, update, false);
            }
        }
    }
}
