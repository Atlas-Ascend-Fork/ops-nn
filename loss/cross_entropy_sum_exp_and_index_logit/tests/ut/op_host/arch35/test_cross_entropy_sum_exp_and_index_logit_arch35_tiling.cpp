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
 * \file test_cross_entropy_sum_exp_and_index_logit_arch35_tiling.cpp
 * \brief A5 (ascend950) tiling UT — TilingContextFaker 驱动，覆盖正常/异常分支
 */
#include <iostream>
#include <vector>
#include <map>
#include <cstring>
#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_kernel/arch35/cross_entropy_sum_exp_and_index_logit_struct.h"

using namespace std;
using namespace ge;

namespace {
const uint32_t CE_SCH_MODE_DEFAULT = 0;
constexpr int64_t ROW_BLOCK_MIN = 4;  // tiling 内 rowBlockMax 下界
constexpr int64_t ROW_BLOCK_MAX = 40; // tiling 内 rowBlockMax 上界

// 与 op_host/arch35/*.h 中 CompileInfo 布局保持一致（TilingContextFaker 按字节覆盖）
struct CrossEntropySumExpAndIndexLogitCompileInfo {
    int32_t totalCoreNum = 64;
    uint64_t ubSizePlatForm = 0;
};

struct CeTilingRunResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    uint32_t blockDim = 0;
    CrossEntropySumExpAndIndexLogitRegBaseTilingData tiling;
};

struct Shapes3 {
    gert::StorageShape logits;
    gert::StorageShape target;
    gert::StorageShape gmax;
};

Shapes3 MakeShapes3(const vector<int64_t>& logitsShape, int64_t targetElems, int64_t gmaxElems)
{
    Shapes3 s;
    // gert::StorageShape 只支持 initializer_list 构造，vector 需逐维 AppendDim
    for (const int64_t dim : logitsShape) {
        s.logits.MutableOriginShape().AppendDim(dim);
        s.logits.MutableStorageShape().AppendDim(dim);
    }
    s.target = gert::StorageShape({targetElems}, {targetElems});
    s.gmax = gert::StorageShape({gmaxElems}, {gmaxElems});
    return s;
}

gert::StorageShape MakeStorageShape(const vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (const int64_t d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

// Origin 与 Storage 分别构造（用于验证 tiling 读取的是 OriginShape 而非 StorageShape）
gert::StorageShape MakeStorageShape(const vector<int64_t>& originDims, const vector<int64_t>& storageDims)
{
    gert::StorageShape s;
    for (const int64_t d : originDims) {
        s.MutableOriginShape().AppendDim(d);
    }
    for (const int64_t d : storageDims) {
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

// logits / target / gmax 各自按任意维度构造（用于逐维 shape 校验用例）
Shapes3 MakeShapes3Dims(const vector<int64_t>& logitsDims, const vector<int64_t>& targetDims,
                        const vector<int64_t>& gmaxDims)
{
    Shapes3 s;
    s.logits = MakeStorageShape(logitsDims);
    s.target = MakeStorageShape(targetDims);
    s.gmax = MakeStorageShape(gmaxDims);
    return s;
}
} // namespace

class CrossEntropySumExpAndIndexLogitTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CrossEntropySumExpAndIndexLogitTilingArch35 SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "CrossEntropySumExpAndIndexLogitTilingArch35 TearDown" << std::endl; }
};

// 完整跑一遍 tilingParse(TilingPrepare) + tiling，返回状态、TilingKey、BlockDim 与解析后的 TilingData
// badOutIndex / badOutShape：指定单个出参（0~4）使用异常 shape，其余出参按合法构造，
//   用于逐个验证 5 个出参的 shape 校验；badOutShape 为空时全部出参合法
static CeTilingRunResult RunTiling(gert::StorageShape* logitsShape, gert::StorageShape* targetShape,
                                   gert::StorageShape* gmaxShape, ge::DataType logitsDtype, ge::DataType targetDtype,
                                   ge::DataType gmaxDtype, ge::DataType predictedDtype, ge::DataType sumexpDtype,
                                   ge::DataType expDtype, ge::DataType offsetDtype, ge::DataType maskDtype,
                                   int64_t vocabStart, int64_t vocabEnd, int32_t badOutIndex = -1,
                                   const vector<int64_t>* badOutShape = nullptr)
{
    CeTilingRunResult result;
    const std::string opType("CrossEntropySumExpAndIndexLogit");
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr) {
        return result;
    }
    auto tilingFunc = opImpl->tiling;
    auto tilingParseFunc = opImpl->tiling_parse;

    string compileInfoString = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                       "Intrinsic_fix_pipe_l0c2out": false,
                                                       "Intrinsic_data_move_l12ub": true,
                                                       "Intrinsic_data_move_l0c2ub": true,
                                                       "Intrinsic_data_move_out2l1_nd2nz": false,
                                                       "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                       "CORE_NUM": 64}
                                    })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    CrossEntropySumExpAndIndexLogitCompileInfo compileInfo;

    // tilingParseFunc simulate（TilingPrepare 经 platform 填 compileInfo）
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    if (kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo() == nullptr ||
        !kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init()) {
        return result;
    }
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    if (tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        return result;
    }

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    if (param == nullptr) {
        return result;
    }
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    // 输出 shape 按用例构造：predicted/sum_exp/offset/mask 同 target，exp 同 logits（tiling 会逐维校验）
    std::vector<gert::StorageShape> outShapes(5, gert::StorageShape({1}, {1}));
    for (size_t i = 0; i < outShapes.size(); ++i) {
        if (badOutShape != nullptr && static_cast<size_t>(badOutIndex) == i) {
            outShapes[i] = MakeStorageShape(*badOutShape);
        } else if (i == 2) {
            outShapes[i] = *logitsShape;
        } else {
            outShapes[i] = *targetShape;
        }
    }
    std::vector<gert::StorageShape*> outPtrs;
    for (auto& s : outShapes) {
        outPtrs.push_back(&s);
    }
    std::vector<gert::StorageShape*> inShapes = {logitsShape, targetShape, gmaxShape};

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 5)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes(inShapes)
                      .OutputShapes(outPtrs)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, logitsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, targetDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, gmaxDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, predictedDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, sumexpDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, expDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, offsetDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(4, maskDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"vocab_start_index", Ops::NN::AnyValue::CreateFrom<int64_t>(vocabStart)},
                                  {"vocab_end_index", Ops::NN::AnyValue::CreateFrom<int64_t>(vocabEnd)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    if (tilingContext->GetPlatformInfo() == nullptr) {
        return result;
    }
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    result.status = tilingFunc(tilingContext);
    result.tilingKey = tilingContext->GetTilingKey();
    result.blockDim = tilingContext->GetBlockDim();
    if (result.status == ge::GRAPH_SUCCESS && tilingContext->GetRawTilingData() != nullptr &&
        tilingContext->GetRawTilingData()->GetData() != nullptr) {
        memcpy(&result.tiling, tilingContext->GetRawTilingData()->GetData(),
               sizeof(CrossEntropySumExpAndIndexLogitRegBaseTilingData));
    }
    return result;
}

// 合法输出 dtype 组合（predicted/sum_exp/exp_logits 为 FP32，offset/mask 为 INT32）
static CeTilingRunResult RunTilingValid(gert::StorageShape* logitsShape, gert::StorageShape* targetShape,
                                        gert::StorageShape* gmaxShape, ge::DataType logitsDtype,
                                        ge::DataType targetDtype, ge::DataType gmaxDtype, int64_t vocabStart,
                                        int64_t vocabEnd, int32_t badOutIndex = -1,
                                        const vector<int64_t>* badOutShape = nullptr)
{
    return RunTiling(logitsShape, targetShape, gmaxShape, logitsDtype, targetDtype, gmaxDtype, ge::DT_FLOAT,
                     ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, vocabStart, vocabEnd, badOutIndex,
                     badOutShape);
}

// ==================== 正常用例 ====================
// FP32 2D [4, 32]：单核（N < coreNum），vocab 区间 [0, 32)
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_fp32_2d)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    auto result = RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                                 0, 32);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, CE_SCH_MODE_DEFAULT);
    // usedCores = min(N=4, coreNum=64) = 4
    EXPECT_EQ(result.blockDim, 4u);
    // 确定性字段（与 reduce API 无关）
    EXPECT_EQ(result.tiling.N, 4u);
    EXPECT_EQ(result.tiling.vLocal, 32u);
    EXPECT_EQ(result.tiling.usedCores, 4u);
    EXPECT_EQ(result.tiling.headCoreNum, 0u);
    EXPECT_EQ(result.tiling.tokensPerCore, 1u);
    EXPECT_EQ(result.tiling.tokensPerCoreTail, 1u);
    EXPECT_EQ(result.tiling.headBlockNum, 1u);
    EXPECT_EQ(result.tiling.tailBlockNum, 1u);
    EXPECT_EQ(result.tiling.vTile, 32u);
    EXPECT_EQ(result.tiling.vLoopNum, 1u);
    EXPECT_EQ(result.tiling.lastVTile, 32u);
    EXPECT_EQ(result.tiling.vocabStart, 0);
    EXPECT_EQ(result.tiling.vocabEnd, 32);
    // 依赖 GetReduceSumMaxMinTmpSize 的字段只做范围校验
    EXPECT_GE(result.tiling.rowBlockMax, ROW_BLOCK_MIN);
    EXPECT_LE(result.tiling.rowBlockMax, ROW_BLOCK_MAX);
    EXPECT_GT(result.tiling.reduceTmpBytes, 0u);
}

// BF16 2D [4, 32]：单 TilingKey，其余与 FP32 一致
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_bf16_2d)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    auto result = RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_BF16, ge::DT_INT32, ge::DT_BF16,
                                 0, 32);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, CE_SCH_MODE_DEFAULT);
    EXPECT_EQ(result.blockDim, 4u);
    EXPECT_EQ(result.tiling.N, 4u);
    EXPECT_EQ(result.tiling.vLocal, 32u);
    EXPECT_EQ(result.tiling.vTile, 32u);
    EXPECT_EQ(result.tiling.vocabStart, 0);
    EXPECT_EQ(result.tiling.vocabEnd, 32);
}

// FP32 大 N=881 满核：核间 floor+remainder 均衡
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_fp32_multi_core)
{
    auto shapes = MakeShapes3({881, 64}, 881, 881);
    auto result = RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                                 0, 64);

    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, CE_SCH_MODE_DEFAULT);
    // usedCores = min(881, 64) = 64；base=881/64=13, rem=881%64=49
    EXPECT_EQ(result.blockDim, 64u);
    EXPECT_EQ(result.tiling.N, 881u);
    EXPECT_EQ(result.tiling.vLocal, 64u);
    EXPECT_EQ(result.tiling.usedCores, 64u);
    EXPECT_EQ(result.tiling.headCoreNum, 49u);
    EXPECT_EQ(result.tiling.tokensPerCore, 14u);
    EXPECT_EQ(result.tiling.tokensPerCoreTail, 13u);
    EXPECT_EQ(result.tiling.vTile, 64u);
    EXPECT_EQ(result.tiling.vLoopNum, 1u);
    EXPECT_EQ(result.tiling.lastVTile, 64u);
    EXPECT_GE(result.tiling.headBlockNum, 1u);
    EXPECT_GE(result.tiling.tailBlockNum, 1u);
}

// ==================== 异常用例 ====================
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_attr_vocab_end_le_start)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 20, 10)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_logits_wrong_dtype)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_INT32, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_logits_wrong_dims_1d)
{
    auto shapes = MakeShapes3({32}, 32, 32);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_logits_N_out_of_upper)
{
    auto shapes = MakeShapes3({32769, 16}, 32769, 32769);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 16)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_logits_V_out_of_lower)
{
    auto shapes = MakeShapes3({1, 8}, 1, 1);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 8)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_logits_V_not_aligned)
{
    auto shapes = MakeShapes3({1, 17}, 1, 1);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 17)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_logits_vocab_mismatch)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 1, 32)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_target_wrong_dtype)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_target_wrong_elems)
{
    auto shapes = MakeShapes3({4, 32}, 3, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_globalmax_wrong_dtype)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_globalmax_dtype_mismatch)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_BF16, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_globalmax_wrong_elems)
{
    auto shapes = MakeShapes3({4, 32}, 4, 3);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_out_predicted_dtype)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(RunTiling(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                        ge::DT_INT32, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT32, 0, 32)
                  .status,
              ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_out_offset_dtype)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(RunTiling(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, 0, 32)
                  .status,
              ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_out_mask_dtype)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(RunTiling(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
                  .status,
              ge::GRAPH_FAILED);
}

// ==================== TilingPrepare（tilingParse）阶段校验 ====================
// 仅执行 TilingPrepareForCrossEntropySumExpAndIndexLogit，返回 compileInfo 填充结果
// 注入 UB_SIZE 异常（0/缺失）时应走 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON 失败分支
static ge::graphStatus RunTilingPrepare(const std::string& compileInfoString, uint64_t& totalCoreNum,
                                        int64_t& ubSizePlatForm)
{
    const std::string opType("CrossEntropySumExpAndIndexLogit");
    const auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    if (opImpl == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tilingParseFunc = opImpl->tiling_parse;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    CrossEntropySumExpAndIndexLogitCompileInfo compileInfo;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs(
                                {const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto* parseContext = kernelHolder.GetContext<gert::TilingParseContext>();
    if (parseContext->GetPlatformInfo() == nullptr || !parseContext->GetPlatformInfo()->Init()) {
        return ge::GRAPH_FAILED;
    }
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus status = tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>());
    totalCoreNum = static_cast<uint64_t>(compileInfo.totalCoreNum);
    ubSizePlatForm = static_cast<int64_t>(compileInfo.ubSizePlatForm);
    return status;
}

// 平台信息正常：TilingPrepare 成功，compileInfo 正确填充（coreNum=64、ubSize=UB_SIZE）
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_tiling_prepare_success)
{
    const std::string normalInfo = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                        "Intrinsic_fix_pipe_l0c2out": false,
                                                        "Intrinsic_data_move_l12ub": true,
                                                        "Intrinsic_data_move_l0c2ub": true,
                                                        "Intrinsic_data_move_out2l1_nd2nz": false,
                                                        "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                        "CORE_NUM": 64}})";
    uint64_t totalCoreNum = 0;
    int64_t ubSizePlatForm = -1;
    ASSERT_EQ(RunTilingPrepare(normalInfo, totalCoreNum, ubSizePlatForm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(totalCoreNum, 64u);
    EXPECT_EQ(ubSizePlatForm, 253952);
}

// 平台信息异常：UB_SIZE=0 时 ubSizePlatForm<=0，TilingPrepare 走
// OP_LOGE_FOR_INVALID_VALUE_WITH_REASON 分支返回 GRAPH_FAILED（回归本提交的错误日志增强路径）
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_tiling_prepare_ub_size_invalid)
{
    const std::string invalidInfo = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                        "Intrinsic_fix_pipe_l0c2out": false,
                                                        "Intrinsic_data_move_l12ub": true,
                                                        "Intrinsic_data_move_l0c2ub": true,
                                                        "Intrinsic_data_move_out2l1_nd2nz": false,
                                                        "UB_SIZE": 0, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                        "CORE_NUM": 64}})";
    uint64_t totalCoreNum = 0;
    int64_t ubSizePlatForm = -1;
    EXPECT_EQ(RunTilingPrepare(invalidInfo, totalCoreNum, ubSizePlatForm), ge::GRAPH_FAILED);
}

// 平台信息缺失 UB_SIZE 字段：GetCoreMemSize 无法取到有效值，同样应失败返回
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_tiling_prepare_ub_size_missing)
{
    const std::string missingInfo = R"({"hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                                                        "Intrinsic_fix_pipe_l0c2out": false,
                                                        "Intrinsic_data_move_l12ub": true,
                                                        "Intrinsic_data_move_l0c2ub": true,
                                                        "Intrinsic_data_move_out2l1_nd2nz": false,
                                                        "L2_SIZE": 33554432, "L1_SIZE": 524288,
                                                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                                                        "CORE_NUM": 64}})";
    uint64_t totalCoreNum = 0;
    int64_t ubSizePlatForm = -1;
    EXPECT_EQ(RunTilingPrepare(missingInfo, totalCoreNum, ubSizePlatForm), ge::GRAPH_FAILED);
}

// ==================== 空 tensor 校验 ====================
// logits 第一维为 0（N=0 空 tensor）：tiling 显式校验拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_logits_empty_tensor)
{
    auto shapes = MakeShapes3({0, 32}, 0, 0);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

// logits 最后一维为 0（V_local=0 空 tensor）：tiling 显式校验拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_logits_V_empty_tensor)
{
    auto shapes = MakeShapes3({4, 0}, 4, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 0)
            .status,
        ge::GRAPH_FAILED);
}

// target 为空 tensor（元素数 0）：tiling 显式校验拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_target_empty_tensor)
{
    auto shapes = MakeShapes3({4, 32}, 0, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

// global_logits_max 为空 tensor（元素数 0）：tiling 显式校验拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_globalmax_empty_tensor)
{
    auto shapes = MakeShapes3({4, 32}, 4, 0);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

// ==================== 出参 shape 校验（出参与参考 shape 不一致时 kernel 仍按 N 写回会越界写显存）====================
// 5 个出参逐个构造异常 shape（每次仅 1 个出参异常，其余合法），确保每个出参的校验都被独立覆盖
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_output_shape_smaller_than_target)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    const vector<int64_t> outOverride = {2};
    EXPECT_EQ(RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0,
                             32, 0, &outOverride)
                  .status,
              ge::GRAPH_FAILED);
}

TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_output_shape_equal_target)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    const vector<int64_t> outOverride = {4};
    auto result = RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                                 0, 32, 0, &outOverride);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tiling.N, 4u);
}

// sum_exp_logits(1) 小于 target
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_output_sumexp_shape_smaller_than_target)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    const vector<int64_t> outOverride = {2};
    EXPECT_EQ(RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0,
                             32, 1, &outOverride)
                  .status,
              ge::GRAPH_FAILED);
}

// exp_logits(2) 与 logits 不一致
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_output_exp_shape_mismatch_logits)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    const vector<int64_t> outOverride = {4, 16};
    EXPECT_EQ(RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0,
                             32, 2, &outOverride)
                  .status,
              ge::GRAPH_FAILED);
}

// target_offset(3) 小于 target
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_output_offset_shape_smaller_than_target)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    const vector<int64_t> outOverride = {2};
    EXPECT_EQ(RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0,
                             32, 3, &outOverride)
                  .status,
              ge::GRAPH_FAILED);
}

// target_mask(4) 小于 target
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_output_mask_shape_smaller_than_target)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    const vector<int64_t> outOverride = {2};
    EXPECT_EQ(RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0,
                             32, 4, &outOverride)
                  .status,
              ge::GRAPH_FAILED);
}

// 元素数相同但维度不同：target [2,4] / predicted [8] → 拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_output_shape_same_numel_diff_dims)
{
    auto shapes = MakeShapes3Dims({2, 4, 32}, {2, 4}, {2, 4});
    const vector<int64_t> outOverride = {8};
    EXPECT_EQ(RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0,
                             32, 0, &outOverride)
                  .status,
              ge::GRAPH_FAILED);
}

// 出参大于 target：target [4] / predicted [8] → 拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_output_shape_larger_than_target)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    const vector<int64_t> outOverride = {8};
    EXPECT_EQ(RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0,
                             32, 0, &outOverride)
                  .status,
              ge::GRAPH_FAILED);
}

// ==================== vocab_start_index < 0 校验 ====================
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_attr_vocab_start_negative)
{
    auto shapes = MakeShapes3({4, 32}, 4, 4);
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, -8, 24)
            .status,
        ge::GRAPH_FAILED);
}

// ==================== target / global_logits_max 逐维 shape 校验 ====================
// 3D 合法输入：logits [2,4,32] / target [2,4] / gmax [2,4] → 通过，逐维校验不误伤
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_fp32_3d_target_2d)
{
    auto shapes = MakeShapes3Dims({2, 4, 32}, {2, 4}, {2, 4});
    auto result = RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                                 0, 32);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tiling.N, 8u);
    EXPECT_EQ(result.blockDim, 8u);
}

// 元素数一致但维度不一致：logits [2,4,32]（N=8）/ target [8] → 拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_target_shape_dim_mismatch)
{
    auto shapes = MakeShapes3Dims({2, 4, 32}, {8}, {2, 4});
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

// 元素数一致但维度不一致：target [2,4] 匹配 logits，gmax [8] → 拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_globalmax_shape_dim_mismatch)
{
    auto shapes = MakeShapes3Dims({2, 4, 32}, {2, 4}, {8});
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

// ==================== target / global_logits_max 按 OriginShape 校验（Origin != Storage）====================
// target Origin [2,4] 与 logits 匹配、Storage [8] 不同 → 通过（校验读 Origin 不读 Storage）
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_target_origin_ok_storage_diff_accepted)
{
    auto shapes = MakeShapes3Dims({2, 4, 32}, {2, 4}, {2, 4});
    shapes.target = MakeStorageShape({2, 4}, {8});
    auto result = RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                                 0, 32);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tiling.N, 8u);
}

// target Origin [8] 与 logits 不匹配、Storage [2,4] 恰好匹配 → 拒绝（误用 StorageShape 会漏判）
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_target_origin_bad_storage_same_rejected)
{
    auto shapes = MakeShapes3Dims({2, 4, 32}, {2, 4}, {2, 4});
    shapes.target = MakeStorageShape({8}, {2, 4});
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}

// gmax Origin [2,4] 与 target 匹配、Storage [8] 不同 → 通过
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_gmax_origin_ok_storage_diff_accepted)
{
    auto shapes = MakeShapes3Dims({2, 4, 32}, {2, 4}, {2, 4});
    shapes.gmax = MakeStorageShape({2, 4}, {8});
    auto result = RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT,
                                 0, 32);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tiling.N, 8u);
}

// gmax Origin [8] 与 target 不匹配、Storage [2,4] 恰好匹配 → 拒绝
TEST_F(CrossEntropySumExpAndIndexLogitTilingArch35, ce_gmax_origin_bad_storage_same_rejected)
{
    auto shapes = MakeShapes3Dims({2, 4, 32}, {2, 4}, {2, 4});
    shapes.gmax = MakeStorageShape({8}, {2, 4});
    EXPECT_EQ(
        RunTilingValid(&shapes.logits, &shapes.target, &shapes.gmax, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT, 0, 32)
            .status,
        ge::GRAPH_FAILED);
}
