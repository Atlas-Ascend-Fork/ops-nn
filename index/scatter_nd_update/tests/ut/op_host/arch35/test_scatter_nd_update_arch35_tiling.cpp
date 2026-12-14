/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_scatter_nd_update_arch35_tiling.cpp
 * \brief ScatterNdUpdate arch35 tiling ut，重点覆盖 960DT hifloat4 的 int8 单位换算
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "base/err_msg.h"
#include "base/err_mgr.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/scatter_nd_update_tiling_regbase.h"

class ScatterNdUpdateArch35TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ScatterNdUpdateArch35TilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ScatterNdUpdateArch35TilingTest TearDown" << std::endl; }
};

// ---------------------------------------------------------------------------
// 错误码负向UT：覆盖平台资源异常的内部首报和外部参数校验，
// 14073/14075 外层透传（下层已结构化首报，外层 WITHOUT_REPORT 不重复上报）。
// 断言口径：公开返回值 GRAPH_FAILED + ErrorManager 正式首报（GetErrMgrRawErrorMessages）
//          + 消息关键内容 + 同一路径首错唯一（仅 1 条上报）。
// ---------------------------------------------------------------------------
static std::vector<error_message::ErrMsgRawItem> PopRawErrorMessages()
{
    return error_message::GetErrMgrRawErrorMessages();
}

static void ClearRawErrorMessages() { (void)error_message::GetErrMgrRawErrorMessages(); }

static void DumpRawErrorMessages(const std::vector<error_message::ErrMsgRawItem>& items)
{
    for (const auto& item : items) {
        std::cout << "[ut-dump] error_id=" << item.error_id.get() << " message=" << item.error_message.get()
                  << std::endl;
    }
}

namespace {
struct ScatterTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    ScatterNdUpdateRegBaseTilingData tilingData{};
};

// 构造 var/indices/updates 均连续的 tiling 上下文并执行 tiling；
// npuArch 非空时通过 version res 模拟指定平台（"9201" 表示 960DT）；
// ubSize 可覆盖平台 UB_SIZE（默认 196608），用于平台值负向用例；
// updatesDtype 可覆盖 updates 输入 dtype（默认 DT_UNDEFINED 表示与 var 一致），用于 dtype 不匹配负向用例
static ScatterTilingResult RunScatterNdUpdateTiling(const std::vector<int64_t>& varShape, ge::DataType varDtype,
                                                    const std::vector<int64_t>& indicesShape, ge::DataType indicesDtype,
                                                    const std::vector<int64_t>& updatesShape,
                                                    const std::string& npuArch = "", int32_t deterministic = 0,
                                                    uint32_t ubSize = 196608U,
                                                    ge::DataType updatesDtype = ge::DT_UNDEFINED)
{
    const ge::DataType effectiveUpdatesDtype = (updatesDtype == ge::DT_UNDEFINED) ? varDtype : updatesDtype;
    ScatterTilingResult result;
    std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 40}
    })";
    if (ubSize != 196608U) {
        const std::string from = "\"UB_SIZE\": 196608";
        const std::string to = "\"UB_SIZE\": " + std::to_string(ubSize);
        size_t pos = compileInfoString.find(from);
        if (pos != std::string::npos) {
            compileInfoString.replace(pos, from.size(), to);
        }
    }
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend960DT"}};
    if (!npuArch.empty()) {
        socVersionInfos["NpuArch"] = npuArch;
    }
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::ScatterNdUpdateCompileInfo compileInfo;

    std::string opType("ScatterNdUpdate");
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()) == nullptr) {
        std::cout << "ScatterNdUpdate op impl not registered" << std::endl;
        return result;
    }
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto parseHolder = gert::KernelRunContextFaker()
                           .KernelIONum(3, 1)
                           .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platformInfo)})
                           .Outputs({&compileInfo})
                           .Build();
    auto parseContext = parseHolder.GetContext<gert::TilingParseContext>();
    parseContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    parseContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parseContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parseContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    if (tilingParseFunc(parseHolder.GetContext<gert::KernelContext>()) != ge::GRAPH_SUCCESS) {
        std::cout << "ScatterNdUpdate tiling parse failed" << std::endl;
        return result;
    }

    auto MakeShape = [](const std::vector<int64_t>& dims) {
        gert::StorageShape shape;
        for (auto d : dims) {
            shape.MutableOriginShape().AppendDim(d);
            shape.MutableStorageShape().AppendDim(d);
        }
        return shape;
    };
    gert::StorageShape varStorage = MakeShape(varShape);
    gert::StorageShape indicesStorage = MakeShape(indicesShape);
    gert::StorageShape updatesStorage = MakeShape(updatesShape);

    gert::Tensor varTensor(varStorage, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::kFollowing,
                           varDtype, nullptr);
    gert::Tensor indicesTensor(indicesStorage, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::kFollowing,
                               indicesDtype, nullptr);
    gert::Tensor updatesTensor(updatesStorage, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::kFollowing,
                               effectiveUpdatesDtype, nullptr);

    auto tilingDataHolder = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1}, {1})
                      .InputShapes({&varStorage, &indicesStorage, &updatesStorage})
                      .InputTensors({&varTensor, &indicesTensor, &updatesTensor})
                      .OutputShapes({&varStorage})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, indicesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, effectiveUpdatesDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, varDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(tilingDataHolder.get())
                      .Workspace(wsSize)
                      .DeterministicInfo(deterministic)
                      .Build();
    auto tilingContext = holder.GetContext<gert::TilingContext>();
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    result.status = tilingFunc(tilingContext);
    if (result.status != ge::GRAPH_SUCCESS) {
        return result;
    }
    auto* tilingData = reinterpret_cast<const ScatterNdUpdateRegBaseTilingData*>(
        tilingContext->GetRawTilingData()->GetData());
    result.tilingData = *tilingData;
    return result;
}
} // namespace

// 960DT hif4 单索引轴场景：afterAxis/outputStorageShapeSize/strideList 均换算为 int8 单位
TEST_F(ScatterNdUpdateArch35TilingTest, Hif4ContiguousRank1UnitsConvertedToInt8)
{
    auto result = RunScatterNdUpdateTiling({4, 8}, ge::DT_HIFLOAT4, {3, 1}, ge::DT_INT32, {3, 8}, "9201");
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    // var[4,8] hif4：32 个 hif4 元素 = 16 个 int8；afterAxis 8 hif4 -> 4 int8；stride[0] 8 hif4 -> 4 int8
    EXPECT_EQ(result.tilingData.afterAxis, 4);
    EXPECT_EQ(result.tilingData.sliceSize, 4UL);
    EXPECT_EQ(result.tilingData.outputStorageShapeSize, 16UL);
    EXPECT_EQ(result.tilingData.strideList[0], 4UL);
    EXPECT_EQ(result.tilingData.strideList[1], 0UL); // 尾轴 stride 1/2 取整为 0，kernel 不使用该维
    EXPECT_EQ(result.tilingData.varInAxis, 4);       // 行数不随 dtype 单位换算变化
    EXPECT_EQ(result.tilingData.indicesAxis, 3);
    EXPECT_EQ(result.tilingData.IsContiguous, 1);
}

// 960DT hif4 多索引轴场景：rank=2 时索引轴 stride 同步折半，flat 偏移与 yGm_[int8] 单位一致
TEST_F(ScatterNdUpdateArch35TilingTest, Hif4ContiguousRank2UnitsConvertedToInt8)
{
    auto result = RunScatterNdUpdateTiling({4, 6, 8}, ge::DT_HIFLOAT4, {2, 3, 2}, ge::DT_INT64, {2, 3, 8}, "9201");
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    // stride 原始 hif4 单位为 [48, 8, 1]，折半后 [24, 4, 0]；var 共 192 hif4 -> 96 int8
    EXPECT_EQ(result.tilingData.afterAxis, 4);
    EXPECT_EQ(result.tilingData.outputStorageShapeSize, 96UL);
    EXPECT_EQ(result.tilingData.strideList[0], 24UL);
    EXPECT_EQ(result.tilingData.strideList[1], 4UL);
    EXPECT_EQ(result.tilingData.strideList[2], 0UL);
    EXPECT_EQ(result.tilingData.varInAxis, 24); // 4 * 6 行
    EXPECT_EQ(result.tilingData.indicesAxis, 6);
}

// 对照场景：同 shape 的 fp16 输入不做任何折半，验证非 hif4 路径不受影响
TEST_F(ScatterNdUpdateArch35TilingTest, Float16ContiguousUnitsUnchanged)
{
    auto result = RunScatterNdUpdateTiling({4, 8}, ge::DT_FLOAT16, {3, 1}, ge::DT_INT32, {3, 8}, "9201");
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.afterAxis, 8);
    EXPECT_EQ(result.tilingData.sliceSize, 8UL);
    EXPECT_EQ(result.tilingData.outputStorageShapeSize, 32UL);
    EXPECT_EQ(result.tilingData.strideList[0], 8UL);
    EXPECT_EQ(result.tilingData.strideList[1], 1UL);
    EXPECT_EQ(result.tilingData.varInAxis, 4);
}

// 960DT hif4 每行元素数为奇数时直接报错，不进行换算
TEST_F(ScatterNdUpdateArch35TilingTest, Hif4OddAfterAxisRejected)
{
    auto result = RunScatterNdUpdateTiling({4, 7}, ge::DT_HIFLOAT4, {3, 1}, ge::DT_INT32, {3, 7}, "9201");
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

// （非 SIMT 平台）未适配确定性：tiling 直接拒绝，避免下发无可用 kernel 模板的配置
TEST_F(ScatterNdUpdateArch35TilingTest, DeterministicOnNonSimtPlatformRejected)
{
    auto result = RunScatterNdUpdateTiling({8, 4}, ge::DT_FLOAT, {3, 1}, ge::DT_INT32, {3, 4}, "5162", 1);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
}

// 非确定性：窄行（4 * 4B < 128B）强制走 SIMD 非确定性模板，并禁用 SIMT 排序分支
TEST_F(ScatterNdUpdateArch35TilingTest, NonDeterministicOnNonSimtPlatformForcesSimd)
{
    auto result = RunScatterNdUpdateTiling({8, 4}, ge::DT_FLOAT, {3, 1}, ge::DT_INT32, {3, 4}, "5162", 0);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.isDeterminstic, 0);
    EXPECT_EQ(result.tilingData.isSimdNonDeterminstic, 1);
    EXPECT_EQ(result.tilingData.isSimtWithSort, 0);
}

// ---------------------------------------------------------------------------
// 错误码负向用例（首错唯一）
// ---------------------------------------------------------------------------

// Mock a platform UB size smaller than the DCache reservation.
TEST_F(ScatterNdUpdateArch35TilingTest, TilingUbSizeBelowDcacheReportsEz9999)
{
    ClearRawErrorMessages();
    auto result = RunScatterNdUpdateTiling({4, 8}, ge::DT_FLOAT, {3, 1}, ge::DT_INT32, {3, 8}, "9201", 0, 16384U);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 首错唯一
    EXPECT_STREQ(errs[0].error_id.get(), "EZ9999");
    EXPECT_NE(std::string(errs[0].error_message.get()).find("DCache reservation of 32768 bytes"), std::string::npos);
    EXPECT_NE(std::string(errs[0].error_message.get()).find("16384 bytes"), std::string::npos);
}

// var 形状元素数为 0：下层 ValidateVarInfo 首报 EZ0015，外层仅日志透传不重复上报（14073）
TEST_F(ScatterNdUpdateArch35TilingTest, VarShapeSizeZeroSingleFirstError)
{
    ClearRawErrorMessages();
    auto result = RunScatterNdUpdateTiling({0, 8}, ge::DT_FLOAT, {3, 1}, ge::DT_INT32, {3, 8});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 下层结构化首报唯一，外层 WITHOUT_REPORT 不追加内部泛化码
    EXPECT_STREQ(errs[0].error_id.get(), "EZ0015");
    EXPECT_NE(std::string(errs[0].error_message.get()).find("var"), std::string::npos);
}

// indices 索引维度 rankSize 越界 [1,8]：下层 ValidateIndicesInfo 首报 EZ0026，外层仅日志透传（14075）
// （rank上限已放开到8对齐A2/A3，此处用9保持越界语义）
TEST_F(ScatterNdUpdateArch35TilingTest, IndicesRankSizeOutOfRangeSingleFirstError)
{
    ClearRawErrorMessages();
    auto result = RunScatterNdUpdateTiling({4, 8}, ge::DT_FLOAT, {2, 9}, ge::DT_INT32, {2, 8});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 下层结构化首报唯一，外层 WITHOUT_REPORT 不追加内部泛化码
    EXPECT_STREQ(errs[0].error_id.get(), "EZ0026");
    EXPECT_NE(std::string(errs[0].error_message.get()).find("rankSize"), std::string::npos);
}

// updates 与 var dtype 不一致：下层 ValidateUpdatesInfo 首报 EZ0021，外层仅日志透传
TEST_F(ScatterNdUpdateArch35TilingTest, UpdatesDtypeMismatchSingleFirstError)
{
    ClearRawErrorMessages();
    auto result = RunScatterNdUpdateTiling({4, 8}, ge::DT_FLOAT, {3, 1}, ge::DT_INT32, {3, 8}, "9201", 0, 196608U,
                                           ge::DT_FLOAT16);
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 下层结构化首报唯一，外层 WITHOUT_REPORT 不追加内部泛化码
    EXPECT_STREQ(errs[0].error_id.get(), "EZ0021");
    EXPECT_NE(std::string(errs[0].error_message.get()).find("updates"), std::string::npos);
}

// var 维度数小于 indices rankSize：下层 CalculateDerivedParams 首报 EZ0012，外层仅日志透传
TEST_F(ScatterNdUpdateArch35TilingTest, VarRankLessThanIndicesRankSingleFirstError)
{
    ClearRawErrorMessages();
    auto result = RunScatterNdUpdateTiling({4, 8}, ge::DT_FLOAT, {2, 3}, ge::DT_INT32, {2, 8});
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL); // 下层结构化首报唯一，外层 WITHOUT_REPORT 不追加内部泛化码
    EXPECT_STREQ(errs[0].error_id.get(), "EZ0012");
    EXPECT_NE(std::string(errs[0].error_message.get()).find("var"), std::string::npos);
}

// ---------------------------------------------------------------------------
// indices rank=8（K == var.rank，元素级更新）支持：对齐 A2/A3（arch32）能力面。
// 此前 RANK_MAX_VALUE=7 拦截，kernel 侧 strideList/outPutShape 均为 8 槽设计，放开后无结构障碍。
// var 各维取互不相同的尺寸 (2,3,2,4,3,2,3,2)，使各维 stride 互不相同，
// 以区分逐维 shape/stride 计算（各维全相等时错误的维度顺序会得到相同数值）。
// ---------------------------------------------------------------------------

// 目标用例复刻：indices=(1,8)、updates=(1,)，元素级更新，tiling 全参量自洽
TEST_F(ScatterNdUpdateArch35TilingTest, IndicesRankSizeEightElementUpdateSupported)
{
    auto result = RunScatterNdUpdateTiling({2, 3, 2, 4, 3, 2, 3, 2}, ge::DT_FLOAT16, {1, 8}, ge::DT_INT32, {1});
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.rankSize, 8U);
    EXPECT_EQ(result.tilingData.indexRankSize, 8);
    EXPECT_EQ(result.tilingData.indicesAxis, 1); // indiceShapeSize(8) / rankSize(8)
    EXPECT_EQ(result.tilingData.afterAxis, 1);   // updateShapeSize(1) / indicesAxis(1)，元素级更新
    EXPECT_EQ(result.tilingData.sliceSize, 1UL);
    EXPECT_EQ(result.tilingData.varInAxis, 1728); // outputShapeSize(1728) / afterAxis(1)
    EXPECT_EQ(result.tilingData.outputStorageShapeSize, 1728UL);
    EXPECT_EQ(result.tilingData.IsContiguous, 1);
    // strideList 为 var 8 维行主序 stride，各维互不相同
    const uint64_t expectShape[8] = {2, 3, 2, 4, 3, 2, 3, 2};
    const uint64_t expectStride[8] = {864, 288, 144, 36, 12, 6, 2, 1};
    for (int32_t i = 0; i < 8; i++) {
        EXPECT_EQ(result.tilingData.outPutShape[i], expectShape[i]);
        EXPECT_EQ(result.tilingData.strideList[i], expectStride[i]);
    }
}

// rank=8 多行场景：indices=(640,8)、updates=(640,)，int64 索引
TEST_F(ScatterNdUpdateArch35TilingTest, IndicesRankSizeEightMultiRowSupported)
{
    auto result = RunScatterNdUpdateTiling({2, 3, 2, 4, 3, 2, 3, 2}, ge::DT_FLOAT16, {640, 8}, ge::DT_INT64, {640});
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.rankSize, 8U);
    EXPECT_EQ(result.tilingData.indicesAxis, 640); // indiceShapeSize(5120) / rankSize(8)
    EXPECT_EQ(result.tilingData.afterAxis, 1);
    EXPECT_EQ(result.tilingData.sliceSize, 1UL);
    EXPECT_EQ(result.tilingData.varInAxis, 1728);
    EXPECT_EQ(result.tilingData.outputStorageShapeSize, 1728UL);
    EXPECT_EQ(result.tilingData.strideList[0], 864UL); // 首维 stride = 其余各维乘积
    EXPECT_EQ(result.tilingData.strideList[7], 1UL);
}

// 回归对照：rank=7（原上限）行为不变，var 尾轴切片 (2,)
TEST_F(ScatterNdUpdateArch35TilingTest, IndicesRankSizeSevenStillSupported)
{
    auto result = RunScatterNdUpdateTiling({2, 3, 2, 4, 3, 2, 3, 2}, ge::DT_FLOAT16, {3, 7}, ge::DT_INT32, {3, 2});
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingData.rankSize, 7U);
    EXPECT_EQ(result.tilingData.indicesAxis, 3);
    EXPECT_EQ(result.tilingData.afterAxis, 2); // var 尾轴切片 (2,)
    EXPECT_EQ(result.tilingData.sliceSize, 2UL);
    EXPECT_EQ(result.tilingData.varInAxis, 864); // outputShapeSize(1728) / afterAxis(2)
    // rank=7 时前 7 维为索引轴，stride 为 var 的行主序 stride
    const uint64_t expectStride[7] = {864, 288, 144, 36, 12, 6, 2};
    for (int32_t i = 0; i < 7; i++) {
        EXPECT_EQ(result.tilingData.strideList[i], expectStride[i]);
    }
}

TEST_F(ScatterNdUpdateArch35TilingTest, UnsupportedUpdateDtypeSingleFirstError)
{
    ClearRawErrorMessages();
    auto result = RunScatterNdUpdateTiling({4, 8}, ge::DT_STRING, {3, 1}, ge::DT_INT32, {3, 8}, "9201");
    EXPECT_EQ(result.status, ge::GRAPH_FAILED);
    auto errs = PopRawErrorMessages();
    DumpRawErrorMessages(errs);
    ASSERT_EQ(errs.size(), 1UL);
    EXPECT_STREQ(errs[0].error_id.get(), "EZ0026");
    EXPECT_NE(std::string(errs[0].error_message.get()).find("updateDtype"), std::string::npos);
}

TEST_F(ScatterNdUpdateArch35TilingTest, reports_which_updates_dimension_violates_the_shape_contract)
{
    const std::pair<std::vector<int64_t>, const char*> cases[] = {
        {{3}, "updates rank must be 2"},
        {{3, 7}, "must equal var dimension 1"},
        {{2, 8}, "must equal indices dimension 0"},
    };
    for (const auto& [updates, expected] : cases) {
        SCOPED_TRACE(expected);
        ClearRawErrorMessages();
        const auto result = RunScatterNdUpdateTiling({4, 8}, ge::DT_FLOAT, {3, 1}, ge::DT_INT32, updates, "3510");
        EXPECT_EQ(result.status, ge::GRAPH_FAILED);
        const auto reports = PopRawErrorMessages();
        ASSERT_EQ(reports.size(), 1U);
        ASSERT_NE(reports.front().error_message, nullptr);
        EXPECT_NE(std::string(reports.front().error_message.get()).find(expected), std::string::npos);
    }
}
