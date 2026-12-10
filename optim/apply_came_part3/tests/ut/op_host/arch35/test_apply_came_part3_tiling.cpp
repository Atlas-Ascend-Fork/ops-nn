/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "../../../../op_host/arch35/apply_came_part3_tiling_arch35.h"

namespace ApplyCamePart3TilingUT {
namespace {
constexpr uint64_t kUbSize = 248UL * 1024UL;
constexpr uint64_t kCoreNum = 48UL;
constexpr uint64_t kTilingDataSize = 4096UL;
constexpr size_t kSystemWorkspaceSize = 16UL * 1024UL * 1024UL;
constexpr size_t kFp32PerDataBlock = 8UL;
constexpr size_t kDetWorkspaceBytes = (static_cast<size_t>(optiling::APPLY_CAME_PART3_MAX_SYNC_CORE_COUNT) + 1UL) *
                                      kFp32PerDataBlock * sizeof(int32_t);

struct TilingResult {
    TilingInfo info;
    optiling::ApplyCamePart3TilingData data;
};

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

TilingResult RunTiling(int64_t n, int64_t m, ge::DataType momentType, bool useFirstMoment)
{
    const gert::StorageShape matrix = MakeStorageShape({n, m});
    const gert::StorageShape scalar = MakeStorageShape({1});
    const gert::StorageShape globalShape = MakeStorageShape({2});
    const gert::StorageShape sumR = MakeStorageShape({n});
    const gert::StorageShape sumC = MakeStorageShape({m});
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        {matrix, ge::DT_FLOAT, ge::FORMAT_ND},      {matrix, momentType, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND},      {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND},      {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
        {globalShape, ge::DT_INT64, ge::FORMAT_ND},
    };
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        {matrix, momentType, ge::FORMAT_ND},
        {sumR, ge::DT_FLOAT, ge::FORMAT_ND},
        {sumC, ge::DT_FLOAT, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"use_first_moment", Ops::NN::AnyValue::CreateFrom<bool>(useFirstMoment)},
    };
    optiling::ApplyCamePart3CompileInfo compileInfo{static_cast<int32_t>(kCoreNum), kUbSize};
    gert::TilingContextPara para("ApplyCamePart3", inputs, outputs, attrs, &compileInfo, kCoreNum, kUbSize,
                                 kTilingDataSize);

    TilingResult result;
    EXPECT_TRUE(ExecuteTiling(para, result.info));
    EXPECT_EQ(result.info.tilingKey, 0);
    EXPECT_EQ(result.info.tilingDataSize, sizeof(result.data));
    if (result.info.tilingDataSize == sizeof(result.data)) {
        std::memcpy(&result.data, result.info.tilingData.get(), sizeof(result.data));
    }
    return result;
}

bool RunInvalidTiling(const std::vector<int64_t>& matrixDims, const std::vector<int64_t>& scalarDims,
                      const std::vector<int64_t>& globalShapeDims, uint64_t coreNum = kCoreNum)
{
    const gert::StorageShape matrix = MakeStorageShape(matrixDims);
    const gert::StorageShape scalar = MakeStorageShape(scalarDims);
    const gert::StorageShape globalShape = MakeStorageShape(globalShapeDims);
    const gert::StorageShape sumR = MakeStorageShape({1});
    const gert::StorageShape sumC = MakeStorageShape({1});
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        {matrix, ge::DT_FLOAT, ge::FORMAT_ND},      {matrix, ge::DT_FLOAT, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND},      {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND},      {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
        {globalShape, ge::DT_INT64, ge::FORMAT_ND},
    };
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        {matrix, ge::DT_FLOAT, ge::FORMAT_ND},
        {sumR, ge::DT_FLOAT, ge::FORMAT_ND},
        {sumC, ge::DT_FLOAT, ge::FORMAT_ND},
        {MakeStorageShape({1}), ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"use_first_moment", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };
    optiling::ApplyCamePart3CompileInfo compileInfo{static_cast<int32_t>(coreNum), kUbSize};
    gert::TilingContextPara para("ApplyCamePart3", inputs, outputs, attrs, &compileInfo, coreNum, kUbSize,
                                 kTilingDataSize);
    TilingInfo info;
    return ExecuteTiling(para, info);
}

int64_t DivCeil(int64_t value, int64_t factor) { return value / factor + (value % factor == 0 ? 0 : 1); }

size_t ExpectedWorkspaceSize(const optiling::ApplyCamePart3TilingData& data)
{
    const size_t rOneCoreBlocks = static_cast<size_t>(DivCeil(data.rNumCalc, data.baseN));
    const int64_t rTailNumCalc = data.curN - data.rNumCalc * (data.rCoreNum - 1);
    const size_t rBlockCount = static_cast<size_t>(data.rCoreNum - 1) * rOneCoreBlocks +
                               static_cast<size_t>(DivCeil(rTailNumCalc, data.baseN));
    const size_t workspaceCElements = rBlockCount * static_cast<size_t>(data.curM);
    const size_t workspaceRElements = static_cast<size_t>(data.usedCoreNum) *
                                      static_cast<size_t>(DivCeil(data.rNumCalc, kFp32PerDataBlock)) *
                                      kFp32PerDataBlock;
    const size_t rcPartialBytes = static_cast<size_t>(data.usedCoreNum) * kFp32PerDataBlock * sizeof(float);
    const size_t mOutStagingBytes = data.mOutDecouple != 0 ?
                                        static_cast<size_t>(data.cCoreNum) * static_cast<size_t>(data.curN) *
                                            static_cast<size_t>(data.cNumCalc) * sizeof(float) :
                                        0UL;
    return kSystemWorkspaceSize + kDetWorkspaceBytes + 2UL * (workspaceCElements + workspaceRElements) * sizeof(float) +
           rcPartialBytes + mOutStagingBytes;
}
} // namespace

TEST(ApplyCamePart3Tiling, FixedDetBufferParticipatesInUbBudget)
{
    const auto result = RunTiling(1, 1577, ge::DT_FLOAT, true);
    // curN == 1 keeps the m_out write contiguous, so columns stay parallel
    // (M split across column cores) instead of collapsing to a single core.
    EXPECT_GT(result.data.cCoreNum, 1);
    EXPECT_EQ(result.data.baseN, 1);
    EXPECT_EQ(result.data.mOutDecouple, 0);
    ASSERT_EQ(result.info.workspaceSizes.size(), 1U);
    EXPECT_EQ(result.info.workspaceSizes[0], ExpectedWorkspaceSize(result.data));
}

TEST(ApplyCamePart3Tiling, UnalignedRowsKeepColumnParallelWhenWritingFirstMoment)
{
    for (const auto momentType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        constexpr int64_t m = 65;
        // Unaligned row stride + first-moment keeps column parallelism and stages
        // m through the decoupled workspace instead of serializing to one core.
        const auto writeMoment = RunTiling(8, m, momentType, true);
        EXPECT_GT(writeMoment.data.cCoreNum, 1);
        EXPECT_EQ(writeMoment.data.mOutDecouple, 1);
        EXPECT_EQ(writeMoment.data.usedCoreNum, writeMoment.data.rCoreNum * writeMoment.data.cCoreNum);

        const auto preserveMoment = RunTiling(8, m, momentType, false);
        EXPECT_GT(preserveMoment.data.cCoreNum, 1);
        EXPECT_EQ(preserveMoment.data.mOutDecouple, 0);
        EXPECT_EQ(preserveMoment.data.usedCoreNum, preserveMoment.data.rCoreNum * preserveMoment.data.cCoreNum);
    }
}

TEST(ApplyCamePart3Tiling, AlignedRowsRetainColumnParallelism)
{
    for (const auto momentType : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
        const int64_t m = momentType == ge::DT_FLOAT ? 256 : 512;
        for (const bool useFirstMoment : {false, true}) {
            const auto result = RunTiling(1, m, momentType, useFirstMoment);
            EXPECT_GT(result.data.cCoreNum, 1);
            EXPECT_EQ(result.data.usedCoreNum, result.data.cCoreNum);
        }
    }
}

TEST(ApplyCamePart3Tiling, WideShapesUseBoundedTiles)
{
    for (const auto& testCase :
         std::vector<std::pair<int64_t, int64_t>>{{144, 178858}, {1, 28000000}, {2, 28000000}, {1, 103000000}}) {
        const auto result = RunTiling(testCase.first, testCase.second, ge::DT_FLOAT, false);
        EXPECT_GT(result.data.usedCoreNum, 0);
        EXPECT_LE(result.data.usedCoreNum, static_cast<int64_t>(kCoreNum));
        EXPECT_LE(result.data.baseM, 255 * 8);
        EXPECT_GT(result.data.baseN, 0);
        ASSERT_EQ(result.info.workspaceSizes.size(), 1U);
        EXPECT_EQ(result.info.workspaceSizes[0], ExpectedWorkspaceSize(result.data));
    }
}

TEST(ApplyCamePart3Tiling, WorkspaceCUsesFullLogicalRowStride)
{
    const auto oneRow = RunTiling(1, 178858, ge::DT_BF16, false);
    const auto twoRows = RunTiling(2, 178858, ge::DT_BF16, false);
    ASSERT_EQ(oneRow.info.workspaceSizes.size(), 1U);
    ASSERT_EQ(twoRows.info.workspaceSizes.size(), 1U);
    EXPECT_EQ(oneRow.info.workspaceSizes[0], ExpectedWorkspaceSize(oneRow.data));
    EXPECT_EQ(twoRows.info.workspaceSizes[0], ExpectedWorkspaceSize(twoRows.data));

    const size_t oneRowBlocks = static_cast<size_t>(DivCeil(oneRow.data.curN, oneRow.data.baseN));
    const size_t twoRowBlocks = static_cast<size_t>(DivCeil(twoRows.data.curN, twoRows.data.baseN));
    EXPECT_GE(twoRowBlocks, oneRowBlocks);
    EXPECT_GE(twoRows.info.workspaceSizes[0], oneRow.info.workspaceSizes[0]);
}

TEST(ApplyCamePart3Tiling, SupportsDimensionsBeyondInt32WhenTensorBytesAreAddressable)
{
    constexpr int64_t kBeyondInt32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    const auto wide = RunTiling(1, kBeyondInt32, ge::DT_FLOAT, false);
    EXPECT_EQ(wide.data.curM, kBeyondInt32);
    EXPECT_GT(wide.data.cCoreNum, 1);

    const auto tall = RunTiling(kBeyondInt32, 1, ge::DT_FLOAT16, false);
    EXPECT_EQ(tall.data.curN, kBeyondInt32);
    EXPECT_GT(tall.data.rCoreNum, 1);
}

TEST(ApplyCamePart3Tiling, RejectsOnlyWhenFp32TensorByteRangeOverflows)
{
    constexpr int64_t kBeyondInt32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    EXPECT_FALSE(RunInvalidTiling({kBeyondInt32, kBeyondInt32}, {1}, {2}));
}

TEST(ApplyCamePart3Tiling, RejectsCoreCountBeyondSynchronizationCapacity)
{
    constexpr uint64_t excessiveCoreNum = static_cast<uint64_t>(optiling::APPLY_CAME_PART3_MAX_SYNC_CORE_COUNT) + 1UL;
    EXPECT_FALSE(RunInvalidTiling({1, 1}, {1}, {2}, excessiveCoreNum));
}

TEST(ApplyCamePart3Tiling, InvalidShapesReturnGraphFailed)
{
    EXPECT_FALSE(RunInvalidTiling({0, 4}, {1}, {2}));
    EXPECT_FALSE(RunInvalidTiling({4, 0}, {1}, {2}));
    EXPECT_FALSE(RunInvalidTiling({2, 4}, {2}, {2}));
    EXPECT_FALSE(RunInvalidTiling({2, 4}, {1}, {1}));
    EXPECT_FALSE(RunInvalidTiling({2, 4}, {1}, {3}));
}

// ---------------------------------------------------------------------------
// 错误码整改负向用例：CheckInputParams/ParseAttributes 的正式宏分支覆盖。
// u/m dtype 不匹配 -> EZ0021；标量输入 dtype 不符 -> EZ0019；
// global_shape dtype 不符 -> EZ0019。均断言唯一首错与精确字段。
// ---------------------------------------------------------------------------
namespace {
bool RunInvalidDtypeTiling(ge::DataType uType, ge::DataType mType, ge::DataType scalarType,
                           ge::DataType globalShapeType)
{
    const gert::StorageShape matrix = MakeStorageShape({4, 8});
    const gert::StorageShape scalar = MakeStorageShape({1});
    const gert::StorageShape globalShape = MakeStorageShape({2});
    const gert::StorageShape sumR = MakeStorageShape({4});
    const gert::StorageShape sumC = MakeStorageShape({8});
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        {matrix, uType, ge::FORMAT_ND},
        {matrix, mType, ge::FORMAT_ND},
        {scalar, scalarType, ge::FORMAT_ND},
        {scalar, scalarType, ge::FORMAT_ND},
        {scalar, scalarType, ge::FORMAT_ND},
        {scalar, scalarType, ge::FORMAT_ND},
        {globalShape, globalShapeType, ge::FORMAT_ND},
    };
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        {matrix, mType, ge::FORMAT_ND},
        {sumR, ge::DT_FLOAT, ge::FORMAT_ND},
        {sumC, ge::DT_FLOAT, ge::FORMAT_ND},
        {scalar, ge::DT_FLOAT, ge::FORMAT_ND},
    };
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"use_first_moment", Ops::NN::AnyValue::CreateFrom<bool>(false)},
    };
    optiling::ApplyCamePart3CompileInfo compileInfo{static_cast<int32_t>(kCoreNum), kUbSize};
    gert::TilingContextPara para("ApplyCamePart3", inputs, outputs, attrs, &compileInfo, kCoreNum, kUbSize,
                                 kTilingDataSize);
    TilingInfo info;
    return ExecuteTiling(para, info);
}

bool DrainFirstErrorFields(std::string& errorId, std::map<std::string, std::string>& fields)
{
    auto errors = error_message::GetErrMgrRawErrorMessages();
    if (errors.size() != 1U) {
        return false;
    }
    errorId = std::string(errors.front().error_id.get());
    for (size_t i = 0; i < errors.front().args_key.size(); ++i) {
        fields.emplace(std::string(errors.front().args_key[i].get()), std::string(errors.front().args_value[i].get()));
    }
    return true;
}
} // namespace

TEST(ApplyCamePart3Tiling, InvalidUmDtypesReportSingleEz0021)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_FALSE(RunInvalidDtypeTiling(ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT64));
    std::string errorId;
    std::map<std::string, std::string> fields;
    ASSERT_TRUE(DrainFirstErrorFields(errorId, fields));
    EXPECT_EQ(errorId, "EZ0021");
    EXPECT_EQ(fields.at("param_names"), "u, m");
    EXPECT_EQ(fields.at("incorrect_dtypes"), "DT_FLOAT16 and DT_FLOAT");
    EXPECT_EQ(fields.at("reason"), "u must be float32, and m must be float32, float16 or bfloat16");
    EXPECT_FALSE(fields.at("op_name").empty());
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

TEST(ApplyCamePart3Tiling, InvalidScalarDtypeReportsSingleEz0019)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_FALSE(RunInvalidDtypeTiling(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64));
    std::string errorId;
    std::map<std::string, std::string> fields;
    ASSERT_TRUE(DrainFirstErrorFields(errorId, fields));
    EXPECT_EQ(errorId, "EZ0019");
    EXPECT_EQ(fields.at("param_name"), "eps");
    EXPECT_EQ(fields.at("incorrect_dtype"), "DT_INT32");
    EXPECT_EQ(fields.at("correct_dtype"), "DT_FLOAT");
    EXPECT_FALSE(fields.at("op_name").empty());
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

TEST(ApplyCamePart3Tiling, InvalidGlobalShapeDtypeReportsSingleEz0019)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_FALSE(RunInvalidDtypeTiling(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32));
    std::string errorId;
    std::map<std::string, std::string> fields;
    ASSERT_TRUE(DrainFirstErrorFields(errorId, fields));
    EXPECT_EQ(errorId, "EZ0019");
    EXPECT_EQ(fields.at("param_name"), "global_shape");
    EXPECT_EQ(fields.at("incorrect_dtype"), "DT_INT32");
    EXPECT_EQ(fields.at("correct_dtype"), "DT_INT64");
    EXPECT_FALSE(fields.at("op_name").empty());
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// ---------------------------------------------------------------------------
// 错误码整改(批次B)负向用例: global_shape 非 1D×2 时产出 EZ0008 唯一正式首报。
// ---------------------------------------------------------------------------
TEST(ApplyCamePart3Tiling, InvalidGlobalShapeRankReportsSingleEz0009)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    EXPECT_FALSE(RunInvalidTiling({4, 8}, {1}, {2, 2}));
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors.front().error_id, nullptr);
    EXPECT_EQ(std::string(errors.front().error_id.get()), "EZ0009");
    ASSERT_EQ(errors.front().args_key.size(), 4U);
    ASSERT_EQ(errors.front().args_value.size(), 4U);
    std::map<std::string, std::string> actual;
    for (size_t i = 0; i < errors.front().args_key.size(); ++i) {
        ASSERT_NE(errors.front().args_key[i], nullptr);
        ASSERT_NE(errors.front().args_value[i], nullptr);
        EXPECT_TRUE(actual.emplace(errors.front().args_key[i].get(), errors.front().args_value[i].get()).second);
    }
    EXPECT_EQ(actual.at("param_name"), "global_shape");
    EXPECT_EQ(actual.at("incorrect_shape"), "[2, 2]");
    EXPECT_EQ(actual.at("reason"), "The parameter must be a 1-D tensor with exactly 2 elements");
    EXPECT_FALSE(actual.at("op_name").empty());
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

} // namespace ApplyCamePart3TilingUT
