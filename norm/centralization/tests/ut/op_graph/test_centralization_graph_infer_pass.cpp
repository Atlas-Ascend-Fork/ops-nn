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
#include <vector>
#include "exe_graph/runtime/shape.h"
#include "platform/platform_info.h"
#include "../../../op_graph/centralization_proto.h"

namespace {
ge::graphStatus Verify(const ge::TensorDesc& input, const ge::TensorDesc& output)
{
    ge::op::Centralization op("centralization_verify");
    EXPECT_EQ(op.UpdateInputDesc("x", input), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.UpdateOutputDesc("y", output), ge::GRAPH_SUCCESS);
    return op.VerifyAllAttr(true);
}
} // namespace

TEST(CentralizationGraphVerify, AcceptsUnspecifiedOutputForFloat16)
{
    ge::op::Centralization op("centralization_inferred_output");
    const ge::TensorDesc x(ge::Shape({2, 3}), ge::FORMAT_ND, ge::DT_FLOAT16);
    ASSERT_EQ(op.UpdateInputDesc("x", x), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op.VerifyAllAttr(true), ge::GRAPH_SUCCESS);
    EXPECT_EQ(Verify(x, ge::TensorDesc(ge::Shape({2, 3}), ge::FORMAT_ND, ge::DT_UNDEFINED)), ge::GRAPH_SUCCESS);
}

TEST(CentralizationGraphVerify, RejectsUnsupportedInputTypes)
{
    const ge::Shape shape({2, 3});
    const ge::TensorDesc y(shape, ge::FORMAT_ND, ge::DT_UNDEFINED);
    for (auto type : {ge::DT_BF16, ge::DT_BOOL}) {
        EXPECT_NE(Verify(ge::TensorDesc(shape, ge::FORMAT_ND, type), y), ge::GRAPH_SUCCESS);
    }
}

TEST(CentralizationGraphVerify, LeavesDeclaredOutputTypeToInference)
{
    const ge::Shape shape({2, 3});
    const ge::TensorDesc x(shape, ge::FORMAT_ND, ge::DT_FLOAT16);
    for (auto type : {ge::DT_BF16, ge::DT_BOOL, ge::DT_FLOAT}) {
        EXPECT_EQ(Verify(x, ge::TensorDesc(shape, ge::FORMAT_ND, type)), ge::GRAPH_SUCCESS);
    }
}

TEST(CentralizationGraphVerify, RejectsBlockedInputAndOutputFormats)
{
    const ge::Shape shape({2, 3, 4, 6});
    const ge::TensorDesc nd(shape, ge::FORMAT_ND, ge::DT_FLOAT);
    const ge::TensorDesc nz(shape, ge::FORMAT_FRACTAL_NZ, ge::DT_FLOAT);
    EXPECT_NE(Verify(nz, nd), ge::GRAPH_SUCCESS);
    EXPECT_NE(Verify(nd, nz), ge::GRAPH_SUCCESS);
}

TEST(CentralizationGraphVerify, ChecksKnownDimensionsBeforeInference)
{
    const ge::TensorDesc x(ge::Shape({-1, 3}), ge::FORMAT_ND, ge::DT_FLOAT);
    auto verifyShape = [&x](const ge::Shape& shape) {
        return Verify(x, ge::TensorDesc(shape, ge::FORMAT_ND, ge::DT_UNDEFINED));
    };
    EXPECT_EQ(verifyShape(ge::Shape({0, 3})), ge::GRAPH_SUCCESS);
    EXPECT_EQ(verifyShape(ge::Shape({2, -1})), ge::GRAPH_SUCCESS);
    EXPECT_EQ(verifyShape(ge::Shape(ge::UNKNOWN_RANK)), ge::GRAPH_SUCCESS);
    EXPECT_NE(verifyShape(ge::Shape({999})), ge::GRAPH_SUCCESS);
    EXPECT_NE(verifyShape(ge::Shape({2, 4})), ge::GRAPH_SUCCESS);
    const ge::TensorDesc unknown(ge::Shape(ge::UNKNOWN_RANK), ge::FORMAT_ND, ge::DT_FLOAT);
    EXPECT_EQ(Verify(unknown, x), ge::GRAPH_SUCCESS);
}

class CentralizationGraphRuntimeRank : public testing::Test {
protected:
    void SetUp() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        saved_ = manager.opti_compilation_info_;
        // Use the same in-memory target map as the other graph UTs.
        manager.platform_info_map_["CentralizationUT950"].str_info.short_soc_version = "Ascend950";
        manager.platform_info_map_["CentralizationUTA2"].str_info.short_soc_version = "Ascend910B";
    }

    void TearDown() override
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        manager.platform_info_map_.erase("CentralizationUT950");
        manager.platform_info_map_.erase("CentralizationUTA2");
        manager.SetOptionalCompilationInfo(saved_);
    }

    static ge::TensorDesc Input(const std::vector<int64_t>& dims, ge::DataType dtype = ge::DT_FLOAT)
    {
        const ge::Shape shape(dims);
        ge::TensorDesc desc(shape, ge::FORMAT_ND, dtype);
        desc.SetOriginShape(shape);
        return desc;
    }

    void SelectTarget(const char* target, const char* expected)
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        fe::OptionalInfo options{};
        options.soc_version = target;
        manager.SetOptionalCompilationInfo(options);
        fe::PlatformInfo platform{};
        const auto status = manager.GetPlatformInfoWithOutSocVersion(platform, options);
        if (expected == nullptr) {
            ASSERT_NE(status, ge::GRAPH_SUCCESS);
        } else {
            ASSERT_EQ(status, ge::GRAPH_SUCCESS);
            ASSERT_EQ(platform.str_info.short_soc_version, expected);
        }
    }

private:
    fe::OptionalInfo saved_{};
};

TEST_F(CentralizationGraphRuntimeRank, InfersCompleteShapeAndTypeOnAscend950)
{
    SelectTarget("CentralizationUT950", "Ascend950");
    const size_t rank = gert::Shape::kMaxDimNum + 1;
    std::vector<int64_t> dims(rank, 1);
    dims[rank - 2] = 2;
    dims.back() = 3;
    const auto input = Input(dims, ge::DT_FLOAT16);
    ge::op::Centralization op("centralization_full_rank");
    ASSERT_EQ(op.UpdateInputDesc("x", input), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op.InferShapeAndType(), ge::GRAPH_SUCCESS);
    const auto output = op.GetOutputDescByName("y");
    EXPECT_EQ(output.GetShape().GetDims(), dims);
    EXPECT_EQ(output.GetOriginShape().GetDims(), dims);
    EXPECT_EQ(output.GetDataType(), ge::DT_FLOAT16);
    std::vector<int64_t> stored;
    ASSERT_EQ(op.GetAttr("_ctz_full_shape", stored), ge::GRAPH_SUCCESS);
    EXPECT_EQ(stored, dims);
}

TEST_F(CentralizationGraphRuntimeRank, RefreshesShapeWhenInputChanges)
{
    SelectTarget("CentralizationUT950", "Ascend950");
    ge::op::Centralization op("centralization_shape_refresh");
    const size_t rank = gert::Shape::kMaxDimNum + 1;
    op.SetAttr("_ctz_full_shape", std::vector<int64_t>(rank, 37));
    std::vector<int64_t> dims(rank, 1);
    dims.back() = 0;
    auto infer = [&op](const std::vector<int64_t>& input, const std::vector<int64_t>& expected) {
        ASSERT_EQ(op.UpdateInputDesc("x", Input(input)), ge::GRAPH_SUCCESS);
        ASSERT_EQ(op.InferShapeAndType(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), input);
        std::vector<int64_t> stored;
        ASSERT_EQ(op.GetAttr("_ctz_full_shape", stored), ge::GRAPH_SUCCESS);
        EXPECT_EQ(stored, expected);
    };
    infer(dims, dims);
    dims.back() = ge::UNKNOWN_DIM;
    infer(dims, dims);
    infer(ge::UNKNOWN_RANK, ge::UNKNOWN_RANK);
    infer(std::vector<int64_t>(gert::Shape::kMaxDimNum, 1), {});
    infer({2, 3}, {});
}

TEST_F(CentralizationGraphRuntimeRank, InfersFullShapeRangeAndRejectsScalar)
{
    SelectTarget("CentralizationUT950", "Ascend950");
    const size_t rank = gert::Shape::kMaxDimNum + 1;
    std::vector<int64_t> dims(rank, 1);
    dims.back() = ge::UNKNOWN_DIM;
    std::vector<std::pair<int64_t, int64_t>> range(rank, {1, 1});
    range.back() = {0, 3};
    auto input = Input(dims);
    ASSERT_EQ(input.SetShapeRange(range), ge::GRAPH_SUCCESS);
    ge::op::Centralization op("centralization_full_shape_range");
    ASSERT_EQ(op.UpdateInputDesc("x", input), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op.InferShapeAndType(), ge::GRAPH_SUCCESS);
    std::vector<std::pair<int64_t, int64_t>> outputRange;
    ASSERT_EQ(op.GetOutputDescByName("y").GetShapeRange(outputRange), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outputRange, range);
    ASSERT_EQ(op.UpdateInputDesc("x", Input({})), ge::GRAPH_SUCCESS);
    EXPECT_NE(op.InferShapeAndType(), ge::GRAPH_SUCCESS);
}

TEST_F(CentralizationGraphRuntimeRank, VerifiesMetadataWhenInferenceIsSkipped)
{
    SelectTarget("CentralizationUT950", "Ascend950");
    for (const auto& dims : {std::vector<int64_t>(gert::Shape::kMaxDimNum + 1, 1), ge::UNKNOWN_RANK}) {
        ge::op::Centralization op("centralization_verify_shape");
        ASSERT_EQ(op.UpdateInputDesc("x", Input(dims)), ge::GRAPH_SUCCESS);
        ASSERT_EQ(op.VerifyAllAttr(true), ge::GRAPH_SUCCESS);
        std::vector<int64_t> stored;
        ASSERT_EQ(op.GetAttr("_ctz_full_shape", stored), ge::GRAPH_SUCCESS);
        EXPECT_EQ(stored, dims);
    }
}

TEST_F(CentralizationGraphRuntimeRank, LeavesOtherTargetsAndMissingPlatformUnrestricted)
{
    for (const auto* target : {"CentralizationUTA2", "CentralizationMissingSoc"}) {
        SelectTarget(target, std::string(target) == "CentralizationUTA2" ? "Ascend910B" : nullptr);
        std::vector<int64_t> dims(gert::Shape::kMaxDimNum + 1, 2);
        ge::op::Centralization op("centralization_other_target");
        ASSERT_EQ(op.UpdateInputDesc("x", Input(dims)), ge::GRAPH_SUCCESS);
        ASSERT_EQ(op.VerifyAllAttr(true), ge::GRAPH_SUCCESS);
        ASSERT_EQ(op.InferShapeAndType(), ge::GRAPH_SUCCESS);
        EXPECT_EQ(op.GetOutputDescByName("y").GetShape().GetDims(), dims);
        std::vector<int64_t> stored;
        EXPECT_NE(op.GetAttr("_ctz_full_shape", stored), ge::GRAPH_SUCCESS);
    }
}

TEST_F(CentralizationGraphRuntimeRank, ChecksLastDimensionOfGraphShapeOnAscend910B)
{
    SelectTarget("CentralizationUTA2", "Ascend910B");
    std::vector<int64_t> dims(gert::Shape::kMaxDimNum + 1, 1);
    dims.back() = 3;
    const ge::TensorDesc x(ge::Shape(dims), ge::FORMAT_ND, ge::DT_FLOAT);
    ASSERT_EQ(x.GetShape().GetDims(), dims);
    EXPECT_EQ(Verify(x, x), ge::GRAPH_SUCCESS);

    dims.back() = 4;
    const ge::TensorDesc y(ge::Shape(dims), ge::FORMAT_ND, ge::DT_FLOAT);
    EXPECT_NE(Verify(x, y), ge::GRAPH_SUCCESS);
}
