/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "base/dlog_pub.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/segment_sum_tiling_base.h"

using namespace ut_util;
using namespace std;
using namespace ge;

template <typename T>
static string to_string(void* buf, size_t size)
{
    std::string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

class SegmentSumTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SegmentSumTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SegmentSumTiling TearDown" << std::endl; }
};

TEST_F(SegmentSumTiling, tiling_parse_zero_platform_resource_reports_internal_error_once)
{
    const auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("SegmentSum");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->tiling_parse, nullptr);
    auto& manager = ErrorManager::GetInstance();
    for (const bool missingCores : {true, false}) {
        SCOPED_TRACE(missingCores);
        const std::string compileInfoJson = std::string(R"({"hardware_info":{"CORE_NUM":)") +
                                            (missingCores ? "0" : "32") + R"(,"UB_SIZE":)" +
                                            (missingCores ? "253952" : "0") + "}}";
        std::map<std::string, std::string> socInfos;
        std::map<std::string, std::string> aicoreSpec;
        std::map<std::string, std::string> intrinsics;
        GetPlatFormInfos(compileInfoJson.c_str(), socInfos, aicoreSpec, intrinsics);
        fe::PlatFormInfos platformInfo;
        ASSERT_TRUE(platformInfo.Init());
        platformInfo.SetPlatformRes("SoCInfo", socInfos);
        platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
        platformInfo.SetCoreNumByCoreType("AICore");
        platformInfo.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        optiling::SegmentSumCompileInfo compileInfo{};
        auto holder = gert::KernelRunContextFaker()
                          .KernelIONum(2, 1)
                          .Inputs({const_cast<char*>(compileInfoJson.c_str()), &platformInfo})
                          .Outputs({&compileInfo})
                          .Build();

        (void)manager.GetRawErrorMessages();
        EXPECT_EQ(impl->tiling_parse(holder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
        const auto errors = manager.GetRawErrorMessages();
        ASSERT_EQ(errors.size(), 1U);
        EXPECT_EQ(errors[0].error_id, "EZ9999");
        const char* detail = missingCores ? "AIV core count, but got 0" : "UB size, but got 0 bytes";
        EXPECT_NE(errors[0].error_message.find(detail), std::string::npos);
    }
}

static void ExecuteTestCase(gert::StorageShape& dataStorageShape, gert::StorageShape& segmentIdsStorageShape,
                            gert::StorageShape& outputStorageShape, ge::DataType dtype, ge::DataType segmentIds_dtype,
                            uint64_t except_tilingkey, std::string expect, bool deterministic = false,
                            uint32_t coreNum = 64, uint64_t expectedWorkspace = 0)
{
    // dlog_setlevel(0, 0, 0);

    gert::Shape dataShape = dataStorageShape.GetStorageShape();
    gert::Shape segmentIdsShape = segmentIdsStorageShape.GetStorageShape();
    gert::Shape outputShape = outputStorageShape.GetStorageShape();
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    const auto coreNumPos = compile_info_string.find("\"CORE_NUM\": 64");
    ASSERT_NE(coreNumPos, std::string::npos);
    compile_info_string.replace(coreNumPos, std::string("\"CORE_NUM\": 64").size(),
                                "\"CORE_NUM\": " + std::to_string(coreNum));
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend950"}};

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    optiling::SegmentSumCompileInfo compile_info;

    std::string op_type("SegmentSum");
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
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version",
                                                                                            soc_version_infos);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);

    std::vector<gert::Shape*> input_shape_ptrs = {&dataShape, &segmentIdsShape};
    std::vector<gert::Shape*> output_shape_ptrs = {&outputShape};
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1})
                      .InputShapes(input_shape_ptrs)
                      .OutputShapes(output_shape_ptrs)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, segmentIds_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .DeterministicInfo(deterministic ? 1 : 0)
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
    if (expectedWorkspace != 0) {
        EXPECT_EQ(tiling_context->GetBlockDim(), coreNum);
        const auto* workspace = tiling_context->GetWorkspaceSizes(1);
        ASSERT_NE(workspace, nullptr);
        EXPECT_EQ(workspace[0], expectedWorkspace);
    }
    auto tiling_key = tiling_context->GetTilingKey();
    ASSERT_EQ(tiling_key, except_tilingkey);
    auto tilingData = tiling_context->GetRawTilingData();
    ASSERT_NE(tilingData, nullptr);
    // dlog_setlevel((0, 3, 0));
    auto tiling_data_result = to_string<int32_t>(tilingData->GetData(), tilingData->GetDataSize());
    std::cout << tiling_data_result << std::endl;
    if (!expect.empty()) {
        EXPECT_EQ(tiling_data_result, expect);
    }
}

TEST_F(SegmentSumTiling, simt)
{
    // input
    gert::StorageShape data_shape = {{4, 2}, {4, 2}};
    gert::StorageShape segment_ids_shape = {{4}, {4}};
    // output
    gert::StorageShape y_shape = {{4, 2}, {4, 2}}; // assume that max segment_id is 3
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType segment_ids_dtype = ge::DT_INT32;
    uint64_t except_tilingkey = 1000;
    std::string expect = "4 0 2 0 0 0 8 0 0 27640 0 1 0 4 0 4 ";
    ExecuteTestCase(data_shape, segment_ids_shape, y_shape, dtype, segment_ids_dtype, except_tilingkey, expect);
}

TEST_F(SegmentSumTiling, simt_perf)
{
    // input
    gert::StorageShape data_shape = {{2500, 1}, {2500, 1}};
    gert::StorageShape segment_ids_shape = {{2500}, {2500}};
    // output
    gert::StorageShape y_shape = {{2500, 1}, {2500, 1}}; // assume that max segment_id is 3
    ge::DataType dtype = ge::DT_FLOAT;
    ge::DataType segment_ids_dtype = ge::DT_INT32;
    uint64_t except_tilingkey = 1000;
    std::string expect = "2500 0 1 0 39 0 43 0 0 27640 1 1 39 43 39 43 ";
    ExecuteTestCase(data_shape, segment_ids_shape, y_shape, dtype, segment_ids_dtype, except_tilingkey, expect);
}

TEST_F(SegmentSumTiling, simt_input_and_output_int32_boundaries)
{
    for (auto idsType : {ge::DT_INT32, ge::DT_INT64}) {
        for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
            for (bool det : {false, true}) {
                for (int64_t rows : {134000000LL, 134217728LL, 134300000LL}) {
                    gert::StorageShape x = {{rows, 16}, {rows, 16}};
                    gert::StorageShape ids = {{rows}, {rows}};
                    gert::StorageShape y = {{33, 16}, {33, 16}};
                    ExecuteTestCase(x, ids, y, dtype, idsType, rows < 134217728 ? 1000 : 1001, "", det);
                }
                gert::StorageShape x = {{64, 16}, {64, 16}};
                gert::StorageShape ids = {{64}, {64}};
                gert::StorageShape y = {{134217728, 16}, {134217728, 16}};
                ExecuteTestCase(x, ids, y, dtype, idsType, 1001, "", det);
            }
        }
    }
}

TEST_F(SegmentSumTiling, simt_workspace_matches_launched_core_count)
{
    for (uint32_t cores : {1U, 56U, 64U, 72U, 96U}) {
        for (auto idsType : {ge::DT_INT32, ge::DT_INT64}) {
            for (auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}) {
                for (int64_t rows : {4096LL, 134300000LL}) {
                    SCOPED_TRACE(std::to_string(cores) + ":" + std::to_string(idsType) + ":" + std::to_string(dtype) +
                                 ":" + std::to_string(rows));
                    gert::StorageShape x = {{rows, 16}, {rows, 16}};
                    gert::StorageShape ids = {{rows}, {rows}};
                    gert::StorageShape y = {{33, 16}, {33, 16}};
                    const uint64_t reserved = 16ULL * 1024 * 1024;
                    const uint64_t expected = reserved +
                                              2ULL * cores * (16 * sizeof(float) + ge::GetSizeByDataType(idsType));
                    ExecuteTestCase(x, ids, y, dtype, idsType, rows == 4096 ? 1000 : 1001, "", true, cores, expected);
                    ExecuteTestCase(x, ids, y, dtype, idsType, rows == 4096 ? 1000 : 1001, "", false, cores, reserved);
                }
            }
        }
    }
}

namespace {
class SegmentSumBaseTilingTest : public optiling::SegmentSumBaseTiling {
public:
    using optiling::SegmentSumBaseTiling::SegmentSumBaseTiling;
    void SetTilingData() override {}
    ge::graphStatus CallGetShapeAttrsInfo() { return GetShapeAttrsInfo(); }
    bool CallIsCapable() { return IsCapable(); }
    ge::graphStatus CallDoOpTiling() { return DoOpTiling(); }
    ge::graphStatus CallDoLibApiTiling() { return DoLibApiTiling(); }
    uint64_t CallGetTilingKey() const { return GetTilingKey(); }
    ge::graphStatus CallGetWorkspaceSize() { return GetWorkspaceSize(); }
    ge::graphStatus CallPostTiling() { return PostTiling(); }
    void CallDumpTilingInfo() { DumpTilingInfo(); }
};
} // namespace

TEST_F(SegmentSumTiling, base_tiling_defaults_and_empty_input)
{
    gert::Shape dataShape({0, 4});
    gert::Shape segmentIdsShape({0});
    gert::Shape outputShape({0, 4});
    std::vector<gert::Shape*> inputShapePtrs = {&dataShape, &segmentIdsShape};
    std::vector<gert::Shape*> outputShapePtrs = {&outputShape};
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(param, nullptr);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* wsSize = static_cast<gert::ContinuousVector*>(static_cast<void*>(workspaceHolder.get()));
    ASSERT_NE(wsSize, nullptr);
    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::SegmentSumCompileInfo compileInfo{};
    auto holder = gert::TilingContextFaker()
                      .SetOpType("SegmentSum")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1})
                      .InputShapes(inputShapePtrs)
                      .OutputShapes(outputShapePtrs)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platformInfo)
                      .DeterministicInfo(0)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    SegmentSumBaseTilingTest tiling(tilingContext);
    EXPECT_EQ(tiling.CallGetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(tiling.CallIsCapable());
    EXPECT_EQ(tiling.CallDoOpTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.CallDoLibApiTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.CallGetTilingKey(), 0ULL);
    EXPECT_EQ(tiling.CallGetWorkspaceSize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.CallPostTiling(), ge::GRAPH_SUCCESS);
    tiling.CallDumpTilingInfo();
}

TEST_F(SegmentSumTiling, simd_atomic_float_split_col)
{
    gert::StorageShape dataShape = {{16, 1024}, {16, 1024}};
    gert::StorageShape segmentIdsShape = {{16}, {16}};
    gert::StorageShape yShape = {{8, 1024}, {8, 1024}};
    ExecuteTestCase(dataShape, segmentIdsShape, yShape, ge::DT_FLOAT, ge::DT_INT32, 2000, "", false);
}

TEST_F(SegmentSumTiling, simd_half_deterministic_mult_core_add)
{
    gert::StorageShape dataShape = {{64, 1024}, {64, 1024}};
    gert::StorageShape segmentIdsShape = {{64}, {64}};
    gert::StorageShape yShape = {{8, 1024}, {8, 1024}};
    ExecuteTestCase(dataShape, segmentIdsShape, yShape, ge::DT_FLOAT16, ge::DT_INT32, 2002, "", true);
}

TEST_F(SegmentSumTiling, simd_non_atomic_int64_mult_core_add)
{
    gert::StorageShape dataShape = {{16, 1024}, {16, 1024}};
    gert::StorageShape segmentIdsShape = {{16}, {16}};
    gert::StorageShape yShape = {{8, 1024}, {8, 1024}};
    ExecuteTestCase(dataShape, segmentIdsShape, yShape, ge::DT_INT64, ge::DT_INT32, 2002, "", false);
}

TEST_F(SegmentSumTiling, simd_large_inner_split_col_exit)
{
    gert::StorageShape dataShape = {{64, 1000000}, {64, 1000000}};
    gert::StorageShape segmentIdsShape = {{64}, {64}};
    gert::StorageShape yShape = {{8, 1000000}, {8, 1000000}};
    ExecuteTestCase(dataShape, segmentIdsShape, yShape, ge::DT_FLOAT, ge::DT_INT32, 2000, "", false);
}

TEST_F(SegmentSumTiling, simd_auto_tiling_row_continue_and_erase)
{
    gert::StorageShape dataShape = {{2, 8192}, {2, 8192}};
    gert::StorageShape segmentIdsShape = {{2}, {2}};
    gert::StorageShape yShape = {{2, 8192}, {2, 8192}};
    ExecuteTestCase(dataShape, segmentIdsShape, yShape, ge::DT_FLOAT, ge::DT_INT32, 2000, "", false);
}

TEST_F(SegmentSumTiling, simd_auto_tiling_col_continue_and_deterministic_float)
{
    gert::StorageShape dataShape = {{64, 1024}, {64, 1024}};
    gert::StorageShape segmentIdsShape = {{64}, {64}};
    gert::StorageShape yShape = {{8, 1024}, {8, 1024}};
    ExecuteTestCase(dataShape, segmentIdsShape, yShape, ge::DT_FLOAT, ge::DT_INT32, 2002, "", true);
}
