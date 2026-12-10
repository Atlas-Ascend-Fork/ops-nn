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
 * \file test_scatter_elements_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "graph/graph.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "ut_op_common.h"
#include "platform/platform_infos_def.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../../../../op_host/arch35/reverse_sequence_tiling.h"
#include "../../../../op_host/arch35/reverse_sequence_simt_tiling.h"
#include "../../../../op_host/arch35/reverse_sequence_bs_tiling.h"

using namespace std;
using namespace ge;

class ReverseSequenceTiling : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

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

static void ExecuteTestCase(ge::DataType data_dtype, ge::DataType seq_dtype, gert::StorageShape data_shape,
                            gert::StorageShape seq_shape, int64_t batchDim, int64_t seqDim, uint64_t tilingKeyValue,
                            string expectTilingData, ge::graphStatus status = ge::GRAPH_SUCCESS, bool isArch92 = false,
                            std::vector<ErrorManager::ErrorItem>* errors = nullptr)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    // arch92(960) 用例仅注入 NpuArch, 不用 soc 名区分; 非 960 沿用 950 soc 注入
    std::map<std::string, std::string> soc_version_infos = isArch92 ?
                                                               std::map<std::string, std::string>{{"NpuArch", "9201"}} :
                                                               std::map<std::string, std::string>{
                                                                   {"Short_SoC_version", "Ascend950"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::ReverseSequenceCompileInfo compile_info;

    std::string op_type("ReverseSequence");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>("{}"), reinterpret_cast<void*>(&platform_info)})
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
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&data_shape, &seq_shape})
                      .OutputShapes({&data_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, data_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, seq_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, data_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"seq_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(seqDim)},
                                  {"batch_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(batchDim)}})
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
    if (errors != nullptr) {
        auto& manager = ErrorManager::GetInstance();
        ASSERT_EQ(manager.Init(), 0);
        manager.GetRawErrorMessages();
    }
    EXPECT_EQ(tiling_func(tiling_context), status);
    if (errors != nullptr) {
        *errors = ErrorManager::GetInstance().GetRawErrorMessages();
    }
    if (status == ge::GRAPH_FAILED) {
        return;
    }
    // todo check tiling result
    auto tiling_key = tiling_context->GetTilingKey();
    auto block_dim = tiling_context->GetBlockDim();
    auto raw_tiling_data = tiling_context->GetRawTilingData();
    auto tiling_data_result = to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize());
    ASSERT_EQ(tiling_key, tilingKeyValue);
    EXPECT_EQ(tiling_data_result, expectTilingData);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_bfloat16) // ASB
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 3 2 4 24 28608 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 16;
    int64_t batchDim = 2;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_BF16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_float16) // BS
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{3}, {3}};
    string expectTilingData = "3 5 5 1 15 28608 1 1 15 1 15 64 1 ";
    uint64_t tilingKeyValue = 16;
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData,
                    0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_int16) // SB
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{5}, {5}};
    string expectTilingData = "5 3 1 5 15 28608 1 1 15 1 15 64 1 ";
    uint64_t tilingKeyValue = 16;
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_INT16, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_float32) // A0SA1B -> ASB
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 3 1 4 24 14304 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 32;
    int64_t batchDim = 3;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_int32) // ABS
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{3}, {3}};
    string expectTilingData = "3 2 4 1 24 14304 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 32;
    int64_t batchDim = 1;
    int64_t seqDim = 3;

    ExecuteTestCase(ge::DT_INT32, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_uint16) // SBA
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{3}, {3}};
    string expectTilingData = "3 2 4 12 24 28608 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 16;
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_UINT16, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_uint8) // BAS
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 6 2 0 1 2 6 2 1 1 1 32 32 12 1 3 1 ";
    uint64_t tilingKeyValue = 66;
    int64_t batchDim = 0;
    int64_t seqDim = 3;

    ExecuteTestCase(ge::DT_UINT8, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

TEST_F(ReverseSequenceTiling, test_tiling_ascendc_int8) // SAB
{
    gert::StorageShape shape1 = {{2, 3, 2, 2}, {2, 3, 2, 2}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 2 2 12 24 57216 1 1 24 1 24 64 1 ";
    uint64_t tilingKeyValue = 0;
    int64_t batchDim = 2;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_INT8, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

// 960(arch92): BSA 形态满足收益判据(bDim>=16, sDim>=128, aLenBytes<=256)走 Scatter DMA,
// 行距 256B 非 1KB 倍数不触发 bank 消减; 注: 收益判据限定 aLenBytes<=256 后
// BSA 路径不存在 1KB 倍数行距, +256B bank 消减分支实际由 SBA_DMA 大行路径覆盖
// bDim sDim aDim blockFactor blockTail bLoop sLoop ubFactorS dataUbBytes offsetUbBytes aLenBytes
// srcStrideBytes dtypeSize; ubPerBuf=(245760-512)/2=122624, rows=122624/264=464>sDim=128 -> 128
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_bsa_dma_bank_conflict)
{
    gert::StorageShape shape1 = {{16, 128, 128}, {16, 128, 128}};
    gert::StorageShape shape2 = {{16}, {16}};
    string expectTilingData = "16 128 128 0 16 16 16 1 128 32768 1024 256 256 2 ";
    uint64_t tilingKeyValue = 85; // BSA_DMA(5) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): BSA 形态 fp32 走 Scatter DMA, aLenBytes=64*4=256B 恰在收益判据上限
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_bsa_dma_no_bank_conflict)
{
    gert::StorageShape shape1 = {{16, 128, 64}, {16, 128, 64}};
    gert::StorageShape shape2 = {{16}, {16}};
    string expectTilingData = "16 128 64 0 16 16 16 1 128 32768 1024 256 256 4 ";
    uint64_t tilingKeyValue = 101; // BSA_DMA(5) | fp32(2<<4) | INT64(1<<6)
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): SBA 形态满足收益判据(sDim>=2048)走 Scatter DMA
// a1Dim sDim bDim aDim blockFactor blockTail usedCoreNum a1Loop sLoop ubFactorS dataUbBytes offsetUbBytes
// aLenBytes srcStrideBytes dtypeSize; rows=245248/(2*2*136)=450, sLoop=CeilDiv(2048,450)=5
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma)
{
    gert::StorageShape shape1 = {{2048, 2, 64}, {2048, 2, 64}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "1 2048 2 64 0 5 5 1 5 450 115200 3600 128 128 2 ";
    uint64_t tilingKeyValue = 86; // SBA_DMA(6) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): A1SBA 形态满足收益判据(sDim>=2048)走 Scatter DMA(复用 SBA DMA kernel, a1 作外层循环)
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_a1sba_dma)
{
    gert::StorageShape shape1 = {{2, 2048, 2, 64}, {2, 2048, 2, 64}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 2048 2 64 0 10 10 2 5 450 115200 3600 128 128 2 ";
    uint64_t tilingKeyValue = 86; // SBA_DMA(6) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 2;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): SBA 形态 aLenBytes=1024 为 1KB 倍数触发 bank 消减(+256B), rows 按 padded stride 重算;
// sDim=2048 满足收益判据; srcStride=1280, rows=245248/(2*2*1288)=47, sLoop=CeilDiv(2048,47)=44
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_bank_conflict)
{
    gert::StorageShape shape1 = {{2048, 2, 512}, {2048, 2, 512}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "1 2048 2 512 0 44 44 1 44 47 120320 376 1024 1280 2 ";
    uint64_t tilingKeyValue = 86; // SBA_DMA(6) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): SBA 形态 seqLengths 为 int64, 标量读取模板化支持, 仍走 DMA(不回退)
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_int64_seq)
{
    gert::StorageShape shape1 = {{2048, 2, 64}, {2048, 2, 64}};
    gert::StorageShape shape2 = {{2}, {2}};
    // 与 int32 seq 用例同 shape: seq dtype 不进 tilingData, 期望序列一致
    string expectTilingData = "1 2048 2 64 0 5 5 1 5 450 115200 3600 128 128 2 ";
    uint64_t tilingKeyValue = 86; // SBA_DMA(6) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT64, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): BSA 形态 bDim=10<16 不满足收益判据, DMA 回退旧 BSA 模板
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_bsa_dma_fallback)
{
    gert::StorageShape shape1 = {{10, 32, 8}, {10, 32, 8}};
    gert::StorageShape shape2 = {{10}, {10}};
    // DoUBTiling 迭代缩减 availableUb 换 loop 数: ubFactorB 收缩至 7(bLoop=2), inUbSize=7*256=1792
    string expectTilingData = "10 32 8 0 2 7 32 8 2 1 1 1792 2 1 0 3 256 2 ";
    uint64_t tilingKeyValue = 81; // BSA(1) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 950(非arch92): BSA 边界形态 A*dtypeSize==128(fp32 A=32) 走 gather, 预算须计入 indexBuf;
// 修复前 ubFactorS=479(预算漏 indexBuf), kernel UB 总占用 306560>245760 越界; 修复后 383, 总 245120<=245248
// bDim sDim aDim blockFactor blockTail ubFactorB ubFactorS ubFactorA bLoop sLoop aLoop inUbSize usedCoreNum
// gatherMode copyMode splitMode gatherUbSize dtypeSize
TEST_F(ReverseSequenceTiling, test_tiling_ascend950_bsa_gather_threshold_boundary)
{
    gert::StorageShape shape1 = {{64, 512, 32}, {64, 512, 32}};
    gert::StorageShape shape2 = {{64}, {64}};
    string expectTilingData = "64 512 32 2 0 1 383 32 64 2 1 12256 64 0 0 2 12256 4 ";
    uint64_t tilingKeyValue = 97; // BSA(1) | fp32(2<<4) | INT64(1<<6)
    int64_t batchDim = 0;
    int64_t seqDim = 1;

    ExecuteTestCase(ge::DT_FLOAT, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0);
}

// 形态分发修复断言: A1SBA 形态被 A1SBATiling 守卫拒绝后必须回退 SIMT,
// 不得被 SBATiling 以左移错乱维度接手(修复前实测 key=70/118, tiling data 维度错乱)
// 官方包 acpw_000019: aLenBytes=24*1=24 < UB_BLOCK_BYTES(32), 第一道守卫即拒绝
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_reject_small_alen)
{
    gert::StorageShape shape1 = {{25, 25, 8, 34, 24}, {25, 25, 8, 34, 24}};
    gert::StorageShape shape2 = {{34}, {34}};
    string expectTilingData = "34 8 24 816 63750 57216 64 2 6534 2 6534 512 2 ";
    uint64_t tilingKeyValue = 0; // SIMT(idx0) | B8(0) | INT32(0), 修复后 A1SBA 不再被 SBATiling 错接

    ExecuteTestCase(ge::DT_UINT8, ge::DT_INT64, shape1, shape2, 3, 2, tilingKeyValue, expectTilingData, 0, true);
}

// 官方包 acpw_000158: SBA_DMA 收益判据拒绝(rowsByUb 不达标)后由 ROWPERM 接手——
// 行字节 12232*8=97856B >= 8KB 收益下限, 整行 MTE 中继优于 SIMT 逐元素重排
// sDim bDim aLenElems rowBytes totalRows sStride bStride chunksPerRow chunkElems blockFactor blockTail
// usedCoreNum pureCopy dtypeSize; inputDim=[96,5,9,12232], totalRows=96*5*9=4320, sStride=9,
// chunkElems=122624/8=15328, chunksPerRow=1, totalUnits=4320, blockFactor=67, blockTail=32
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_reject_rows_zero)
{
    gert::StorageShape shape1 = {{6, 16, 5, 9, 12232}, {6, 16, 5, 9, 12232}};
    gert::StorageShape shape2 = {{9}, {9}};
    string expectTilingData = "5 9 12232 97856 4320 9 1 1 15328 67 32 64 0 8 ";
    uint64_t tilingKeyValue = 119; // ROWPERM(7) | B64(3<<4) | INT64(1<<6)

    ExecuteTestCase(ge::DT_COMPLEX64, ge::DT_INT64, shape1, shape2, 3, 2, tilingKeyValue, expectTilingData, 0, true);
}

// 官方包 acpw_000157: rowsByUb=1 < MIN_ROWS_DMA(12) 拒绝, 修复前后均回退
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_sba_dma_reject_min_rows)
{
    gert::StorageShape shape1 = {{56, 5, 5, 261, 62}, {56, 5, 5, 261, 62}};
    gert::StorageShape shape2 = {{261}, {261}};
    string expectTilingData = "261 5 62 16182 353982 7152 64 50 3534 50 3486 512 2 ";
    uint64_t tilingKeyValue = 48; // SIMT(idx0) | B64(3<<4) | INT32(0)

    ExecuteTestCase(ge::DT_COMPLEX64, ge::DT_INT64, shape1, shape2, 3, 2, tilingKeyValue, expectTilingData, 0, true);
}

// 960(arch92): SBA 形态 Scatter DMA 判据拒绝(小张量)且行字节 >= 8KB, 由行置换模板(ROWPERM)整行接手
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_rowperm_sba)
{
    gert::StorageShape shape1 = {{4, 8, 8192}, {4, 8, 8192}};
    gert::StorageShape shape2 = {{8}, {8}};
    // sDim bDim aLenElems rowBytes totalRows sStride bStride chunksPerRow chunkElems blockFactor blockTail
    // usedCoreNum pureCopy dtypeSize; budget=245760-512=245248, chunkBytes=245248/2=122624(32B对齐),
    // chunkElems=122624/2=61312, chunksPerRow=CeilDiv(16384,122624)=1, totalUnits=32*1=32<64,
    // blockFactor=0, blockTail=32, usedCoreNum=32; SbaDmaWouldRun: 512KB<8MB 拒绝, rowperm 接手
    string expectTilingData = "4 8 8192 16384 32 8 1 1 61312 0 32 32 0 2 ";
    uint64_t tilingKeyValue = 87; // ROWPERM(7) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): sDim==1 时任意 seqlen 钳位后恒等, 行置换退化为整体拷贝(pureCopy), 整张量按 chunk 均分
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_rowperm_purecopy)
{
    gert::StorageShape shape1 = {{1, 8, 100000}, {1, 8, 100000}};
    gert::StorageShape shape2 = {{8}, {8}};
    // pureCopy: sDim=1 bDim=1 aLenElems=xShapeSize=800000 rowBytes=1600000 totalRows=1 strides=1,
    // chunksPerRow=CeilDiv(1600000,122624)=14, totalUnits=14<64, blockTail=14, usedCoreNum=14
    string expectTilingData = "1 1 800000 1600000 1 1 1 14 61312 0 14 14 1 2 ";
    uint64_t tilingKeyValue = 87; // ROWPERM(7) | fp16(1<<4) | INT64(1<<6)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): SBA 小张量(8KB 判据)Scatter DMA 无收益拒绝, 行字节 512*2=1024B < 8KB
// ROWPERM 亦拒绝, 960 上 SBA 形态不再回退经典 SBA 模板, 由 SIMT 兜底
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_rowperm_reject_small_rowbytes)
{
    gert::StorageShape shape1 = {{2, 2, 512}, {2, 2, 512}};
    gert::StorageShape shape2 = {{2}, {2}};
    string expectTilingData = "2 2 512 1024 128 28608 16 1 128 1 128 64 8 ";
    uint64_t tilingKeyValue = 16; // SIMT(idx0) | fp16(1<<4) | INT32(0), 960 上 SBA 拒 DMA 后 SIMT 兜底
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 960(arch92): 2D SB 退化形态(B==1) [S,1] 重映射为 [1,S] BS 布局, 走 BS 模板行级反转而非 SIMT 逐元素
TEST_F(ReverseSequenceTiling, test_tiling_dav9201_bs_2d_remap)
{
    gert::StorageShape shape1 = {{100000, 1}, {100000, 1}};
    gert::StorageShape shape2 = {{1}, {1}};
    string expectTilingData = "1 100000 1 0 49 1 1 2048 1 1 49 2048 49 3 2 ";
    uint64_t tilingKeyValue = 19; // BS(3) | fp16(1<<4) | INT32(0)
    int64_t batchDim = 1;
    int64_t seqDim = 0;

    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_INT32, shape1, shape2, batchDim, seqDim, tilingKeyValue, expectTilingData, 0,
                    true);
}

// 负例：seq_lengths dtype 非法（仅支持 INT32/INT64），内层正式码首报后外层包装仅日志
TEST_F(ReverseSequenceTiling, test_tiling_ascendc_invalid_seq_dtype)
{
    gert::StorageShape shape1 = {{3, 5}, {3, 5}};
    gert::StorageShape shape2 = {{3}, {3}};

    std::vector<ErrorManager::ErrorItem> errors;
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_FLOAT, shape1, shape2, 0, 1, 0, "", ge::GRAPH_FAILED, false, &errors);

    ASSERT_EQ(errors.size(), 1U);
    EXPECT_EQ(errors[0].error_id, "EZ0020");
    auto param = errors[0].args_map.find("param_name");
    ASSERT_NE(param, errors[0].args_map.end());
    EXPECT_EQ(param->second, "seq_lengths");
    auto opName = errors[0].args_map.find("op_name");
    ASSERT_NE(opName, errors[0].args_map.end());
    EXPECT_FALSE(opName->second.empty());
    auto incorrectDtype = errors[0].args_map.find("incorrect_dtype");
    ASSERT_NE(incorrectDtype, errors[0].args_map.end());
    EXPECT_NE(incorrectDtype->second.find("FLOAT"), std::string::npos);
    auto reason = errors[0].args_map.find("reason");
    ASSERT_NE(reason, errors[0].args_map.end());
    EXPECT_NE(reason->second.find("seq_lengths"), std::string::npos);
}
