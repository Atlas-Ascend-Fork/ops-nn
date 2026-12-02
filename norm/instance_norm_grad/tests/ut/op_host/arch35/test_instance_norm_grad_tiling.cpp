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
 * \file test_instance_norm_grad_tiling.cpp
 * \brief Tiling UT for InstanceNormGrad (arch35)。
 *        TilingKey = 模式基值 + dtype 偏移：full_load 101(fp32)/102(fp16)，recompute 301/302，empty 500。
 */

#include <iostream>
#include <cstring>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/instance_norm_grad_tiling_arch35.h"

using namespace std;
using namespace ge;

class InstanceNormGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InstanceNormGradTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "InstanceNormGradTiling TearDown" << std::endl; }
};

namespace {
constexpr const char* kOpType = "InstanceNormGrad";

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape s;
    for (auto d : dims) {
        s.MutableOriginShape().AppendDim(d);
        s.MutableStorageShape().AppendDim(d);
    }
    return s;
}

struct NarrowPlanSnapshot {
    int64_t cTile = 0;
    int64_t cTileNum = 0;
    uint32_t tasksPerCore = 0;
    uint32_t stage1Cores = 0;
    uint32_t blockDim = 0;
    uint32_t tileM = 0;
    uint32_t paramBytes = 0;
    uint32_t tmpBytes = 0;
    uint32_t flowBytes = 0;
    uint32_t mSplit = 1;
    uint64_t workspaceBytes = 0;
};

// Read the serialized schema, including its declared padding, instead of using cached host getters.
template <typename T>
T ReadTilingField(const void* raw, size_t capacity, const char* wanted)
{
    optiling::InstanceNormGradTilingData schema;
    size_t offset = 0;
    for (const auto& field : schema.GetFieldInfo()) {
        const std::string dtype = field.dtype_;
        size_t bytes = 0;
        if (dtype == "int64_t" || dtype == "uint64_t") {
            bytes = 8;
        } else if (dtype == "int32_t" || dtype == "uint32_t") {
            bytes = 4;
        } else if (dtype == "int8_t" || dtype == "uint8_t" || dtype == "char") {
            bytes = 1;
        } else {
            ADD_FAILURE() << "Unexpected tiling field dtype " << dtype;
            return T{};
        }
        if (std::string(field.classType_) == "1") {
            bytes *= field.arrSize_;
        }
        if (std::string(field.name_) == wanted) {
            if (bytes != sizeof(T) || offset + bytes > capacity) {
                ADD_FAILURE() << "Invalid serialized field " << wanted;
                return T{};
            }
            T value{};
            std::memcpy(&value, static_cast<const uint8_t*>(raw) + offset, sizeof(value));
            return value;
        }
        offset += bytes;
    }
    ADD_FAILURE() << "Missing tiling field " << wanted;
    return T{};
}

// 五输入(dy/x/variance/mean/gamma) 三输出(pd_x/pd_gamma/pd_beta)。
// tilingKey 仅在返回 GRAPH_SUCCESS 时被写入。
ge::graphStatus RunTiling(const std::vector<int64_t>& dyDims, const std::vector<int64_t>& xDims,
                          const std::vector<int64_t>& varDims, const std::vector<int64_t>& meanDims,
                          const std::vector<int64_t>& gammaDims, uint64_t& tilingKey, ge::DataType dt = ge::DT_FLOAT,
                          ge::DataType xDt = ge::DT_FLOAT, ge::DataType pdxDt = ge::DT_FLOAT,
                          ge::DataType paramDt = ge::DT_UNDEFINED, ge::DataType pdgDt = ge::DT_UNDEFINED,
                          NarrowPlanSnapshot* snapshot = nullptr, uint32_t testCores = 64, uint64_t testUb = 245760U)
{
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                              "Intrinsic_fix_pipe_l0c2out": false,
                              "Intrinsic_data_move_l12ub": true,
                              "Intrinsic_data_move_l0c2ub": true,
                              "Intrinsic_data_move_out2l1_nd2nz": false,
                              "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                              "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                              "CORE_NUM": 64}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // tiling 从 CompileInfo 取平台参数（不走 PlatformInfo），此处按 Ascend950 规格填充。
    optiling::InstanceNormGradCompileInfo compile_info;
    compile_info.totalCoreNum = testCores;
    compile_info.sysWorkspaceSize = 16U * 1024U * 1024U;
    compile_info.ubSizePlatForm = testUb;
    compile_info.vectorLen = 256U; // VRegSize，单位字节
    compile_info.blockSize = 32U;
    compile_info.isRegBase = true;

    // 未显式指定时，variance/mean/gamma 与 pd_gamma/pd_beta 跟随 dy 的 dtype。
    ge::DataType pDt = (paramDt == ge::DT_UNDEFINED) ? dt : paramDt;
    ge::DataType gDt = (pdgDt == ge::DT_UNDEFINED) ? dt : pdgDt;

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    if (op_impl == nullptr || op_impl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = op_impl->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    if (param == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::StorageShape dy = MakeShape(dyDims);
    gert::StorageShape x = MakeShape(xDims);
    gert::StorageShape var = MakeShape(varDims);
    gert::StorageShape mean = MakeShape(meanDims);
    gert::StorageShape gamma = MakeShape(gammaDims);
    gert::StorageShape pdx = MakeShape(xDims);
    gert::StorageShape pdg = MakeShape(gammaDims);
    gert::StorageShape pdb = MakeShape(gammaDims);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&dy, &x, &var, &mean, &gamma})
                      .OutputShapes({&pdx, &pdg, &pdb})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dt, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, xDt, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, pDt, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(3, pDt, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(4, pDt, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, pdxDt, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(1, gDt, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(2, gDt, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context == nullptr || tiling_context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto ret = tiling_func(tiling_context);
    if (ret == ge::GRAPH_SUCCESS) {
        tilingKey = tiling_context->GetTilingKey();
        if (snapshot != nullptr) {
            const void* raw = tiling_context->GetRawTilingData()->GetData();
            const size_t cap = tiling_context->GetRawTilingData()->GetCapacity();
            snapshot->mSplit = ReadTilingField<uint32_t>(raw, cap, "mSplit");
            snapshot->workspaceBytes = tiling_context->GetWorkspaceSizes(1)[0];
            snapshot->cTile = ReadTilingField<int64_t>(raw, cap, "cTile");
            snapshot->cTileNum = ReadTilingField<int64_t>(raw, cap, "cTileNum");
            snapshot->tasksPerCore = ReadTilingField<uint32_t>(raw, cap, "taskNumPerCore");
            snapshot->stage1Cores = ReadTilingField<uint32_t>(raw, cap, "stage1CoreUsed");
            snapshot->blockDim = tiling_context->GetBlockDim();
            snapshot->tileM = ReadTilingField<uint32_t>(raw, cap, "mUbTile");
            snapshot->paramBytes = ReadTilingField<uint32_t>(raw, cap, "paramBufBytes");
            snapshot->tmpBytes = ReadTilingField<uint32_t>(raw, cap, "tmpParamBufBytes");
            snapshot->flowBytes = ReadTilingField<uint32_t>(raw, cap, "tileBytes");
        }
    }
    return ret;
}

// 形如 [N, D, H, W, C] 的合法一组输入。
ge::graphStatus RunTilingNDHWC(int64_t n, int64_t d, int64_t h, int64_t w, int64_t c, uint64_t& tilingKey,
                               ge::DataType dt = ge::DT_FLOAT)
{
    return RunTiling({n, d, h, w, c}, {n, d, h, w, c}, {n, 1, 1, 1, c}, {n, 1, 1, 1, c}, {c}, tilingKey, dt, dt, dt);
}
} // namespace

TEST_F(InstanceNormGradTiling, instance_norm_grad_tiling_registered)
{
    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(op_impl, nullptr);
    ASSERT_NE(op_impl->tiling, nullptr);
}

// ---------------- 正向：模式 × dtype ----------------

// 小 M，UB 放得下整块 -> full load (fp32)
TEST_F(InstanceNormGradTiling, tilingkey_full_load_fp32_101)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTilingNDHWC(2, 2, 4, 4, 32, key, ge::DT_FLOAT), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 101U);
}

// 同上，fp16 偏移
TEST_F(InstanceNormGradTiling, tilingkey_full_load_fp16_102)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTilingNDHWC(2, 2, 4, 4, 32, key, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 102U);
}

// 大 M，UB 放不下 -> recompute (fp32)
TEST_F(InstanceNormGradTiling, tilingkey_recompute_fp32_301)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTilingNDHWC(1, 64, 128, 128, 64, key, ge::DT_FLOAT), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 301U);
}

// 大 M，fp16 -> recompute 偏移
TEST_F(InstanceNormGradTiling, tilingkey_recompute_fp16_302)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTilingNDHWC(1, 64, 128, 128, 64, key, ge::DT_FLOAT16), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 302U);
}

// x 为空 -> empty 路径
TEST_F(InstanceNormGradTiling, tilingkey_empty_500)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({0, 2, 4, 4, 32}, {0, 2, 4, 4, 32}, {0, 1, 1, 1, 32}, {0, 1, 1, 1, 32}, {32}, key),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 500U);
}

// C 轴为 0：gamma 同样为空，仍须落 empty 路径。若判据带 gammaSize != 0，这里会掉进主 tiling
// 并在 BlockTiling 触发 CeilDiv(C_, 0) 除零。
TEST_F(InstanceNormGradTiling, tilingkey_empty_c0_500)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 1, 2, 2, 0}, {2, 1, 2, 2, 0}, {2, 1, 1, 1, 0}, {2, 1, 1, 1, 0}, {0}, key),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 500U);
}

// ---------------- rank 覆盖：tiling 放宽到 dimNum >= 2（A2 仅 NDHWC 5D） ----------------

// rank 2：[N, C]，M = 1（中间维为空乘积）
TEST_F(InstanceNormGradTiling, rank2_full_load_101)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({8, 64}, {8, 64}, {8, 64}, {8, 64}, {64}, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 101U);
}

// rank 3：[N, M, C]
TEST_F(InstanceNormGradTiling, rank3_full_load_101)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({4, 16, 32}, {4, 16, 32}, {4, 1, 32}, {4, 1, 32}, {32}, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 101U);
}

// rank 4：[N, H, W, C]
TEST_F(InstanceNormGradTiling, rank4_full_load_101)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 8, 8, 32}, {2, 8, 8, 32}, {2, 1, 1, 32}, {2, 1, 1, 32}, {32}, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 101U);
}

// rank 6：中间四维一起构成 M
TEST_F(InstanceNormGradTiling, rank6_full_load_101)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 2, 4, 4, 32}, {2, 2, 2, 4, 4, 32}, {2, 1, 1, 1, 1, 32}, {2, 1, 1, 1, 1, 32}, {32}, key),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 101U);
}

// ---------------- 核数边界：UT 平台 CORE_NUM = 64 ----------------

// N 恰好等于核数
TEST_F(InstanceNormGradTiling, coreboundary_n_equals_corenum)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTilingNDHWC(64, 2, 4, 4, 32, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 101U);
}

// N 比核数少 1：触发 C 轴切分（cTileNum > 1）占满空闲核
TEST_F(InstanceNormGradTiling, coreboundary_n_below_corenum)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTilingNDHWC(63, 2, 4, 4, 32, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 101U);
}

// N 比核数多 1：尾核路径
TEST_F(InstanceNormGradTiling, coreboundary_n_above_corenum)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTilingNDHWC(65, 2, 4, 4, 32, key), ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 101U);
}

// ---------------- 反向：非法输入必须被校验拒绝 ----------------

// dtype 非 fp16/fp32
TEST_F(InstanceNormGradTiling, reject_invalid_dtype)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTilingNDHWC(2, 2, 4, 4, 32, key, ge::DT_INT32), ge::GRAPH_FAILED);
}

// dy 与 x 的 dtype 不一致
TEST_F(InstanceNormGradTiling, reject_dtype_mismatch_dy_x)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key, ge::DT_FLOAT,
                        ge::DT_FLOAT16, ge::DT_FLOAT),
              ge::GRAPH_FAILED);
}

// pd_x 的 dtype 与输入不一致
TEST_F(InstanceNormGradTiling, reject_dtype_mismatch_output)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

// dy 与 x 形状不同
TEST_F(InstanceNormGradTiling, reject_shape_mismatch_dy_x)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 8, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key),
              ge::GRAPH_FAILED);
}

// dy 维数不足 2
TEST_F(InstanceNormGradTiling, reject_rank_less_than_two)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({32}, {32}, {32}, {32}, {32}, key), ge::GRAPH_FAILED);
}

// gamma 元素数不等于 C
TEST_F(InstanceNormGradTiling, reject_gamma_size_mismatch)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {16}, key),
              ge::GRAPH_FAILED);
}

// variance 元素数不等于 N*C
TEST_F(InstanceNormGradTiling, reject_variance_size_mismatch)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {1, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key),
              ge::GRAPH_FAILED);
}

// mean 元素数不等于 N*C
TEST_F(InstanceNormGradTiling, reject_mean_size_mismatch)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {1, 1, 1, 1, 32}, {32}, key),
              ge::GRAPH_FAILED);
}

// gamma/variance/mean 的 dtype 必须与 dy 一致：kernel 按 dy 的 dtype 强转读取，不一致会静默读错数据。
TEST_F(InstanceNormGradTiling, reject_param_dtype_mismatch)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

// pd_gamma/pd_beta 的 dtype 必须与 dy 一致。
TEST_F(InstanceNormGradTiling, reject_pdgamma_dtype_mismatch)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key, ge::DT_FLOAT,
                        ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

// 全 fp16 是合法组合（ascend910b 契约：所有张量同 dtype）。
TEST_F(InstanceNormGradTiling, accept_all_fp16_consistent)
{
    uint64_t key = 0;
    EXPECT_EQ(RunTiling({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key,
                        ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 102U);
}

namespace {
void ExpectNarrowPlan(int64_t n, int64_t m, int64_t c, ge::DataType dt, int64_t cTile, int64_t cTiles, uint32_t cores,
                      uint32_t tasksPerCore, uint32_t tileM, uint64_t ub = 253952U)
{
    NarrowPlanSnapshot plan;
    uint64_t key = 0;
    ASSERT_EQ(RunTiling({n, 1, 1, m, c}, {n, 1, 1, m, c}, {n, 1, 1, 1, c}, {n, 1, 1, 1, c}, {c}, key, dt, dt, dt,
                        ge::DT_UNDEFINED, ge::DT_UNDEFINED, &plan, 72, ub),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, dt == ge::DT_FLOAT16 ? 302U : 301U);
    EXPECT_EQ(plan.cTile, cTile);
    EXPECT_EQ(plan.cTileNum, cTiles);
    EXPECT_EQ(plan.tasksPerCore, tasksPerCore);
    EXPECT_EQ(plan.stage1Cores, cores);
    EXPECT_EQ(plan.blockDim, cores);
    EXPECT_EQ(plan.tileM, tileM);
    EXPECT_EQ(plan.paramBytes, 256U);
    EXPECT_EQ(plan.tmpBytes, dt == ge::DT_FLOAT16 ? 128U : 256U);
    EXPECT_LE(12U * plan.paramBytes + plan.tmpBytes + 6U * plan.flowBytes, ub);
}
} // namespace

TEST_F(InstanceNormGradTiling, narrow_one_wave_112)
{
    ExpectNarrowPlan(16, 80000, 5, ge::DT_FLOAT16, 2, 3, 48, 1, 1302);
}
TEST_F(InstanceNormGradTiling, narrow_one_wave_151)
{
    ExpectNarrowPlan(5, 201824, 44, ge::DT_FLOAT16, 4, 11, 55, 1, 1302);
}
TEST_F(InstanceNormGradTiling, narrow_one_wave_080)
{
    ExpectNarrowPlan(14, 65379, 18, ge::DT_FLOAT16, 4, 5, 70, 1, 1302);
}
TEST_F(InstanceNormGradTiling, narrow_single_wave_091_preserved)
{
    ExpectNarrowPlan(3, 138632, 16, ge::DT_FLOAT16, 1, 16, 48, 1, 1302);
}
TEST_F(InstanceNormGradTiling, narrow_single_wave_083_preserved)
{
    ExpectNarrowPlan(13, 31552, 13, ge::DT_FLOAT16, 3, 5, 65, 1, 1302);
}
TEST_F(InstanceNormGradTiling, narrow_wider_row_guard_preserved)
{
    ExpectNarrowPlan(71, 8195, 17, ge::DT_FLOAT16, 9, 2, 71, 2, 1302);
}
TEST_F(InstanceNormGradTiling, narrow_fp32_one_wave)
{
    ExpectNarrowPlan(16, 80000, 5, ge::DT_FLOAT, 2, 3, 48, 1, 1297);
}
TEST_F(InstanceNormGradTiling, narrow_n_above_core_count_preserved)
{
    ExpectNarrowPlan(73, 8195, 16, ge::DT_FLOAT16, 16, 1, 37, 2, 1302);
}
TEST_F(InstanceNormGradTiling, narrow_one_wave_small_ub)
{
    ExpectNarrowPlan(16, 80000, 5, ge::DT_FLOAT16, 2, 3, 48, 1, 320, 65536U);
}

TEST_F(InstanceNormGradTiling, narrow_fp32_wider_row_guard_preserved)
{
    ExpectNarrowPlan(71, 8195, 9, ge::DT_FLOAT, 5, 2, 71, 2, 1297);
}

namespace {
ge::graphStatus RunExplicitNegative(const std::vector<int64_t>& dyDims, const std::vector<int64_t>& xDims,
                                    const std::vector<int64_t>& varDims, const std::vector<int64_t>& meanDims,
                                    const std::vector<int64_t>& gammaDims, uint64_t& tilingKey,
                                    ge::DataType dt = ge::DT_FLOAT, ge::DataType xDt = ge::DT_FLOAT,
                                    ge::DataType pdxDt = ge::DT_FLOAT, ge::DataType paramDt = ge::DT_UNDEFINED,
                                    ge::DataType pdgDt = ge::DT_UNDEFINED,
                                    const std::vector<std::vector<int64_t>>& outputDims = {},
                                    const std::vector<ge::Format>& inputFormats = {},
                                    const std::vector<ge::Format>& outputFormats = {})
{
    string compile_info_string = R"({
            "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                              "Intrinsic_fix_pipe_l0c2out": false,
                              "Intrinsic_data_move_l12ub": true,
                              "Intrinsic_data_move_l0c2ub": true,
                              "Intrinsic_data_move_out2l1_nd2nz": false,
                              "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                              "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                              "CORE_NUM": 64}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // tiling 从 CompileInfo 取平台参数（不走 PlatformInfo），此处按 Ascend950 规格填充。
    optiling::InstanceNormGradCompileInfo compile_info;
    compile_info.totalCoreNum = 64;
    compile_info.sysWorkspaceSize = 16U * 1024U * 1024U;
    compile_info.ubSizePlatForm = 245760U;
    compile_info.vectorLen = 256U; // VRegSize，单位字节
    compile_info.blockSize = 32U;
    compile_info.isRegBase = true;

    // 未显式指定时，variance/mean/gamma 与 pd_gamma/pd_beta 跟随 dy 的 dtype。
    ge::DataType pDt = (paramDt == ge::DT_UNDEFINED) ? dt : paramDt;
    ge::DataType gDt = (pdgDt == ge::DT_UNDEFINED) ? dt : pdgDt;

    auto op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    if (op_impl == nullptr || op_impl->tiling == nullptr) {
        ADD_FAILURE() << "InstanceNormGrad tiling implementation is not registered";
        return ge::GRAPH_FAILED;
    }
    auto tiling_func = op_impl->tiling;

    auto param = gert::TilingData::CreateCap(4096);
    if (param == nullptr) {
        ADD_FAILURE() << "Failed to allocate tiling data";
        return ge::GRAPH_FAILED;
    }
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    if (workspace_size_holder == nullptr) {
        ADD_FAILURE() << "Failed to allocate workspace size holder";
        return ge::GRAPH_FAILED;
    }
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::StorageShape dy = MakeShape(dyDims);
    gert::StorageShape x = MakeShape(xDims);
    gert::StorageShape var = MakeShape(varDims);
    gert::StorageShape mean = MakeShape(meanDims);
    gert::StorageShape gamma = MakeShape(gammaDims);
    gert::StorageShape pdx = MakeShape(outputDims.empty() ? xDims : outputDims[0]);
    gert::StorageShape pdg = MakeShape(outputDims.empty() ? gammaDims : outputDims[1]);
    gert::StorageShape pdb = MakeShape(outputDims.empty() ? gammaDims : outputDims[2]);

    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(5, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&dy, &x, &var, &mean, &gamma})
                      .OutputShapes({&pdx, &pdg, &pdb})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, dt, inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[0],
                                   inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[0])
                      .NodeInputTd(1, xDt, inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[1],
                                   inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[1])
                      .NodeInputTd(2, pDt, inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[2],
                                   inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[2])
                      .NodeInputTd(3, pDt, inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[3],
                                   inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[3])
                      .NodeInputTd(4, pDt, inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[4],
                                   inputFormats.empty() ? ge::FORMAT_NDHWC : inputFormats[4])
                      .NodeOutputTd(0, pdxDt, outputFormats.empty() ? ge::FORMAT_NDHWC : outputFormats[0],
                                    outputFormats.empty() ? ge::FORMAT_NDHWC : outputFormats[0])
                      .NodeOutputTd(1, gDt, outputFormats.empty() ? ge::FORMAT_NDHWC : outputFormats[1],
                                    outputFormats.empty() ? ge::FORMAT_NDHWC : outputFormats[1])
                      .NodeOutputTd(2, gDt, outputFormats.empty() ? ge::FORMAT_NDHWC : outputFormats[2],
                                    outputFormats.empty() ? ge::FORMAT_NDHWC : outputFormats[2])
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context == nullptr || tiling_context->GetPlatformInfo() == nullptr) {
        ADD_FAILURE() << "Failed to prepare tiling context or platform information";
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    auto ret = tiling_func(tiling_context);
    if (ret == ge::GRAPH_SUCCESS) {
        tilingKey = tiling_context->GetTilingKey();
    }
    return ret;
}
} // namespace

TEST_F(InstanceNormGradTiling, l2_probe_reject_bool)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key,
                                  ge::DT_BOOL, ge::DT_BOOL, ge::DT_BOOL),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, l2_probe_reject_bf16)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({2, 2, 4, 4, 32}, {2, 2, 4, 4, 32}, {2, 1, 1, 1, 32}, {2, 1, 1, 1, 32}, {32}, key,
                                  ge::DT_BF16, ge::DT_BF16, ge::DT_BF16),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, l2_probe_reject_original_output_shape_011)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({14, 21, 20, 47, 153}, {14, 21, 20, 47, 153}, {14, 1, 1, 1, 153}, {14, 1, 1, 1, 153},
                                  {153}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED,
                                  ge::DT_UNDEFINED, {{999, 999, 999, 999, 999}, {153}, {153}}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, l2_probe_reject_original_output_shape_012)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({30, 17, 36, 53, 62}, {30, 17, 36, 53, 62}, {30, 1, 1, 1, 62}, {30, 1, 1, 1, 62},
                                  {62}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED,
                                  ge::DT_UNDEFINED, {{30, 17, 36, 53, 62}, {999}, {62}}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, l2_probe_reject_original_output_shape_013)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({1, 90, 99, 53, 54}, {1, 90, 99, 53, 54}, {1, 1, 1, 1, 54}, {1, 1, 1, 1, 54}, {54},
                                  key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED,
                                  {{1, 90, 99, 53, 54}, {54}, {999}}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, l2_probe_dimval_inputs_are_valid_dimensions)
{
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_015");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({11, 17, 47, 70, 71}, {11, 17, 47, 70, 71}, {11, 1, 1, 1, 71}, {11, 1, 1, 1, 71},
                                      {71}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_016");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({25, 38, 12, 40, 98}, {25, 38, 12, 40, 98}, {25, 1, 1, 1, 98}, {25, 1, 1, 1, 98},
                                      {98}, key, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_017");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({6, 52, 27, 29, 295}, {6, 52, 27, 29, 295}, {6, 1, 1, 1, 295}, {6, 1, 1, 1, 295},
                                      {295}, key, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_018");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({12, 11, 58, 16, 266}, {12, 11, 58, 16, 266}, {12, 1, 1, 1, 266},
                                      {12, 1, 1, 1, 266}, {266}, key, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT),
                  ge::GRAPH_FAILED);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_019");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({20, 8, 19, 26, 70}, {20, 8, 19, 26, 70}, {20, 1, 1, 1, 70}, {20, 1, 1, 1, 70},
                                      {70}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_020");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({29, 2, 61, 58, 150}, {29, 2, 61, 58, 150}, {29, 1, 1, 1, 150},
                                      {29, 1, 1, 1, 150}, {150}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_021");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({20, 34, 33, 43, 26}, {20, 34, 33, 43, 26}, {20, 1, 1, 1, 26}, {20, 1, 1, 1, 26},
                                      {26}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_022");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({12, 40, 13, 83, 66}, {12, 40, 13, 83, 66}, {12, 1, 1, 1, 66}, {12, 1, 1, 1, 66},
                                      {66}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_023");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({31, 18, 39, 3, 506}, {31, 18, 39, 3, 506}, {31, 1, 1, 1, 506},
                                      {31, 1, 1, 1, 506}, {506}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_024");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({38, 21, 16, 65, 51}, {38, 21, 16, 65, 51}, {38, 1, 1, 1, 51}, {38, 1, 1, 1, 51},
                                      {51}, key, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_025");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({19, 6, 21, 100, 4}, {19, 6, 21, 100, 4}, {19, 1, 1, 1, 4}, {19, 1, 1, 1, 4}, {4},
                                      key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_026");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({5, 53, 34, 48, 94}, {5, 53, 34, 48, 94}, {5, 1, 1, 1, 94}, {5, 1, 1, 1, 94},
                                      {94}, key, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_027");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({1, 92, 14, 229, 119}, {1, 92, 14, 229, 119}, {1, 1, 1, 1, 119},
                                      {1, 1, 1, 1, 119}, {119}, key, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_028");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({5, 1, 206, 237, 178}, {5, 1, 206, 237, 178}, {5, 1, 1, 1, 178},
                                      {5, 1, 1, 1, 178}, {178}, key, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_029");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({26, 10, 45, 28, 73}, {26, 10, 45, 28, 73}, {26, 1, 1, 1, 73}, {26, 1, 1, 1, 73},
                                      {73}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT),
                  ge::GRAPH_SUCCESS);
    }
    {
        SCOPED_TRACE("InstanceNormGrad_L2_exc_dimval_030");
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({32, 26, 33, 10, 1}, {32, 26, 33, 10, 1}, {32, 1, 1, 1, 1}, {32, 1, 1, 1, 1}, {1},
                                      key, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16),
                  ge::GRAPH_SUCCESS);
    }
}

TEST_F(InstanceNormGradTiling, l2_probe_reject_original_mixed_input_012)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({30, 17, 36, 53, 62}, {30, 17, 36, 53, 62}, {30, 1, 1, 1, 62}, {30, 1, 1, 1, 62},
                                  {62}, key, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, fp32_two_block_one_wave_rangebound_024)
{
    ExpectNarrowPlan(19, 36593, 45, ge::DT_FLOAT, 15, 3, 57, 1, 648);
}
TEST_F(InstanceNormGradTiling, fp32_two_block_one_wave_small_ub)
{
    ExpectNarrowPlan(19, 36593, 45, ge::DT_FLOAT, 15, 3, 57, 1, 158, 65536U);
}

TEST_F(InstanceNormGradTiling, compact_half_c2_long_m)
{
    ExpectNarrowPlan(16, 76032, 2, ge::DT_FLOAT16, 2, 1, 16, 1, 10416);
}
TEST_F(InstanceNormGradTiling, compact_half_c3_long_m)
{
    ExpectNarrowPlan(23, 50325, 3, ge::DT_FLOAT16, 3, 1, 23, 1, 6944);
}
TEST_F(InstanceNormGradTiling, compact_float_c3_long_m)
{
    ExpectNarrowPlan(10, 44352, 3, ge::DT_FLOAT, 3, 1, 10, 1, 3458);
}

TEST_F(InstanceNormGradTiling, parallel_m_case189)
{
    NarrowPlanSnapshot plan;
    uint64_t key = 0;
    ASSERT_EQ(RunTiling({1, 1, 1, 487578, 14}, {1, 1, 1, 487578, 14}, {1, 1, 1, 1, 14}, {1, 1, 1, 1, 14}, {14}, key,
                        ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_UNDEFINED, &plan, 72,
                        253952U),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(key, 302U);
    EXPECT_EQ(plan.mSplit, 5U);
    EXPECT_EQ(plan.blockDim, 70U);
    EXPECT_EQ(plan.workspaceBytes, 16U * 1024U * 1024U + 71872U);
    EXPECT_LE(12U * plan.paramBytes + plan.tmpBytes + 6U * plan.flowBytes, 253952U);
}
TEST_F(InstanceNormGradTiling, parallel_m_case154)
{
    ExpectNarrowPlan(2, 355348, 15, ge::DT_FLOAT16, 1, 15, 60, 1, 1302);
}
TEST_F(InstanceNormGradTiling, parallel_m_ub_capacity_guard)
{
    ExpectNarrowPlan(1, 487578, 14, ge::DT_FLOAT16, 1, 14, 56, 1, 150, 32768U);
}

TEST_F(InstanceNormGradTiling, compact_half_mid_m_case226)
{
    ExpectNarrowPlan(14, 22540, 3, ge::DT_FLOAT16, 3, 1, 14, 1, 6944);
}
TEST_F(InstanceNormGradTiling, compact_float_mid_m_c3)
{
    ExpectNarrowPlan(14, 22540, 3, ge::DT_FLOAT, 3, 1, 14, 1, 3458);
}
TEST_F(InstanceNormGradTiling, compact_mid_threshold_upper)
{
    ExpectNarrowPlan(14, 16384, 3, ge::DT_FLOAT16, 3, 1, 14, 1, 6944);
}
TEST_F(InstanceNormGradTiling, compact_mid_threshold_lower_keeps_padded)
{
    ExpectNarrowPlan(14, 16383, 3, ge::DT_FLOAT16, 1, 3, 42, 1, 1302);
}

TEST_F(InstanceNormGradTiling, reject_original_format_001)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({24, 3, 72, 35, 67}, {24, 3, 72, 35, 67}, {24, 1, 1, 1, 67}, {24, 1, 1, 1, 67}, {67},
                                  key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  {{24, 3, 72, 35, 67}, {67}, {67}},
                                  {ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, reject_original_format_004)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({19, 26, 31, 7, 18}, {19, 26, 31, 7, 18}, {19, 1, 1, 1, 18}, {19, 1, 1, 1, 18}, {18},
                                  key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  {{19, 26, 31, 7, 18}, {18}, {18}},
                                  {ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, reject_original_format_005)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({4, 25, 39, 25, 350}, {4, 25, 39, 25, 350}, {4, 1, 1, 1, 350}, {4, 1, 1, 1, 350},
                                  {350}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  {{4, 25, 39, 25, 350}, {350}, {350}},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_ND},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, reject_original_format_006)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({3, 28, 38, 30, 262}, {3, 28, 38, 30, 262}, {3, 1, 1, 1, 262}, {3, 1, 1, 1, 262},
                                  {262}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  {{3, 28, 38, 30, 262}, {262}, {262}},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, reject_original_format_007)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({33, 34, 10, 26, 3}, {33, 34, 10, 26, 3}, {33, 1, 1, 1, 3}, {33, 1, 1, 1, 3}, {3},
                                  key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  {{33, 34, 10, 26, 3}, {3}, {3}},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, reject_original_format_008)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({25, 19, 30, 43, 44}, {25, 19, 30, 43, 44}, {25, 1, 1, 1, 44}, {25, 1, 1, 1, 44},
                                  {44}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  {{25, 19, 30, 43, 44}, {44}, {44}},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND},
                                  {ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND, ge::FORMAT_ND}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, reject_original_format_009)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({25, 4, 27, 85, 21}, {25, 4, 27, 85, 21}, {25, 1, 1, 1, 21}, {25, 1, 1, 1, 21}, {21},
                                  key, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                  {{25, 4, 27, 85, 21}, {21}, {21}},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND},
                                  {ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, ge::FORMAT_ND}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, reject_original_format_010)
{
    uint64_t key = 0;
    EXPECT_EQ(RunExplicitNegative({24, 35, 11, 53, 65}, {24, 35, 11, 53, 65}, {24, 1, 1, 1, 65}, {24, 1, 1, 1, 65},
                                  {65}, key, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  {{24, 35, 11, 53, 65}, {65}, {65}},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND},
                                  {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ}),
              ge::GRAPH_FAILED);
}

TEST_F(InstanceNormGradTiling, formats_keep_nd_and_ndhwc_supported)
{
    for (auto dt : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
        for (auto format : {ge::FORMAT_ND, ge::FORMAT_NDHWC}) {
            uint64_t key = 0;
            EXPECT_EQ(RunExplicitNegative({2, 3, 4, 5, 7}, {2, 3, 4, 5, 7}, {2, 1, 1, 1, 7}, {2, 1, 1, 1, 7}, {7}, key,
                                          dt, dt, dt, dt, dt, {}, std::vector<ge::Format>(5, format),
                                          std::vector<ge::Format>(3, format)),
                      ge::GRAPH_SUCCESS);
        }
    }
}
TEST_F(InstanceNormGradTiling, formats_rejected_before_empty_dispatch)
{
    for (uint32_t slot = 0; slot < 8; ++slot) {
        SCOPED_TRACE(slot);
        std::vector<ge::Format> inputs(5, ge::FORMAT_ND), outputs(3, ge::FORMAT_ND);
        if (slot < 5) {
            inputs[slot] = ge::FORMAT_FRACTAL_NZ;
        } else {
            outputs[slot - 5] = ge::FORMAT_FRACTAL_NZ;
        }
        uint64_t key = 0;
        EXPECT_EQ(RunExplicitNegative({2, 0, 3}, {2, 0, 3}, {2, 1, 3}, {2, 1, 3}, {3}, key, ge::DT_FLOAT, ge::DT_FLOAT,
                                      ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, {}, inputs, outputs),
                  ge::GRAPH_FAILED);
    }
}
TEST_F(InstanceNormGradTiling, formats_keep_empty_nd_and_ndhwc_supported)
{
    for (auto dt : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
        for (auto format : {ge::FORMAT_ND, ge::FORMAT_NDHWC}) {
            uint64_t key = 0;
            EXPECT_EQ(RunExplicitNegative({2, 0, 3}, {2, 0, 3}, {2, 1, 3}, {2, 1, 3}, {3}, key, dt, dt, dt, dt, dt, {},
                                          std::vector<ge::Format>(5, format), std::vector<ge::Format>(3, format)),
                      ge::GRAPH_SUCCESS);
            EXPECT_EQ(key, 500U);
        }
    }
}
