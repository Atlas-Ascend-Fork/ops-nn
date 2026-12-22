/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/continuous_vector.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"
#include "ut_op_util.h"
#include "../../../../op_host/arch35/lrn_tiling.h"
#if __has_include("LRNTiling_tiling.h")
#include "LRNTiling_tiling.h"
#define LRN_HAS_GENERATED_TILING 1
#else
#define LRN_HAS_GENERATED_TILING 0
#endif

using namespace ge;
using namespace ut_util;

// ====================================================================
// Tiling key encoding (generated LRNTilingKey_tilingkey.h; the host packs
// the ACTUAL candidate values via GET_TPL_TILING_KEY, which encodes each
// field's candidate INDEX in declaration order from bit 0):
//   HwTile:   2 bits, values [128]                -> index 0 (bits 1-0)
//   CChunk:   2 bits, values [64]                 -> index 0 (bits 3-2)
//   RTier:    3 bits, values [0,1,2,4,8,16,32,48] -> index j (bits 6-4)
//   TaskMode: 3 bits, values [0,1,2,3,4]          -> index m (bits 9-7)
//   key = j << 4 | m << 7
// The host picks (op_host/arch35/lrn_tiling.cpp):
//   mode: C <= 64 -> BATCH (m=1, no halo -> tier 0), additionally
//         r >= C-1 -> BATCH_WHOLE (m=2, tier 0); C > 64 -> CHUNK (m=0);
//         data_format=NHWC -> NHWC (m=3, tier from the r ladder) or, when
//         C is a power of two in {8,16,32}, NHWC_PACK (m=4, tier 0)
//   tier (CHUNK and NHWC): smallest candidate >= depth_radius:
//   r=0        -> tier 0  -> j=0
//   r=1        -> tier 1  -> j=1
//   r=2        -> tier 2  -> j=2
//   r=3..4     -> tier 4  -> j=3
//   r=5..8     -> tier 8  -> j=4
//   r=9..16    -> tier 16 -> j=5
//   r=17..32   -> tier 32 -> j=6
//   r=33..48   -> tier 48 -> j=7
// So: CHUNK keys are 0/16/32/48/64/80/96/112 (unchanged by the mode
// field, m=0 contributes 0); BATCH tier0 = 128; BATCH_WHOLE tier0 = 256;
// NHWC = 384 + (j << 4); NHWC_PACK tier0 = 512.
// ====================================================================

// Raw payload written by PyPTO's generated LRNTiling (plain struct): 5 x int64_t then 3 x float.
struct LRNTilingView {
    int64_t n;
    int64_t c;
    int64_t hw;
    int64_t r;
    int64_t nb;
    float bias;
    float alpha;
    float beta;
};
static_assert(offsetof(LRNTilingView, bias) == 5 * sizeof(int64_t),
              "LRNTilingView must mirror the generated LRNTiling field order");
static_assert(offsetof(LRNTilingView, beta) + sizeof(float) == 52,
              "LRNTilingView payload must be 5 x int64_t + 3 x float");
constexpr size_t kLRNTilingPayloadSize = 52;
#if LRN_HAS_GENERATED_TILING
static_assert(offsetof(LRNTiling, n) == 0 && offsetof(LRNTiling, c) == sizeof(int64_t) &&
                  offsetof(LRNTiling, hw) == 2 * sizeof(int64_t) && offsetof(LRNTiling, r) == 3 * sizeof(int64_t) &&
                  offsetof(LRNTiling, nb) == 4 * sizeof(int64_t) && offsetof(LRNTiling, bias) == 5 * sizeof(int64_t) &&
                  offsetof(LRNTiling, alpha) == 5 * sizeof(int64_t) + sizeof(float) &&
                  offsetof(LRNTiling, beta) == 5 * sizeof(int64_t) + 2 * sizeof(float) &&
                  offsetof(LRNTiling, beta) + sizeof(float) == kLRNTilingPayloadSize,
              "generated LRNTiling layout drifted from the 5 x int64_t + 3 x float payload");
#endif

struct LrnCase {
    std::vector<int64_t> shape;
    ge::DataType dtype;
    int64_t depthRadius;
    float bias;
    float alpha;
    float beta;
    std::string normRegion;
    std::string socVersion;
    uint64_t expectKey;
    bool expectSuccess;
    std::string dataFormat = "NCHW";
    int attrCount = 6;
};

static gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    for (int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

template <typename T>
static void SetPlatformRes(T* platformInfo, std::map<std::string, std::string>& socInfos,
                           std::map<std::string, std::string>& aicoreSpec,
                           std::map<std::string, std::string>& intrinsics,
                           std::map<std::string, std::string>& socVersion)
{
    platformInfo->SetPlatformRes("SoCInfo", socInfos);
    platformInfo->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo->SetCoreNumByCoreType("AICore");
    platformInfo->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    platformInfo->SetPlatformRes("version", socVersion);
}

static void DoCase(const LrnCase& c)
{
    const std::string opType = "LRN";
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tilingFn = opImpl->tiling;
    auto tilingParseFn = opImpl->tiling_parse;
    ASSERT_NE(tilingFn, nullptr);
    ASSERT_NE(tilingParseFn, nullptr);

    // Ascend950 SoC info. UB_SIZE = 253952 B is the real a5 vector-core UB span the tiling
    // feasibility check compares against (worst tier/dtype need 229376 B); CORE_NUM = 40 AIV.
    const std::string compileInfoStr = R"({
        "hardware_info": {
            "BT_SIZE": 0,
            "load3d_constraints": "1",
            "Intrinsic_fix_pipe_l0c2out": false,
            "Intrinsic_data_move_l12ub": true,
            "Intrinsic_data_move_l0c2ub": true,
            "Intrinsic_data_move_out2l1_nd2nz": false,
            "UB_SIZE": 253952,
            "L2_SIZE": 201326592,
            "L1_SIZE": 524288,
            "L0A_SIZE": 65536,
            "L0B_SIZE": 65536,
            "L0C_SIZE": 131072,
            "CORE_NUM": 40
        }
    })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);
    const std::string npuArch = c.socVersion == "Ascend310P" ? "2001" : "3510";
    std::map<std::string, std::string> socVersion = {{"Short_SoC_version", c.socVersion}, {"NpuArch", npuArch}};

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::LRNCompileInfo compileInfo = {};

    // tilingParseFunc simulate
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoStr.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    auto* parsePlatform = kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo();
    ASSERT_TRUE(parsePlatform->Init());
    SetPlatformRes(parsePlatform, socInfos, aicoreSpec, intrinsics, socVersion);
    ASSERT_EQ(tilingParseFn(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    // tilingFunc simulate
    gert::StorageShape xShape = MakeShape(c.shape);
    gert::StorageShape yShape = MakeShape(c.shape);
    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    ASSERT_NE(workspaceHolder, nullptr);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    if (c.attrCount > 0) {
        attrs.emplace_back("depth_radius", Ops::NN::AnyValue::CreateFrom<int64_t>(c.depthRadius));
    }
    if (c.attrCount > 1) {
        attrs.emplace_back("bias", Ops::NN::AnyValue::CreateFrom<float>(c.bias));
    }
    if (c.attrCount > 2) {
        attrs.emplace_back("alpha", Ops::NN::AnyValue::CreateFrom<float>(c.alpha));
    }
    if (c.attrCount > 3) {
        attrs.emplace_back("beta", Ops::NN::AnyValue::CreateFrom<float>(c.beta));
    }
    if (c.attrCount > 4) {
        attrs.emplace_back("norm_region", Ops::NN::AnyValue::CreateFrom<std::string>(c.normRegion));
    }
    if (c.attrCount > 5) {
        attrs.emplace_back("data_format", Ops::NN::AnyValue::CreateFrom<std::string>(c.dataFormat));
    }
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1}, {1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, c.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, c.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs(attrs)
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    ASSERT_NE(tilingContext->GetAttrs(), nullptr);
    ASSERT_EQ(tilingContext->GetAttrs()->GetAttrNum(), static_cast<size_t>(c.attrCount));
    SetPlatformRes(tilingContext->GetPlatformInfo(), socInfos, aicoreSpec, intrinsics, socVersion);

    if (c.expectSuccess) {
        EXPECT_EQ(tilingFn(tilingContext), ge::GRAPH_SUCCESS);
        EXPECT_EQ(tilingContext->GetTilingKey(), c.expectKey);
        auto* rawTiling = tilingContext->GetRawTilingData();
        ASSERT_NE(rawTiling, nullptr);
        ASSERT_GE(rawTiling->GetDataSize(), kLRNTilingPayloadSize);
        LRNTilingView view{};
        std::memcpy(&view, rawTiling->GetData(), kLRNTilingPayloadSize);
        EXPECT_EQ(view.r, c.attrCount > 0 ? c.depthRadius : 5);
        EXPECT_FLOAT_EQ(view.bias, c.attrCount > 1 ? c.bias : 1.0f);
        EXPECT_FLOAT_EQ(view.alpha, c.attrCount > 2 ? c.alpha : 1.0f);
        EXPECT_FLOAT_EQ(view.beta, c.attrCount > 3 ? c.beta : 0.5f);
    } else {
        EXPECT_EQ(tilingFn(tilingContext), ge::GRAPH_FAILED);
    }
}

// Success case: bias=1, alpha=1, beta=0.5, norm_region=ACROSS_CHANNELS, SoC Ascend950
static void RunCase(const std::vector<int64_t>& shape, ge::DataType dtype, int64_t depthRadius, uint64_t expectKey,
                    const std::string& dataFormat = "NCHW")
{
    DoCase({shape, dtype, depthRadius, 1.0f, 1.0f, 0.5f, "ACROSS_CHANNELS", "Ascend950", expectKey, true, dataFormat});
}

static void RunFail(const std::vector<int64_t>& shape, ge::DataType dtype, int64_t depthRadius, float bias, float alpha,
                    const std::string& normRegion, const std::string& socVersion)
{
    DoCase({shape, dtype, depthRadius, bias, alpha, 0.5f, normRegion, socVersion, 0, false});
}

static void RunFailDataFormat(const std::vector<int64_t>& shape, ge::DataType dtype, const std::string& dataFormat)
{
    DoCase({shape, dtype, 2, 1.0f, 1.0f, 0.5f, "ACROSS_CHANNELS", "Ascend950", 0, false, dataFormat});
}

class LRNTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LRNTilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "LRNTilingTest TearDown" << std::endl; }
};

// ====================================================================
// Success cases — one per RTier candidate (keys 0/16/32/48/64/80/96/112)
// ====================================================================

// fp16, r=2 -> tier 2 -> key 32; C=65 (one c_chunk + 1 row, first C above
// the BATCH boundary), HW=128 (one hw_tile)
TEST_F(LRNTilingTest, fp16_r2_tier2) { RunCase({2, 65, 8, 16}, ge::DT_FLOAT16, 2, 32); }

// fp16, C=64 (BATCH boundary: the largest C that still batches whole
// images), r=2 < C-1 -> BATCH, tier 0 -> key 128; HW=128 (one hw_tile)
TEST_F(LRNTilingTest, fp16_c64_batch) { RunCase({2, 64, 8, 16}, ge::DT_FLOAT16, 2, 128); }

// fp32, r=5 -> tier 8 -> key 64; C=128 (two c_chunks), HW=128
TEST_F(LRNTilingTest, fp32_r5_tier8) { RunCase({1, 128, 4, 32}, ge::DT_FLOAT, 5, 64); }

// fp16, r=0, C=8 <= 64 -> BATCH (r=0 < C-1), tier 0 -> key 128;
// HW=6 < hw_tile=128 (column tail block)
TEST_F(LRNTilingTest, fp16_r0_batch_hw_tail) { RunCase({1, 8, 2, 3}, ge::DT_FLOAT16, 0, 128); }

// fp32, r=48 (contract max) -> tier 48 -> key 112; C=100 (tail c_chunk of 36
// rows), HW=35 (column tail). Worst-case UB span (fp32, tier48):
// (2*160 + 2*64) * 128 * 4 = 229376 B <= UB 253952 B.
TEST_F(LRNTilingTest, fp32_r48_tier48_worst_ub) { RunCase({1, 100, 5, 7}, ge::DT_FLOAT, 48, 112); }

// fp16, r=33 -> tier 48 -> key 112; C=65 (tail c_chunk), HW=130 (2 hw blocks,
// second one a 2-column tail), N=3 -> totalTasks = 3*2*2 = 12
TEST_F(LRNTilingTest, fp16_r33_tier48_both_tails) { RunCase({3, 65, 1, 130}, ge::DT_FLOAT16, 33, 112); }

// fp32, r=32 -> tier 32 -> key 96; C=200, HW=9 (column tail)
TEST_F(LRNTilingTest, fp32_r32_tier32) { RunCase({2, 200, 3, 3}, ge::DT_FLOAT, 32, 96); }

// fp16, r=16 -> tier 16 -> key 80; C=300 (5 c_chunks), HW=4
TEST_F(LRNTilingTest, fp16_r16_tier16) { RunCase({1, 300, 2, 2}, ge::DT_FLOAT16, 16, 80); }

// fp16, r=3 -> tier 4 -> key 48 (tier ladder: r=3,4 both select tier 4)
TEST_F(LRNTilingTest, fp16_r3_tier4) { RunCase({1, 300, 2, 2}, ge::DT_FLOAT16, 3, 48); }

// fp32, r=1, C=100 > 64 -> CHUNK, tier 1 -> key 16 (the minimal-window
// tier ladder entry, exercised through the CHUNK path)
TEST_F(LRNTilingTest, fp32_r1_tier1_chunk) { RunCase({1, 100, 1, 1}, ge::DT_FLOAT, 1, 16); }

// fp32, minimal 1x1x1x1 tensor: C=1 <= 64 and r=1 >= C-1=0 -> BATCH_WHOLE,
// tier 0 -> key 256
TEST_F(LRNTilingTest, fp32_c1_batch_whole_minimal) { RunCase({1, 1, 1, 1}, ge::DT_FLOAT, 1, 256); }

// fp32, the perf-regression shape (5000, 3, 2, 2): C=3 <= 64 and
// r=2 >= C-1=2 -> BATCH_WHOLE, tier 0 -> key 256
TEST_F(LRNTilingTest, fp32_c3_r2_batch_whole_n5000) { RunCase({5000, 3, 2, 2}, ge::DT_FLOAT, 2, 256); }

TEST_F(LRNTilingTest, fp16_data_format_nchw_explicit) { RunCase({2, 65, 8, 16}, ge::DT_FLOAT16, 2, 32, "NCHW"); }

// data_format=NHWC: shape is [N,H,W,C]; r=2 -> tier 2 (j=2), mode NHWC (m=3)
// -> key = 2<<4 | 3<<7 = 32 + 384 = 416. Same key for both dtypes (dtype is a
// separate specialization dimension).
TEST_F(LRNTilingTest, fp16_data_format_nhwc) { RunCase({2, 8, 16, 64}, ge::DT_FLOAT16, 2, 416, "NHWC"); }
TEST_F(LRNTilingTest, fp32_data_format_nhwc) { RunCase({2, 8, 16, 64}, ge::DT_FLOAT, 2, 416, "NHWC"); }
// NHWC with C > cChunk (multi channel-block) and a larger window tier.
// C=200 -> 4 channel blocks; r=5 -> tier 8 (j=4) -> key = 64 | 384 = 448.
TEST_F(LRNTilingTest, fp16_data_format_nhwc_multiblock) { RunCase({1, 4, 4, 200}, ge::DT_FLOAT16, 5, 448, "NHWC"); }
// Small-C packed NHWC: C in {8,16,32} (power of two) -> NHWC_PACK mode (m=4),
// tier 0 -> key = 4<<7 = 512. C=16 and C=32 both pack.
TEST_F(LRNTilingTest, fp16_data_format_nhwc_pack_c16) { RunCase({2, 8, 16, 16}, ge::DT_FLOAT16, 2, 512, "NHWC"); }
TEST_F(LRNTilingTest, fp32_data_format_nhwc_pack_c32) { RunCase({1, 4, 4, 32}, ge::DT_FLOAT, 5, 512, "NHWC"); }

// ====================================================================
// Error cases — the tiling fail-closes with ge::GRAPH_FAILED
// ====================================================================

// depth_radius = -1 (must be in [0, 48])
TEST_F(LRNTilingTest, err_depth_radius_negative)
{
    RunFail({2, 64, 8, 16}, ge::DT_FLOAT16, -1, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

// depth_radius = 49 (above the contract upper bound 48)
TEST_F(LRNTilingTest, err_depth_radius_over_max)
{
    RunFail({2, 64, 8, 16}, ge::DT_FLOAT16, 49, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

// bias = 0 (must be > 0 so that norm > 0 for the ln path)
TEST_F(LRNTilingTest, err_bias_zero)
{
    RunFail({2, 64, 8, 16}, ge::DT_FLOAT16, 2, 0.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

// alpha = -1.0 (must be > 0)
TEST_F(LRNTilingTest, err_alpha_negative)
{
    RunFail({2, 64, 8, 16}, ge::DT_FLOAT16, 2, 1.0f, -1.0f, "ACROSS_CHANNELS", "Ascend950");
}

// norm_region = "WITHIN_CHANNELS" (only ACROSS_CHANNELS is supported)
TEST_F(LRNTilingTest, err_norm_region_within_channels)
{
    RunFail({2, 64, 8, 16}, ge::DT_FLOAT16, 2, 1.0f, 1.0f, "WITHIN_CHANNELS", "Ascend950");
}

TEST_F(LRNTilingTest, err_data_format_invalid) { RunFailDataFormat({2, 64, 8, 16}, ge::DT_FLOAT16, "ND"); }

// x is 3-D (must be 4-D NCHW)
TEST_F(LRNTilingTest, err_x_rank3)
{
    RunFail({2, 64, 128}, ge::DT_FLOAT16, 2, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

// x has a negative dim (H = -1: an unresolved dynamic dim must not reach tiling)
TEST_F(LRNTilingTest, err_x_dim_negative)
{
    RunFail({2, 64, -1, 16}, ge::DT_FLOAT16, 2, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

// every dim of x is -1 (NCHW and NHWC)
TEST_F(LRNTilingTest, err_x_all_dims_unknown_nchw)
{
    RunFail({-1, -1, -1, -1}, ge::DT_FLOAT, 2, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

TEST_F(LRNTilingTest, err_x_all_dims_unknown_nhwc)
{
    DoCase({{-1, -1, -1, -1}, ge::DT_FLOAT, 2, 1.0f, 1.0f, 0.5f, "ACROSS_CHANNELS", "Ascend950", 0, false, "NHWC"});
}

// H * W = 2^63 overflows int64_t (NCHW and NHWC)
TEST_F(LRNTilingTest, err_x_hw_overflow_nchw)
{
    RunFail({1, 16, 2147483648LL, 4294967296LL}, ge::DT_FLOAT, 2, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

TEST_F(LRNTilingTest, err_x_hw_overflow_nhwc)
{
    DoCase({{1, 2147483648LL, 4294967296LL, 16},
            ge::DT_FLOAT,
            2,
            1.0f,
            1.0f,
            0.5f,
            "ACROSS_CHANNELS",
            "Ascend950",
            0,
            false,
            "NHWC"});
}

// H * W = 2^32 fits but N * H * W = 2^64 overflows int64_t
TEST_F(LRNTilingTest, err_x_nhw_overflow)
{
    RunFail({4294967296LL, 16, 65536, 65536}, ge::DT_FLOAT, 2, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

// x dtype = BF16 (only FLOAT16 / FLOAT are supported)
TEST_F(LRNTilingTest, err_x_dtype_bf16)
{
    RunFail({2, 64, 8, 16}, ge::DT_BF16, 2, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend950");
}

// SoC version = Ascend310P (not a regbase-arch SoC)
TEST_F(LRNTilingTest, err_soc_310p)
{
    RunFail({2, 64, 8, 16}, ge::DT_FLOAT16, 2, 1.0f, 1.0f, "ACROSS_CHANNELS", "Ascend310P");
}

// GE graphs may omit OPTIONAL attrs that equal the op-def defaults. Every missing
// suffix must fall back to the prototype defaults and remain observable in tiling data.
TEST_F(LRNTilingTest, missing_optional_attrs_prefix_uses_defaults)
{
    for (int attrCount = 0; attrCount <= 6; ++attrCount) {
        DoCase({{2, 65, 8, 16},
                ge::DT_FLOAT16,
                5,
                1.0f,
                1.0f,
                0.5f,
                "ACROSS_CHANNELS",
                "Ascend950",
                64,
                true,
                "NCHW",
                attrCount});
    }
}

TEST_F(LRNTilingTest, partial_explicit_depth_radius_keeps_value_and_defaults_rest)
{
    DoCase({{2, 65, 8, 16}, ge::DT_FLOAT16, 2, 1.0f, 1.0f, 0.5f, "ACROSS_CHANNELS", "Ascend950", 32, true, "NCHW", 1});
}

TEST_F(LRNTilingTest, explicit_non_default_optional_attrs_are_observed)
{
    DoCase(
        {{2, 8, 16, 64}, ge::DT_FLOAT16, 2, 2.0f, 3.0f, 0.25f, "ACROSS_CHANNELS", "Ascend950", 416, true, "NHWC", 6});
}
