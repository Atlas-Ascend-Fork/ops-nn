/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>

#include "graph/types.h"
#include "platform/platform_infos_def.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_host/arch35/bn3_d_training_reduce_grad_tiling_arch35.h"
#include "../../../../op_kernel/arch35/bn3_d_training_reduce_grad_struct.h"

using namespace std;
using namespace ge;

namespace {

constexpr int64_t kPerBufBytes = 65536; // (ubSize / PHYS_NODES) & ~31 参考值，ubSize = 262144

// 构造公共 Tiling 纯公式输入：8 个张量（0=grads、1=x、2..6=5 个通道参数、7=y）
optiling::PublicTilingInputs MakePublicInputs(ge::DataType dtype, ge::Format format, const vector<int64_t>& gradShape,
                                              int64_t paramLen, float epsilon)
{
    optiling::PublicTilingInputs in{};
    for (int32_t i = 0; i < 8; i++) {
        in.ranks[i] = (i < 2 || i == 7) ? 5 : 1;
        for (int32_t d = 0; d < 5; d++) {
            in.shapes[i][d] = 0;
        }
        in.dtypes[i] = (i >= 2 && i <= 6) ? ge::DT_FLOAT : dtype;
        in.formats[i] = (i >= 2 && i <= 6) ? ge::FORMAT_ND : format;
    }
    for (int32_t d = 0; d < 5; d++) {
        in.shapes[0][d] = gradShape[d];
        in.shapes[1][d] = gradShape[d];
        in.shapes[7][d] = gradShape[d];
    }
    for (int32_t i = 2; i <= 6; i++) {
        in.shapes[i][0] = paramLen;
    }
    in.epsilon = epsilon;
    return in;
}

// 构造 Branch0 Tiling 纯公式输入（rank ∈ [1,4]）
void FillNormalShapes(optiling::Branch0TilingInputs& in, const vector<int64_t>& bro, const vector<int64_t>& paramBro)
{
    in.rank = static_cast<int32_t>(bro.size());
    for (int32_t d = 0; d < static_cast<int32_t>(bro.size()); d++) {
        in.maxBroShape[d] = bro[d];
    }
    for (int32_t i = 0; i < 7; i++) {
        const vector<int64_t>& src = (i < 2) ? bro : paramBro;
        for (int32_t d = 0; d < static_cast<int32_t>(bro.size()); d++) {
            in.normalInputShapes[i][d] = src[d];
        }
    }
    for (int32_t d = 0; d < static_cast<int32_t>(bro.size()); d++) {
        in.normalOutputShapes[0][d] = bro[d];
    }
}

} // namespace

class Bn3DTrainingReduceGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Bn3DTrainingReduceGradTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Bn3DTrainingReduceGradTilingTest TearDown" << std::endl; }
};

// ============================================================================
// 公共 Tiling：常规 5D NCDHW 正例（key=1 / RANK=8）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, public_tiling_ncdhw_key1)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kOk);
    EXPECT_EQ(out.channelAxis, 1); // NCDHW 通道轴 = dim1
    EXPECT_EQ(out.num, 240);       // num = 2*4*5*6
    EXPECT_EQ(out.rank, 5);
    EXPECT_EQ(out.mapped, 8);
    EXPECT_EQ(out.tilingKey, 1);
    const vector<int64_t> expectBro = {2, 3, 4, 5, 6};
    for (int32_t d = 0; d < 5; d++) {
        EXPECT_EQ(out.maxBroShape[d], expectBro[d]);
        EXPECT_EQ(out.normalInputShapes[0][d], expectBro[d]);  // grads
        EXPECT_EQ(out.normalOutputShapes[0][d], expectBro[d]); // y
    }
    const vector<int64_t> expectParam = {1, 3, 1, 1, 1}; // 参数张量：C 置 dim1
    for (int32_t d = 0; d < 5; d++) {
        EXPECT_EQ(out.normalInputShapes[2][d], expectParam[d]);
    }
}

// ============================================================================
// 公共 Tiling：常规 5D NDHWC 正例（通道轴 = dim4）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, public_tiling_ndhwc_key1)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NDHWC, {2, 3, 4, 5, 6}, 6, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kOk);
    EXPECT_EQ(out.channelAxis, 4); // NDHWC 通道轴 = dim4
    EXPECT_EQ(out.num, 120);       // num = 2*3*4*5
    EXPECT_EQ(out.rank, 5);
    EXPECT_EQ(out.mapped, 8);
    EXPECT_EQ(out.tilingKey, 1);
    const vector<int64_t> expectParam = {1, 1, 1, 1, 6}; // 参数张量：C 置 dim4
    for (int32_t d = 0; d < 5; d++) {
        EXPECT_EQ(out.normalInputShapes[2][d], expectParam[d]);
    }
}

// ============================================================================
// 公共 Tiling：C=1 通道轴挤压（去 1 后有效 rank=4 → key=0 / RANK=4）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, public_tiling_branch0_key0)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 1, 4, 5, 6}, 1, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kOk);
    EXPECT_EQ(out.channelAxis, 1);
    EXPECT_EQ(out.num, 240); // num = 2*4*5*6
    EXPECT_EQ(out.rank, 4);  // dim1 在全部输入输出上均为 1，被 squeeze
    EXPECT_EQ(out.mapped, 4);
    EXPECT_EQ(out.tilingKey, 0);
    const vector<int64_t> expectBro = {2, 4, 5, 6};
    for (int32_t d = 0; d < 4; d++) {
        EXPECT_EQ(out.maxBroShape[d], expectBro[d]);
        EXPECT_EQ(out.normalInputShapes[0][d], expectBro[d]); // grads
    }
    const vector<int64_t> expectParam = {1, 1, 1, 1};
    for (int32_t d = 0; d < 4; d++) {
        EXPECT_EQ(out.normalInputShapes[2][d], expectParam[d]);
    }
}

// ============================================================================
// 公共 Tiling：严格双格式——5D ND（布局未声明）被 format 校验拒绝，不推断通道轴
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, public_tiling_nd_format_rejected)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_ND, {2, 4, 5, 6, 3}, 3, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kFormatError);
}

// ============================================================================
// 公共 Tiling：1-D 参数（diff_scale/scale/offset/mean 类）不校验 format——图编译期
// 可能统一刷成 NCDHW，任意参数 format 均不影响校验结果
TEST_F(Bn3DTrainingReduceGradTilingTest, public_tiling_params_format_ignored)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    for (int32_t i = 2; i <= 6; i++) {
        in.formats[i] = ge::FORMAT_NCDHW; // 模拟 9.2.0 图编译统一刷新
    }
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kOk);
}

// ============================================================================
// 公共 Tiling：bf16 / fp16 dtype 正例（def 注册三档 dtype，tiling dtype 校验须放行）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, public_tiling_bf16)
{
    auto in = MakePublicInputs(ge::DT_BF16, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kOk);
    EXPECT_EQ(out.channelAxis, 1);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, public_tiling_fp16)
{
    auto in = MakePublicInputs(ge::DT_FLOAT16, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kOk);
    EXPECT_EQ(out.channelAxis, 1);
}

// 公共 Tiling：错误码（空 tensor / shape 不一致 / dtype / format / attr）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, error_null_input)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 0, 4, 5, 6}, 3, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kNullInput);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, error_shape_mismatch)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 4, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kShapeMismatch);
}

// ============================================================================
// 公共 Tiling：空 tensor 逐轴枚举（0 依次置于 dim0..dim4）→ kNullInput
//   README「任一维为 0 时返回错误」需逐轴回归，不只通道轴。
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, error_null_input_each_axis)
{
    for (int32_t axis = 0; axis < 5; ++axis) {
        vector<int64_t> shape = {2, 3, 4, 5, 6};
        shape[axis] = 0;
        auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, shape, 3, 0.0001f);
        optiling::PublicTilingOutput out{};
        EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kNullInput) << "axis=" << axis;
    }
}

// ============================================================================
// 公共 Tiling：输出 y 空 tensor（任一维为 0）→ kNullInput
//   y 的 shape 由 InferShape 强制等于 grads，tiling 侧独立复检（防线不退化）。
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, error_null_input_output_y)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    in.shapes[7][3] = 0; // 仅输出 y 的 dim3 置 0
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kNullInput);
}

// ============================================================================
// 公共 Tiling：输出 y 与 grads 逐维一致（CODE.04/1）→ kShapeMismatch
//   InferShape 会强制 y=grads，但绕过 shape 推导直接调 tiling 时必须独立拒绝；
//   CheckBroadcastShape 对 size-1 轴跳过比较，不能作为防线。
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, error_output_y_dim_smaller)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    in.shapes[7][1] = 1; // y dim1=1 vs grads 3（广播语义会放行）
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kShapeMismatch);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, error_output_y_dim_larger)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    in.shapes[7][4] = 7; // y dim4=7 vs grads 6
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kShapeMismatch);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, error_output_y_dim_smaller_ndhwc)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NDHWC, {2, 3, 4, 5, 6}, 6, 0.0001f);
    in.shapes[7][4] = 1; // NDHWC 通道轴 dim4：y=1 vs grads 6
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kShapeMismatch);
}

// ============================================================================
// 公共 Tiling：参数长度 != 通道数 C（format-aware）→ kShapeMismatch
//   NDHWC 通道轴为 dim4=6，paramLen=3 不匹配；不依赖 CheckBroadcastShape 的
//   size-1 广播宽松语义（paramLen=1 而 C>1 也必须拒绝）。
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, error_param_len_mismatch)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NDHWC, {2, 3, 4, 5, 6}, 3, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kShapeMismatch);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, error_param_len_one_mismatch)
{
    // paramLen=1 而 C>1：广播语义会放行，5.5 校验必须拒绝（静默算错点）
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 1, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kShapeMismatch);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, error_dtype)
{
    auto in = MakePublicInputs(ge::DT_FLOAT16, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    in.dtypes[2] = ge::DT_FLOAT16; // 参数张量必须为 FLOAT
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kDtypeError);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, error_format)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0001f);
    in.formats[1] = ge::FORMAT_NDHWC; // grads 与 x format 必须一致
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kFormatError);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, error_attr)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kAttrError);
}

// ============================================================================
// 分支 Tiling：Branch-0（rank=4，单 tile 整张量装下）
//   maxBroShape=(2,4,5,6)、perBufBytes=65536、coreNum=32
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, branch0_compute_single_tile)
{
    optiling::Branch0TilingInputs in{};
    FillNormalShapes(in, {2, 4, 5, 6}, {1, 1, 1, 1});
    in.perBufBytes = kPerBufBytes;
    in.coreNum = 32;
    in.epsilon = 0.0001f;
    in.num = 240;

    BN3DTrainingReduceGradTilingData<4> out{};
    optiling::ComputeBranch0Tiling(in, out);

    // UB 切分：240 元素 < 16384（perBufBytes/4）→ 整张量单 tile
    EXPECT_EQ(out.split.axis, 0);
    EXPECT_EQ(out.split.aI, 2);
    EXPECT_EQ(out.split.aO, 1);
    EXPECT_EQ(out.split.aITail, 2);
    // 多核切分：totalTiles=1 → numCores=1
    EXPECT_EQ(out.multicore.numCores, 1);
    EXPECT_EQ(out.multicore.totalTiles, 1);
    EXPECT_EQ(out.multicore.tilesMain, 1);
    EXPECT_EQ(out.multicore.coresTail, 0);
    // 字段填充（delta = 4 - 4 = 0，无前补右移）
    EXPECT_EQ(out.rank, 4);
    EXPECT_EQ(out.perBufBytes, kPerBufBytes);
    EXPECT_EQ(out.epsilon, 0.0001f);
    EXPECT_EQ(out.num, 240);
    const vector<int64_t> expectBro = {2, 4, 5, 6};
    const vector<int64_t> expectStrides = {120, 30, 6, 1};
    for (int32_t d = 0; d < 4; d++) {
        EXPECT_EQ(out.maxBroShape[d], expectBro[d]);
        EXPECT_EQ(out.inputShapes[0][d], expectBro[d]);
        EXPECT_EQ(out.inputStrides[0][d], expectStrides[d]);
        EXPECT_EQ(out.outputShapes[0][d], expectBro[d]);
        EXPECT_EQ(out.outputStrides[0][d], expectStrides[d]);
        // 参数张量：广播轴（size-1）stride=0
        EXPECT_EQ(out.inputShapes[2][d], 1);
        EXPECT_EQ(out.inputStrides[2][d], 0);
    }
}

// ============================================================================
// 分支 Tiling：Branch-1（rank=5，delta=3 前补右移）
//   maxBroShape=(2,3,4,5,6)、perBufBytes=65536、coreNum=32
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, branch1_compute_single_tile)
{
    optiling::Branch1TilingInputs in{};
    {
        in.rank = 5;
        const vector<int64_t> bro = {2, 3, 4, 5, 6};
        const vector<int64_t> paramBro = {1, 3, 1, 1, 1};
        for (int32_t d = 0; d < 5; d++) {
            in.maxBroShape[d] = bro[d];
        }
        for (int32_t i = 0; i < 7; i++) {
            const vector<int64_t>& src = (i < 2) ? bro : paramBro;
            for (int32_t d = 0; d < 5; d++) {
                in.normalInputShapes[i][d] = src[d];
            }
        }
        for (int32_t d = 0; d < 5; d++) {
            in.normalOutputShapes[0][d] = bro[d];
        }
    }
    in.perBufBytes = kPerBufBytes;
    in.coreNum = 32;
    in.epsilon = 0.0001f;
    in.num = 240;

    BN3DTrainingReduceGradTilingData<8> out{};
    optiling::ComputeBranch1Tiling(in, out);

    // UB 切分：720 元素 < 16384 → 整张量单 tile；delta=3 → split.axis 0 → 3
    EXPECT_EQ(out.split.axis, 3);
    EXPECT_EQ(out.split.aI, 2);
    EXPECT_EQ(out.split.aO, 1);
    EXPECT_EQ(out.split.aITail, 2);
    // 多核切分：totalTiles=1 → numCores=1
    EXPECT_EQ(out.multicore.numCores, 1);
    EXPECT_EQ(out.multicore.totalTiles, 1);
    EXPECT_EQ(out.multicore.tilesMain, 1);
    EXPECT_EQ(out.multicore.coresTail, 0);
    // 字段填充（delta = 8 - 5 = 3，前 3 维补 1/stride=0）
    EXPECT_EQ(out.rank, 5);
    EXPECT_EQ(out.perBufBytes, kPerBufBytes);
    EXPECT_EQ(out.epsilon, 0.0001f);
    EXPECT_EQ(out.num, 240);
    const vector<int64_t> expectBro = {1, 1, 1, 2, 3, 4, 5, 6};
    const vector<int64_t> expectStrides = {0, 0, 0, 360, 120, 30, 6, 1};
    for (int32_t d = 0; d < 8; d++) {
        EXPECT_EQ(out.maxBroShape[d], expectBro[d]);
        EXPECT_EQ(out.inputShapes[0][d], expectBro[d]);
        EXPECT_EQ(out.inputStrides[0][d], expectStrides[d]);
        EXPECT_EQ(out.outputShapes[0][d], expectBro[d]);
        EXPECT_EQ(out.outputStrides[0][d], expectStrides[d]);
    }
    // 参数张量：norm shape=(1,3,1,1,1) → stride=(0,1,0,0,0)，右移 3 位
    const vector<int64_t> expectParamShape = {1, 1, 1, 1, 3, 1, 1, 1};
    const vector<int64_t> expectParamStrides = {0, 0, 0, 0, 1, 0, 0, 0};
    for (int32_t d = 0; d < 8; d++) {
        EXPECT_EQ(out.inputShapes[2][d], expectParamShape[d]);
        EXPECT_EQ(out.inputStrides[2][d], expectParamStrides[d]);
    }
}

// ============================================================================
// 公共 Tiling 边界：全 1 标量形状触发 PadAndSqueeze 空 maxBroShape 防御分支
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, public_tiling_all_ones_branch)
{
    auto in = MakePublicInputs(ge::DT_FLOAT, ge::FORMAT_NCDHW, {1, 1, 1, 1, 1}, 1, 0.0001f);
    optiling::PublicTilingOutput out{};
    EXPECT_EQ(optiling::ComputePublicTiling(in, out), optiling::PublicTilingError::kOk);
    EXPECT_EQ(out.rank, 1);
    EXPECT_EQ(out.maxBroShape[0], 1);
    EXPECT_EQ(out.mapped, 4);
    EXPECT_EQ(out.tilingKey, 0);
    EXPECT_EQ(out.normalInputShapes[0][0], 1);
    EXPECT_EQ(out.normalOutputShapes[0][0], 1);
}

// ============================================================================
// 分支 Tiling：容量型切分 + 并行度细化（FindSplitAxis 命中切分分支，
// RefineSplitForParallelism 枚举并选中更优切分）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, branch0_capacity_split_refined)
{
    optiling::Branch0TilingInputs in{};
    FillNormalShapes(in, {4, 16, 16, 16}, {1, 16, 1, 1});
    in.perBufBytes = 4096; // perBufElems = 1024
    in.coreNum = 32;
    in.epsilon = 0.0001f;
    in.num = 16384;

    BN3DTrainingReduceGradTilingData<4> out{};
    optiling::ComputeBranch0Tiling(in, out);

    // FindSplitAxis: axis=1, aI=4, aO=4 -> MultiCore totalTiles=16, numCores=16
    // Refine: axis=1, aI=2, aO=8 -> totalTiles=32, numCores=32, load=512 < 1024
    EXPECT_EQ(out.split.axis, 1);
    EXPECT_EQ(out.split.aI, 2);
    EXPECT_EQ(out.split.aO, 8);
    EXPECT_EQ(out.split.aITail, 2);
    EXPECT_EQ(out.multicore.totalTiles, 32);
    EXPECT_EQ(out.multicore.numCores, 32);
    EXPECT_EQ(out.multicore.tilesMain, 1);
    EXPECT_EQ(out.multicore.coresTail, 0);
}

// ============================================================================
// 分支 Tiling：容量型切分但 totalTiles 已满核 → Refine 直接返回（不细化）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, branch0_capacity_split_full_cores)
{
    optiling::Branch0TilingInputs in{};
    FillNormalShapes(in, {4, 16, 16, 16}, {1, 16, 1, 1});
    in.perBufBytes = 4096;
    in.coreNum = 8; // totalTiles=16 >= maxCores
    in.epsilon = 0.0001f;
    in.num = 16384;

    BN3DTrainingReduceGradTilingData<4> out{};
    optiling::ComputeBranch0Tiling(in, out);

    EXPECT_EQ(out.split.axis, 1);
    EXPECT_EQ(out.split.aI, 4);
    EXPECT_EQ(out.split.aO, 4);
    EXPECT_EQ(out.multicore.totalTiles, 16);
    EXPECT_EQ(out.multicore.numCores, 8);
    EXPECT_EQ(out.multicore.tilesMain, 2);
    EXPECT_EQ(out.multicore.coresTail, 0);
}

// ============================================================================
// 分支 Tiling：Refine 进入枚举但无更优解 → 保持 FindSplitAxis 原结果
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, branch0_refine_no_better_keeps_original)
{
    optiling::Branch0TilingInputs in{};
    FillNormalShapes(in, {2, 1, 1, 1024}, {1, 1, 1, 1});
    in.perBufBytes = 4096; // perBufElems = 1024
    in.coreNum = 3;
    in.epsilon = 0.0001f;
    in.num = 2048;

    BN3DTrainingReduceGradTilingData<4> out{};
    optiling::ComputeBranch0Tiling(in, out);

    EXPECT_EQ(out.split.axis, 0);
    EXPECT_EQ(out.split.aI, 1);
    EXPECT_EQ(out.split.aO, 2);
    EXPECT_EQ(out.multicore.totalTiles, 2);
    EXPECT_EQ(out.multicore.numCores, 2);
}

// ============================================================================
// 分支 Tiling：rank=3（delta=1）覆盖 Branch-0 前补右移循环体
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, branch0_rank3_padding)
{
    optiling::Branch0TilingInputs in{};
    FillNormalShapes(in, {4, 5, 6}, {1, 1, 1});
    in.perBufBytes = kPerBufBytes;
    in.coreNum = 32;
    in.epsilon = 0.0001f;
    in.num = 120;

    BN3DTrainingReduceGradTilingData<4> out{};
    optiling::ComputeBranch0Tiling(in, out);

    EXPECT_EQ(out.rank, 3);
    EXPECT_EQ(out.split.axis, 1); // 原 axis=0 + delta=1
    EXPECT_EQ(out.maxBroShape[0], 1);
    EXPECT_EQ(out.maxBroShape[1], 4);
    EXPECT_EQ(out.maxBroShape[2], 5);
    EXPECT_EQ(out.maxBroShape[3], 6);
    for (int64_t i = 0; i < MAX_INPUT_SLOTS; i++) {
        EXPECT_EQ(out.inputShapes[i][0], 1);
        EXPECT_EQ(out.inputStrides[i][0], 0);
    }
    EXPECT_EQ(out.outputShapes[0][0], 1);
    EXPECT_EQ(out.outputStrides[0][0], 0);
}

// ============================================================================
// 分支 Tiling：perBufBytes=0 → perBufElems=0，FindSplitAxis aI 下限钳制为 1
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, branch0_zero_perbuf_clamps_ai)
{
    optiling::Branch0TilingInputs in{};
    FillNormalShapes(in, {2, 4, 5, 6}, {1, 4, 1, 1});
    in.perBufBytes = 0;
    in.coreNum = 32;
    in.epsilon = 0.0001f;
    in.num = 240;

    BN3DTrainingReduceGradTilingData<4> out{};
    optiling::ComputeBranch0Tiling(in, out);

    EXPECT_EQ(out.split.axis, 3);
    EXPECT_EQ(out.split.aI, 1);
    EXPECT_EQ(out.split.aO, 6);
    EXPECT_EQ(out.split.aITail, 1);
    EXPECT_EQ(out.multicore.totalTiles, 240);
    EXPECT_EQ(out.multicore.numCores, 32);
}

// ============================================================================
// TilingFunc 胶水：TilingContextFaker 成功/错误路径覆盖
// ============================================================================
namespace {

constexpr const char* GLUE_OP_TYPE = "BN3DTrainingReduceGrad";
constexpr size_t GLUE_TILING_DATA_CAP = 8192;
constexpr size_t GLUE_WORKSPACE_VEC_CAP = 16;
constexpr int64_t GLUE_L2_SIZE_BYTES = 33554432;
constexpr int64_t GLUE_UB_BLOCK_SIZE = 32;
constexpr int64_t GLUE_L0A_SIZE_BYTES = 65536;
constexpr int64_t GLUE_L0B_SIZE_BYTES = 65536;
constexpr int64_t GLUE_L0C_SIZE_BYTES = 131072;
constexpr int64_t GLUE_L1_SIZE_BYTES = 524288;
constexpr int64_t GLUE_DEFAULT_CORE_NUM = 32;
constexpr int64_t GLUE_DEFAULT_UB_SIZE = 262144;
constexpr float GLUE_DEFAULT_EPSILON = 0.0001F;
constexpr int64_t GLUE_RESERVED_UB_BYTES = 1024;
constexpr int64_t GLUE_VECTOR_ALIGN_BYTES = 31;
constexpr int64_t GLUE_PARSE_CORE_NUM = 40;
constexpr int64_t GLUE_PARSE_UB_SIZE = 196608;
constexpr uint64_t GLUE_TINY_TILING_CAP = 16;

gert::StorageShape MakeGlueShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape storageShape;
    for (int64_t dim : dims) {
        storageShape.MutableOriginShape().AppendDim(dim);
        storageShape.MutableStorageShape().AppendDim(dim);
    }
    return storageShape;
}

void InitGluePlatform(fe::PlatFormInfos* platformInfo, int64_t coreNum, int64_t ubSize)
{
    std::map<std::string, std::string> socInfos;
    socInfos["ai_core_cnt"] = std::to_string(coreNum);
    socInfos["cube_core_cnt"] = std::to_string(coreNum / 2);
    socInfos["vector_core_cnt"] = std::to_string(coreNum);
    socInfos["core_type_list"] = "AICore";
    socInfos["l2_size"] = std::to_string(GLUE_L2_SIZE_BYTES);
    platformInfo->SetPlatformRes("SoCInfo", socInfos);

    std::map<std::string, std::string> aicoreSpec;
    aicoreSpec["ub_size"] = std::to_string(ubSize);
    aicoreSpec["ubblock_size"] = std::to_string(GLUE_UB_BLOCK_SIZE);
    aicoreSpec["l0_a_size"] = std::to_string(GLUE_L0A_SIZE_BYTES);
    aicoreSpec["l0_b_size"] = std::to_string(GLUE_L0B_SIZE_BYTES);
    aicoreSpec["l0_c_size"] = std::to_string(GLUE_L0C_SIZE_BYTES);
    aicoreSpec["l1_size"] = std::to_string(GLUE_L1_SIZE_BYTES);
    platformInfo->SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo->SetCoreNumByCoreType("AICore");

    std::map<std::string, std::string> socVersion;
    socVersion["Short_SoC_version"] = "Ascend950";
    socVersion["NpuArch"] = "3510";
    platformInfo->SetPlatformRes("version", socVersion);
}

struct GlueCase {
    std::vector<std::vector<int64_t>> inShapes;
    std::vector<int64_t> outShape;
    std::vector<ge::DataType> inDtypes;
    ge::DataType outDtype = ge::DT_FLOAT;
    std::vector<ge::Format> inFormats;
    ge::Format outFormat = ge::FORMAT_NCDHW;
    float epsilon = GLUE_DEFAULT_EPSILON;
    bool withAttrs = true;
    int64_t coreNum = GLUE_DEFAULT_CORE_NUM;
    int64_t ubSize = GLUE_DEFAULT_UB_SIZE;
    int nullInputShapeSlot = -1;
    bool nullOutputShape = false;
    bool nullPlatformSlot = false;
    bool nullWorkspaceSlot = false;
    uint64_t tilingCap = GLUE_TILING_DATA_CAP;
};

GlueCase MakeGlueCase(ge::DataType dtype, ge::Format fmt, const std::vector<int64_t>& gradShape, int64_t paramLen,
                      float epsilon = GLUE_DEFAULT_EPSILON)
{
    GlueCase glueCase;
    glueCase.inShapes = {gradShape, gradShape, {paramLen}, {paramLen}, {paramLen}, {paramLen}, {paramLen}};
    glueCase.outShape = gradShape;
    glueCase.inDtypes = {dtype, dtype, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    glueCase.outDtype = dtype;
    glueCase.inFormats = {fmt, fmt, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
    glueCase.outFormat = fmt;
    glueCase.epsilon = epsilon;
    return glueCase;
}

struct GlueResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint32_t blockDim = 0;
    uint64_t tilingKey = 0;
    std::vector<uint8_t> tilingRaw;
};

GlueResult RunGlueTiling(const GlueCase& glueCase)
{
    GlueResult glueResult;
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(GLUE_OP_TYPE);
    EXPECT_NE(opImpl, nullptr);
    if (opImpl == nullptr || opImpl->tiling == nullptr) {
        return glueResult;
    }

    std::vector<gert::StorageShape> inShapes;
    std::vector<gert::StorageShape*> inShapePtrs;
    for (const auto& shapeDims : glueCase.inShapes) {
        inShapes.push_back(MakeGlueShape(shapeDims));
    }
    for (auto& shape : inShapes) {
        inShapePtrs.push_back(&shape);
    }
    gert::StorageShape outShape = MakeGlueShape(glueCase.outShape);

    fe::PlatFormInfos platformInfo;
    const bool platformInitialized = platformInfo.Init();
    EXPECT_TRUE(platformInitialized);
    if (!platformInitialized) {
        return glueResult;
    }
    optiling::BN3DTrainingReduceGradCompileInfo compileInfo{static_cast<uint64_t>(glueCase.coreNum),
                                                            static_cast<uint64_t>(glueCase.ubSize)};
    auto tilingData = gert::TilingData::CreateCap(glueCase.tilingCap);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(GLUE_WORKSPACE_VEC_CAP);
    if (tilingData == nullptr || wsHolder == nullptr) {
        return glueResult;
    }
    auto* workspace = static_cast<gert::ContinuousVector*>(static_cast<void*>(wsHolder.get()));
    if (workspace == nullptr) {
        return glueResult;
    }

    gert::TilingContextFaker faker;
    faker.SetOpType(GLUE_OP_TYPE)
        .NodeIoNum(7, 1)
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1}, {1})
        .InputShapes(inShapePtrs)
        .OutputShapes({&outShape})
        .CompileInfo(&compileInfo)
        .PlatformInfo(&platformInfo)
        .NodeOutputTd(0, glueCase.outDtype, glueCase.outFormat, glueCase.outFormat)
        .TilingData(tilingData.get())
        .Workspace(workspace);
    for (int32_t i = 0; i < 7; ++i) {
        faker.NodeInputTd(i, glueCase.inDtypes[i], glueCase.inFormats[i], glueCase.inFormats[i]);
    }
    if (glueCase.withAttrs) {
        faker.NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(glueCase.epsilon)}});
    }

    auto holder = faker.Build();
    auto* ctx = holder.GetContext<gert::TilingContext>();
    auto* kernel = holder.GetContext<gert::KernelContext>();
    EXPECT_NE(ctx, nullptr);
    EXPECT_NE(kernel, nullptr);
    if (ctx == nullptr || kernel == nullptr) {
        return glueResult;
    }
    if (ctx->GetPlatformInfo() != nullptr) {
        InitGluePlatform(ctx->GetPlatformInfo(), glueCase.coreNum, glueCase.ubSize);
    }
    if (glueCase.nullInputShapeSlot >= 0) {
        auto* slot = kernel->MutableInput(static_cast<size_t>(glueCase.nullInputShapeSlot));
        EXPECT_NE(slot, nullptr);
        if (slot != nullptr) {
            slot->Set(nullptr, nullptr);
        }
    }
    if (glueCase.nullOutputShape) {
        auto* slot = kernel->MutableInput(7U);
        EXPECT_NE(slot, nullptr);
        if (slot != nullptr) {
            slot->Set(nullptr, nullptr);
        }
    }
    if (glueCase.nullPlatformSlot) {
        const auto* node = ctx->GetComputeNodeInfo();
        EXPECT_NE(node, nullptr);
        if (node != nullptr) {
            const size_t slot = node->GetInputsNum() + node->GetOutputsNum() + 1U;
            auto* av = kernel->MutableInput(slot);
            EXPECT_NE(av, nullptr);
            if (av != nullptr) {
                av->Set(nullptr, nullptr);
            }
        }
    }
    if (glueCase.nullWorkspaceSlot) {
        auto* av = kernel->GetOutput(4U);
        EXPECT_NE(av, nullptr);
        if (av != nullptr) {
            av->Set(nullptr, nullptr);
        }
    }

    glueResult.status = opImpl->tiling(ctx);
    glueResult.blockDim = ctx->GetBlockDim();
    glueResult.tilingKey = ctx->GetTilingKey();
    const auto* raw = ctx->GetRawTilingData();
    if (raw != nullptr && raw->GetDataSize() > 0) {
        const auto* data = static_cast<const uint8_t*>(raw->GetData());
        glueResult.tilingRaw.assign(data, data + raw->GetDataSize());
    }
    return glueResult;
}

} // namespace

// ============================================================================
// TilingFunc 胶水：rank=5 NCDHW 成功路径（DoTilingAndSet<8>）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, glue_rank5_ncdhw_success)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, GLUE_DEFAULT_EPSILON);
    auto glueResult = RunGlueTiling(glueCase);
    ASSERT_EQ(glueResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(glueResult.tilingKey, GET_TPL_TILING_KEY(BN3_D_TRAINING_REDUCE_GRAD_RANK_8));
    EXPECT_GE(glueResult.blockDim, 1u);
    EXPECT_LE(glueResult.blockDim, static_cast<uint32_t>(GLUE_DEFAULT_CORE_NUM));
    ASSERT_EQ(glueResult.tilingRaw.size(), sizeof(BN3DTrainingReduceGradTilingData<8>));
    const auto* tilingData = static_cast<const BN3DTrainingReduceGradTilingData<8>*>(
        static_cast<const void*>(glueResult.tilingRaw.data()));
    EXPECT_EQ(tilingData->rank, 5);
    EXPECT_EQ(tilingData->num, 240);
    EXPECT_EQ(tilingData->epsilon, GLUE_DEFAULT_EPSILON);
    EXPECT_EQ(tilingData->perBufBytes,
              ((GLUE_DEFAULT_UB_SIZE - GLUE_RESERVED_UB_BYTES) / PHYS_NODES) & ~GLUE_VECTOR_ALIGN_BYTES);
}

// ============================================================================
// TilingFunc 胶水：C=1 去 1 后 rank=4 成功路径（DoTilingAndSet<4>）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, glue_rank4_c1_success)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 1, 4, 5, 6}, 1, GLUE_DEFAULT_EPSILON);
    auto glueResult = RunGlueTiling(glueCase);
    ASSERT_EQ(glueResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(glueResult.tilingKey, GET_TPL_TILING_KEY(BN3_D_TRAINING_REDUCE_GRAD_RANK_4));
    EXPECT_GE(glueResult.blockDim, 1u);
    EXPECT_LE(glueResult.blockDim, static_cast<uint32_t>(GLUE_DEFAULT_CORE_NUM));
    ASSERT_EQ(glueResult.tilingRaw.size(), sizeof(BN3DTrainingReduceGradTilingData<4>));
    const auto* tilingData = static_cast<const BN3DTrainingReduceGradTilingData<4>*>(
        static_cast<const void*>(glueResult.tilingRaw.data()));
    EXPECT_EQ(tilingData->rank, 4);
    EXPECT_EQ(tilingData->num, 240);
    EXPECT_EQ(tilingData->epsilon, GLUE_DEFAULT_EPSILON);
}

// ============================================================================
// TilingFunc 胶水：NDHWC 成功路径（通道轴 = dim4）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, glue_rank5_ndhwc_success)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT16, ge::FORMAT_NDHWC, {2, 3, 4, 5, 6}, 6, GLUE_DEFAULT_EPSILON);
    auto glueResult = RunGlueTiling(glueCase);
    ASSERT_EQ(glueResult.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(glueResult.tilingKey, GET_TPL_TILING_KEY(BN3_D_TRAINING_REDUCE_GRAD_RANK_8));
    ASSERT_EQ(glueResult.tilingRaw.size(), sizeof(BN3DTrainingReduceGradTilingData<8>));
    const auto* tilingData = static_cast<const BN3DTrainingReduceGradTilingData<8>*>(
        static_cast<const void*>(glueResult.tilingRaw.data()));
    EXPECT_EQ(tilingData->rank, 5);
    EXPECT_EQ(tilingData->num, 120);
    EXPECT_EQ(tilingData->inputShapes[2][7], 6); // delta=3, 参数通道轴 dim4 → 7
}

// ============================================================================
// TilingFunc 胶水：未设 attr → epsilon 默认 0.0001
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, glue_missing_attr_default_epsilon)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0f);
    glueCase.withAttrs = false;
    auto glueResult = RunGlueTiling(glueCase);
    ASSERT_EQ(glueResult.status, ge::GRAPH_SUCCESS);
    ASSERT_EQ(glueResult.tilingRaw.size(), sizeof(BN3DTrainingReduceGradTilingData<8>));
    const auto* tilingData = static_cast<const BN3DTrainingReduceGradTilingData<8>*>(
        static_cast<const void*>(glueResult.tilingRaw.data()));
    EXPECT_EQ(tilingData->epsilon, GLUE_DEFAULT_EPSILON);
}

// ============================================================================
// TilingFunc 胶水：公共校验错误路径（dtype/format/shape/null/attr）
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_dtype)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3);
    glueCase.inDtypes[2] = ge::DT_FLOAT16;
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_format)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_ND, {2, 3, 4, 5, 6}, 3);
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_shape_mismatch)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 4);
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_null_input)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 0, 4, 5, 6}, 3);
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_attr)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3, 0.0f);
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

// ============================================================================
// TilingFunc 胶水：平台/形状/rank/workspace 防御分支
// ============================================================================
TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_platform_null)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3);
    glueCase.nullPlatformSlot = true;
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_invalid_platform_zero_core)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3);
    glueCase.coreNum = 0;
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_input_shape_missing)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3);
    glueCase.nullInputShapeSlot = 0;
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_input_rank_too_large)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6, 7}, 3);
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_output_shape_missing)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3);
    glueCase.nullOutputShape = true;
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_output_rank_too_large)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3);
    glueCase.outShape = {2, 3, 4, 5, 6, 7};
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_workspace_null)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3);
    glueCase.nullWorkspaceSlot = true;
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, glue_error_tiling_data_too_small)
{
    auto glueCase = MakeGlueCase(ge::DT_FLOAT, ge::FORMAT_NCDHW, {2, 3, 4, 5, 6}, 3);
    glueCase.tilingCap = GLUE_TINY_TILING_CAP; // capacity < sizeof(TilingData<8>) → GetTilingData 返回空
    auto glueResult = RunGlueTiling(glueCase);
    EXPECT_EQ(glueResult.status, ge::GRAPH_FAILED);
}

// ============================================================================
// TilingPrepareFor 胶水：成功 / 平台空 / compileInfo 空 / 平台参数非法
// ============================================================================
namespace {

gert::KernelRunContextHolder MakeTilingParseContext(fe::PlatFormInfos* platformInfo,
                                                    optiling::BN3DTrainingReduceGradCompileInfo* compileInfo,
                                                    const char* json = "{}")
{
    std::string jsonString(json);
    return gert::KernelRunContextFaker()
        .KernelIONum(2, 1)
        .Inputs({jsonString.data(), static_cast<void*>(platformInfo)})
        .Outputs({compileInfo})
        .Build();
}

} // namespace

TEST_F(Bn3DTrainingReduceGradTilingTest, tiling_parse_success)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(GLUE_OP_TYPE);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::BN3DTrainingReduceGradCompileInfo compileInfo{0, 0};
    auto holder = MakeTilingParseContext(&platformInfo, &compileInfo);
    auto* ctx = holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(ctx, nullptr);
    ASSERT_NE(ctx->GetPlatformInfo(), nullptr);
    InitGluePlatform(ctx->GetPlatformInfo(), GLUE_PARSE_CORE_NUM, GLUE_PARSE_UB_SIZE);
    EXPECT_EQ(opImpl->tiling_parse(holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(compileInfo.coreNum, static_cast<uint64_t>(GLUE_PARSE_CORE_NUM));
    EXPECT_EQ(compileInfo.ubSize, static_cast<uint64_t>(GLUE_PARSE_UB_SIZE));
}

TEST_F(Bn3DTrainingReduceGradTilingTest, tiling_parse_platform_null)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(GLUE_OP_TYPE);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::BN3DTrainingReduceGradCompileInfo compileInfo{0, 0};
    auto holder = MakeTilingParseContext(&platformInfo, &compileInfo);
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(kernel->MutableInput(1U), nullptr);
    kernel->MutableInput(1U)->Set(nullptr, nullptr);
    auto* ctx = holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(ctx, nullptr);
    ASSERT_EQ(ctx->GetPlatformInfo(), nullptr);
    EXPECT_EQ(opImpl->tiling_parse(kernel), ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, tiling_parse_compile_info_null)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(GLUE_OP_TYPE);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::BN3DTrainingReduceGradCompileInfo compileInfo{0, 0};
    auto holder = MakeTilingParseContext(&platformInfo, &compileInfo);
    auto* kernel = holder.GetContext<gert::KernelContext>();
    ASSERT_NE(kernel, nullptr);
    ASSERT_NE(kernel->GetOutput(0U), nullptr);
    kernel->GetOutput(0U)->Set(nullptr, nullptr);
    auto* ctx = holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(ctx, nullptr);
    ASSERT_EQ(ctx->GetCompiledInfo<optiling::BN3DTrainingReduceGradCompileInfo>(), nullptr);
    EXPECT_EQ(opImpl->tiling_parse(kernel), ge::GRAPH_FAILED);
}

TEST_F(Bn3DTrainingReduceGradTilingTest, tiling_parse_invalid_platform_zero)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(GLUE_OP_TYPE);
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    optiling::BN3DTrainingReduceGradCompileInfo compileInfo{0, 0};
    auto holder = MakeTilingParseContext(&platformInfo, &compileInfo);
    auto* ctx = holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(ctx, nullptr);
    ASSERT_NE(ctx->GetPlatformInfo(), nullptr);
    InitGluePlatform(ctx->GetPlatformInfo(), 0, 0);
    EXPECT_EQ(opImpl->tiling_parse(holder.GetContext<gert::KernelContext>()), ge::GRAPH_FAILED);
}
