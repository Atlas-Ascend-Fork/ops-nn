/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_grad_ext2_tiling_train_channel_lane.cpp
 * \brief tiling key 1200：training 的 “lane = 通道” 模板（L1_272，NCHW 1x264983x4x1）。
 *
 * 该模板按 A 轴切核、通道 tile = VL_FP32(64)：每个 channel 的整条 R 都在同一核内，
 * dgamma/dbeta 的 finalize 是核内本地操作，所以没有跨核 partial、没有 SyncAll、
 * 也没有 workspace（kernel 侧的 dbeta/dgamma/dx 全部本地完成）。
 */

#include <string>
#include <type_traits>
#include "batch_norm_grad_ext2_tiling.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"

using namespace AscendC;

namespace optiling {
// kernel 侧的 tiling key（batch_norm_grad_ext2.cpp 的同名宏）
static constexpr uint64_t BATCH_NORM_GRAD_EXT2_TRAIN_CHANNEL_LANE_TILING_KEY = 1200;
// 通道 tile = VL_FP32，通道数至少要能铺满一条向量
static constexpr int64_t CHANNEL_LANE_MIN_A_DIM = 64;
// 每通道归约长度上限：lane = 通道时整条 R 在 lane 内串行，R 太长会退回“逐通道串行”
static constexpr int64_t CHANNEL_LANE_MAX_R = 8;
// 通道维至少要能喂满 4 批 tile/核，否则按 A 切核不如 1100 模板的按 R 切核
static constexpr int64_t CHANNEL_LANE_MIN_CORE_FACTOR = 4;
static constexpr size_t BNG_WORKSPACE_RESERVED = 16 * 1024 * 1024;

class BatchNormGradExt2TrainChannelLaneTiling : public BatchNormGradExt2TilingBase {
public:
    explicit BatchNormGradExt2TrainChannelLaneTiling(gert::TilingContext* context)
        : BatchNormGradExt2TilingBase(context, tilingData_.baseTilingData)
    {}

protected:
    bool IsCapable() override;
    // 计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 计算TilingKey
    uint64_t GetTilingKey() const override;
    // 计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 保存Tiling数据
    ge::graphStatus PostTiling() override;

private:
    BatchNormGradExt2TrainChannelLaneTilingData tilingData_;
    int64_t usedCoreNums_{0};
};

bool BatchNormGradExt2TrainChannelLaneTiling::IsCapable()
{
    // 只接管 training 侧“通道极多、每通道极短”的形状：当前 198 条性能用例里只有
    // L1_272（NCHW 1x264983x4x1, fp32, is_training=true，r1=1/a=264983/r0=4）命中。
    // 判据刻意收得很窄，避免把其它形状改路由（改路由即有回归风险）：
    //   * r0Dim ∈ {2,4}：kernel 的寄存器内转置只实现了这两种（一次 32bit Interleave /
    //     两级 Interleave），其它 r0 需要另一套排列链，暂不接管；
    //   * r1Dim*r0Dim <= 8：lane = 通道时整条 R 在 lane 内串行，R 再长收益就被吃掉；
    //   * aDim >= 64：通道维至少铺满一条向量（64 lane），否则 lane 利用率不足；
    //   * aDim*r1Dim >= 4*coreNum：通道维要能把核喂饱，否则不如 1100 模板按 R 切核；
    //   * dy/weight 必须 fp32：本模板 dx 走单链 fp32 + 直接落盘，fp16 需要
    //     StoreDxSingleRounded 的单次舍入残差链（见 common.h），保持旧模板逐位不变。
    if (r0Dim != 2 && r0Dim != 4) {
        OP_LOGD(context_, "channel-lane template skip: r0Dim %ld not in {2, 4}", r0Dim);
        return false;
    }
    if (r1Dim * r0Dim > CHANNEL_LANE_MAX_R) {
        return false;
    }
    if (aDim < CHANNEL_LANE_MIN_A_DIM) {
        return false;
    }
    if (aDim * r1Dim < CHANNEL_LANE_MIN_CORE_FACTOR * static_cast<int64_t>(coreNum)) {
        return false;
    }
    if (dyDtype != ge::DT_FLOAT || weightDtype != ge::DT_FLOAT) {
        return false;
    }
    OP_LOGD(context_, "channel-lane template capable: fused shape (%ld, %ld, %ld), coreNum: %d", r1Dim, aDim, r0Dim,
            coreNum);
    return true;
}

ge::graphStatus BatchNormGradExt2TrainChannelLaneTiling::DoOpTiling()
{
    // A 轴按核均分：前 tailBlockNum 个核各多 1 个通道（与 base tiling 的 former/tail 同构）。
    // 通道数 >= 64 且 aDim*r1Dim >= 4*coreNum，所以 usedCoreNums 恒 > 0。
    const int64_t coreNumI = static_cast<int64_t>(coreNum);
    usedCoreNums_ = aDim < coreNumI ? aDim : coreNumI;
    OP_CHECK_IF(usedCoreNums_ <= 0, OP_LOGE_WITHOUT_REPORT(context_, "channel-lane: usedCoreNums is 0, failed."),
                return ge::GRAPH_FAILED);

    const int64_t formerBlockDim = aDim / usedCoreNums_;
    const int64_t tailBlockNum = aDim % usedCoreNums_;
    const int64_t tailBlockDim = formerBlockDim + (tailBlockNum > 0 ? 1 : 0);

    tilingData_.r1Dim = r1Dim;
    tilingData_.aDim = aDim;
    tilingData_.r0Dim = r0Dim;
    tilingData_.usedCoreNums = usedCoreNums_;
    tilingData_.formerBlockDim = formerBlockDim;
    tilingData_.tailBlockNum = tailBlockNum;
    tilingData_.tailBlockDim = tailBlockDim;

    // base 结构只为沿用构造约定/日志，kernel 不读；填一份便于 dump 对照
    tilingData_.baseTilingData.r1Dim = r1Dim;
    tilingData_.baseTilingData.aDim = aDim;
    tilingData_.baseTilingData.r0Dim = r0Dim;
    tilingData_.baseTilingData.rAlign = r0Dim;
    tilingData_.baseTilingData.blockNum = usedCoreNums_;
    tilingData_.baseTilingData.tailBlockNum = tailBlockNum;
    tilingData_.baseTilingData.formerBlockDim = formerBlockDim;
    tilingData_.baseTilingData.tailBlockDim = tailBlockDim;

    OP_LOGI(context_,
            "BatchNormGradExt2 channel-lane tiling: r1 %ld a %ld r0 %ld, usedCoreNums %ld, former %ld, "
            "tailBlockNum %ld, tail %ld.",
            r1Dim, aDim, r0Dim, usedCoreNums_, formerBlockDim, tailBlockNum, tailBlockDim);
    return ge::GRAPH_SUCCESS;
}

uint64_t BatchNormGradExt2TrainChannelLaneTiling::GetTilingKey() const
{
    return BATCH_NORM_GRAD_EXT2_TRAIN_CHANNEL_LANE_TILING_KEY;
}

ge::graphStatus BatchNormGradExt2TrainChannelLaneTiling::GetWorkspaceSize()
{
    // kernel 不用 workspace（无跨核归约）；与其它 training 模板一致地保留固定预留量，
    // 避免运行时对 0 字节 workspace 的特殊处理。
    workspaceSize_ = BNG_WORKSPACE_RESERVED;
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradExt2TrainChannelLaneTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    // 没有 SyncAll，不需要 batch mode；blockDim 即实际用到的核数。
    auto* tilingDataOut = context_->GetTilingData<std::decay_t<decltype(tilingData_)>>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingDataOut);
    *tilingDataOut = tilingData_;
    return ge::GRAPH_SUCCESS;
}

// priority 必须小于 2000/2100（REGISTER_OPS_TILING_TEMPLATE 按 priority 升序试 IsCapable）；
// 1900 让本模板先于 RARFullLoad(10000000) 等模板被尝试。
REGISTER_OPS_TILING_TEMPLATE(BatchNormGradExt2, BatchNormGradExt2TrainChannelLaneTiling, 1900);

} // namespace optiling
