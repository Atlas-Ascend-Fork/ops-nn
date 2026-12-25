/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_matmul_v3_asw_basic_tiling.cpp
 * \brief
 */

#include "batch_matmul_v3_asw_basic_tiling.h"
#include "batch_matmul_v3_tiling_strategy.h"
#include "batch_matmul_v3_common_advanced.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "batch_matmul_v3_tiling_key.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "matmul/common/op_host/log_format_util.h"

namespace optiling {
namespace batch_matmul_v3_advanced {
using namespace strategy;
using StrideIndexPairs = std::vector<std::pair<int64_t, std::pair<int64_t, int64_t>>>;
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswBasicTiling, DAV_3510, ASW_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswBasicTiling, DAV_9201, ASW_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswBasicTiling, DAV_9202, ASW_BASIC);
MM_REGISTER_TILING_TEMPLATE(BatchMatMulV3, BatchMatMulV3AswBasicTiling, DAV_RESV, ASW_BASIC); // supportMmadS8S4平台

bool BatchMatMulV3AswBasicTiling::IsCapable()
{
    isBroadcast_ = !batchInfo_->IsEqualBatch();
    // 广播场景(batch子维不等)和bias带batch维的场景仅能由tensor api的广播模板承接，
    // 基础API模板的kernel不支持广播寻址和逐batch bias
    isBatchBias_ = batchInfo_->batchBias > 1UL;
    if ((isBroadcast_ || isBatchBias_) && compileInfo_.npuArch == NpuArch::DAV_RESV) {
        return false;
    }
    // FP32 广播/逐 batch bias 场景需走切 K，交回兜底 ASW（HIGH_LEVEL）模板承接；
    // tensor api 广播模板不支持切 K，精度不达标（issue-13241）。
    bool isFp32 = (args_.aType == ge::DT_FLOAT && args_.bType == ge::DT_FLOAT);
    bool isNdFormat = (args_.aFormat == ge::FORMAT_ND && args_.bFormat == ge::FORMAT_ND);
    if ((isBroadcast_ || isBatchBias_) && isFp32 && !args_.isHf32 && isNdFormat) {
        return false;
    }
    return true;
}

ge::graphStatus BatchMatMulV3AswBasicTiling::DoOpTiling()
{
    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);

    MatMulV3TilingHelper::GetRebalanceBlock(compileInfo_, args_, runInfo_, context_);
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);

    // l1开2db后依然只使用了一半的空间，则开启4 db。该字段仅在基础api场景生效
    uint64_t abL1TensorSize = runInfo_.baseK * runInfo_.stepKa * (runInfo_.baseM + runInfo_.baseN) * args_.aDtypeSize;
    if (args_.hasBias) {
        abL1TensorSize += runInfo_.baseN * GetSizeByDataType(args_.biasType);
    }
    if (abL1TensorSize * NUM_FOUR <= compileInfo_.l1Size) {
        runInfo_.l1BufferNum = NUM_FOUR;
    } else {
        runInfo_.l1BufferNum = NUM_TWO;
    }

    // 确认是否切换tensor api
    CheckTensorApiSupport();
    return ge::GRAPH_SUCCESS;
}

void BatchMatMulV3AswBasicTiling::CheckTensorApiSupport()
{
    bool isBatchMatmul = strcmp(context_->GetNodeType(), "BatchMatMulV3") == 0;
    // FP32切K判断；广播场景和bias带batch维的场景仅能由tensor api的广播模板承接，不参与切K判定
    bool isFp32 = (args_.aType == ge::DT_FLOAT && args_.bType == ge::DT_FLOAT);
    bool isNdFormat = (args_.aFormat == ge::FORMAT_ND && args_.bFormat == ge::FORMAT_ND);
    uint64_t fp32SplitKThreshold = args_.kValue > FP32_K_SWITCH_BASE ? FP32_SPLIT_K_BASE2 : FP32_SPLIT_K_BASE1;
    bool isSplitK = !(isBroadcast_ || isBatchBias_) && isFp32 && !args_.isHf32 && isNdFormat &&
                    args_.kValue > fp32SplitKThreshold && fullLoad_ == MatMulV3FullLoad::NONE_FULL_LOAD;
    // 切K场景走基础API，其余场景切换tensor api实现；1952当前只支持基础API
    apiLevel_ = (isBatchMatmul && !isSplitK && compileInfo_.npuArch != NpuArch::DAV_RESV) ?
                    MatMulV3ApiLevel::TENSOR_LEVEL :
                    MatMulV3ApiLevel::BASIC_LEVEL;
    batchModel_ = (isBroadcast_ || isBatchBias_) ? MatMulV3BatchModel::BROADCAST_BATCH_MODEL :
                                                   MatMulV3BatchModel::BATCH_MODEL;
}

uint64_t BatchMatMulV3AswBasicTiling::GetTilingKey() const
{
    return BatchMatMulV3TilingKey()
        .SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetBatchModel(batchModel_)
        .SetApiLevel(apiLevel_)
        .GetTilingKey();
}

ge::graphStatus BatchMatMulV3AswBasicTiling::GetTilingData(TilingResult& tiling) const
{
    // 广播批模型需下发A/B/C各自batch维及bias的batch维，由广播基础API结构承接
    if (batchModel_ == MatMulV3BatchModel::BROADCAST_BATCH_MODEL) {
        return GetTilingDataImpl<BatchMatMulV3BroadcastBasicTilingData>(tiling);
    }
    return GetTilingDataImpl<BatchMatMulV3BasicTilingData>(tiling);
}

uint64_t BatchMatMulV3AswBasicTiling::GetNumBlocks() const { return compileInfo_.aicNum; }
} // namespace batch_matmul_v3_advanced
} // namespace optiling
