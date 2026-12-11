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
 * \file matmul_v3_asw_tiling.cpp
 * \brief
 */
#include "matmul_v3_asw_tiling.h"
#include "matmul_v3_tiling_strategy.h"
#include "./matmul_tiling_registry.h"
#include "matmul/common/op_host/math_util_nn.h"

using Ops::NN::MathUtil;

namespace optiling {
namespace matmul_v3_advanced {
using namespace strategy;

MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3AswTiling, DAV_3510, BASE);
MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3AswTiling, DAV_9201, BASE);
MM_REGISTER_TILING_TEMPLATE(MatMulV3, MatMulV3AswTiling, DAV_9202, BASE);

bool MatMulV3AswTiling::NeedSplit(uint64_t splitCnt, uint64_t otherCnt, uint64_t tailCnt, uint64_t base,
                                  uint64_t dtypeSize, bool isTrans) const
{
    // 容量: 再切一刀后尾轮总块数不超过核数; 转置场景切后子块沿对齐轴仍大于128B
    return (splitCnt + 1UL) * otherCnt * tailCnt <= compileInfo_.aicNum &&
           (!isTrans || MathUtil::CeilDivision(base, splitCnt) * dtypeSize > BASIC_BLOCK_K_128_BYTE);
}

void MatMulV3AswTiling::CalcTailBasicBlock()
{
    uint64_t mCnt = MathUtil::CeilDivision(args_.mValue, runInfo_.baseM);
    uint64_t nCnt = MathUtil::CeilDivision(args_.nValue, runInfo_.baseN);
    uint64_t mnCnt = mCnt * nCnt;
    uint64_t tailCnt = mnCnt <= compileInfo_.aicNum ? 0UL : mnCnt % compileInfo_.aicNum;
    runInfo_.tailInfo.mCnt = 1UL;
    runInfo_.tailInfo.nCnt = 1UL;
    uint64_t& mTailCnt = runInfo_.tailInfo.mCnt;
    uint64_t& nTailCnt = runInfo_.tailInfo.nCnt;
    while (tailCnt != 0UL) {
        bool needSplitM = NeedSplit(mTailCnt, nTailCnt, tailCnt, runInfo_.baseM, args_.aDtypeSize, args_.isATrans);
        bool needSplitN = NeedSplit(nTailCnt, mTailCnt, tailCnt, runInfo_.baseN, args_.bDtypeSize, !args_.isBTrans);
        if (!needSplitM && !needSplitN) {
            break;
        }
        if (needSplitM && (!needSplitN || runInfo_.baseM * nTailCnt > runInfo_.baseN * mTailCnt)) {
            ++mTailCnt;
        } else {
            ++nTailCnt;
        }
    }
}

ge::graphStatus MatMulV3AswTiling::DoOpTiling()
{
    MatMulV3TilingHelper::ResetBase(compileInfo_, args_, runInfo_);
    MatMulV3TilingHelper::GetRebalanceBlock(compileInfo_, args_, runInfo_, context_);
    CalcTailBasicBlock();
    MatMulV3TilingHelper::CalL1Tiling(compileInfo_, args_, runInfo_);
    return ge::GRAPH_SUCCESS;
}

uint64_t MatMulV3AswTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    MatMulV3RunInfo runInfo = runInfo_;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetL0C2Out(MatMulV3TilingHelper::GetL0C2Out(compileInfo_, args_, runInfo, false, context_->GetPlatformInfo()))
        .GetTilingKey();
}

ge::graphStatus MatMulV3AswTiling::GetTilingData(TilingResult& tiling) const
{
    return GetTilingDataImpl<MatMulV3TilingData>(tiling);
}
} // namespace matmul_v3_advanced
} // namespace optiling
