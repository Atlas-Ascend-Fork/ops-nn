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
 * \file conv3d_backprop_input_v2_fullLoad_tiling.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_FULLLOAD_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_FULLLOAD_TILING_H

#include <register/tilingdata_base.h>
#include <tiling/tiling_api.h>
#include "op_host/tiling_base.h"
#include "conv3d_backprop_input_v2_tiling_base.h"
#include "conv3d_backprop_input_v2_common.h"

namespace Ops {
namespace NN {
namespace Conv {

class Conv3DDXV2FullLoadTiling : public Conv3DBackpropInputV2BaseTiling {
public:
    explicit Conv3DDXV2FullLoadTiling(gert::TilingContext* context) : Conv3DBackpropInputV2BaseTiling(context)
    {
        Reset();
    }
    ~Conv3DDXV2FullLoadTiling() override = default;

protected:
    bool IsCapable() override;
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;

    void InitBaseMNK(L0TilingParams& l0Params) override;
    void CalStepK(L1TilingParams& l1Params, const L0TilingParams& l0Params) override;
    void SetSingleCoreInfo(CoreTilingParams& coreParams, L0TilingParams& l0Params) override;
    void EqualL1MatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params) override;
    void LadderMatchStepMNK(L1TilingParams& l1Params, const L0TilingParams& l0Params) override;

    void AdjustSingleCoreInfo(CoreTilingParams& coreParams, uint64_t& batchDepthGroupCnt, uint64_t& nCnt,
                              uint64_t baseM);
    // 最重核开销 = 轮数 + 基本块数(等权)；dTaskCnt 为每个 batch/group 下 D 方向的任务数
    uint64_t CalcWorstCoreCost(uint64_t dTaskCnt, uint64_t taskM, uint64_t nCnt, uint64_t baseM) const;
    bool CheckFullLoadCapable();
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_FULLLOAD_TILING_H
