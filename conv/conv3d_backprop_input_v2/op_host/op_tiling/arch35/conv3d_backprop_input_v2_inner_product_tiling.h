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
 * \file conv3d_backprop_input_v2_inner_product_tiling.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_TILING_H
#define CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_TILING_H

#include "conv3d_backprop_input_v2_tiling_base.h"

namespace Ops {
namespace NN {
namespace Conv {

class Conv3DDXV2InnerProductTiling : public Conv3DBackpropInputV2BaseTiling {
public:
    explicit Conv3DDXV2InnerProductTiling(gert::TilingContext* context) : Conv3DBackpropInputV2BaseTiling(context) {}
    ~Conv3DDXV2InnerProductTiling() override = default;

protected:
    bool IsCapable() override;
    ge::graphStatus DoLibApiTiling() override;

    // ============================== 局部 W 切分(localW) ==============================
    struct LocalWAttemptState {
        TilingRunInfo tilingRunInfo;
        int32_t initOutputFlag;
        uint8_t loadB1Condition;
        uint8_t loadB2Condition;
        uint8_t kernelSplitMode;
        uint8_t groupConvMode;
        bool a1DbFlag;
        bool b1DbFlag;
        int32_t isBiasFullLoad;
        uint32_t singleIterateDk;
        bool enableLocalWSplit;
        uint64_t localWSplitTileW;
    };
    LocalWAttemptState SnapshotLocalWAttempt() const;
    void RestoreLocalWAttempt(const LocalWAttemptState& state);
    bool ChooseLocalWTile(const L0TilingParams& l0Params);
    bool RunLocalWRecompute(L0TilingParams& l0Params, L1TilingParams& l1Params, CoreTilingParams& coreParams);
    bool TryJointLocalWSplit(uint64_t baselineCriticalWork);
    uint64_t GetStrategyCriticalWork(uint64_t baseM, uint64_t singleCoreCin, uint64_t singleCoreM) const;

    // ============================== M 轴均衡切分(balanceM) ==============================
    bool IsBalancedMSplitCapable();
    bool IsBalancedMBusinessAdmitted() const;
    bool ApplyBalancedMSplit(CoreTilingParams& coreParams, const L0TilingParams& l0Params);

private:
    // ============================== SplitK(Cout 轴切分)准入 ==============================
    bool CheckBasicSplitKCondition();
    void SetSplitKRunInfo(uint32_t hkWk, uint32_t coutThreshold, uint32_t coutSegmentCount);
    ge::graphStatus CalcKSegment();
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_INNER_PRODUCT_TILING_H
