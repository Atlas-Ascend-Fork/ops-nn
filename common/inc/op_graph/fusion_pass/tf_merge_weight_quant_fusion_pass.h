/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COMMON_OP_GRAPH_FUSION_PASS_TF_MERGE_WEIGHT_QUANT_FUSION_PASS_H_
#define COMMON_OP_GRAPH_FUSION_PASS_TF_MERGE_WEIGHT_QUANT_FUSION_PASS_H_

#include "ge/fusion/pass/fusion_base_pass.h"

namespace ops {

/*!
 * \brief tf merge weight quant fusion pass
 *
 * merge the weight const / bias const of the AscendQuant -> CUBE -> (BiasAdd) -> AscendDequant chain
 * into the cube node (equals the legacy TfMergeWeightQuantFusionPass):
 * - MergeWeight: the WeightQuant(AscendWeightQuant/Sub) input of the cube is folded back to the weight
 *   const (format HWCN for MatMulV2), the Sub wrapper is removed and relinked
 * - MergeBias: the bias const is attached to the cube bias input (Cast wrapper removed, fp32 data cast
 *   to int32 in place), the BiasAdd node is removed and the cube output is relinked to its consumers
 */
class __attribute__((visibility("default"))) TfMergeWeightQuantFusionPass : public ge::fusion::FusionBasePass {
public:
    TfMergeWeightQuantFusionPass() = default;
    ~TfMergeWeightQuantFusionPass() override = default;
    TfMergeWeightQuantFusionPass(const TfMergeWeightQuantFusionPass&) = delete;
    TfMergeWeightQuantFusionPass& operator=(const TfMergeWeightQuantFusionPass&) = delete;

    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext& passContext) override;
};

} // namespace ops

#endif // COMMON_OP_GRAPH_FUSION_PASS_TF_MERGE_WEIGHT_QUANT_FUSION_PASS_H_
