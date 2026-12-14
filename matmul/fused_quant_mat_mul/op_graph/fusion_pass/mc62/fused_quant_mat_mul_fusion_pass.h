/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef NN_FUSED_QUANT_MATMUL_FUSION_PASS_H
#define NN_FUSED_QUANT_MATMUL_FUSION_PASS_H

#include "ge/fusion/pass/pattern_fusion_pass.h"

namespace ops {
// Migrated from canndev fused_quant_matmul_fusion_pass.cc onto the PR 12771
// PatternFusionPass paradigm (ops-nn plugin registration, no json whitelist), and
// extended with the DAV_RESV X2 per-group + relu (+ optional requant) branch:
//   QBMMV3/V4 -> Relu -> [AscendQuant]  =>  FusedQuantMatMul
// Per-group keeps the multi-dim deq_scale and carries requant via the FP32[1] y_scale
// (relu runs in the AIV epilogue, requant is NOT re-encoded into the FixPipe scale).
class __attribute__((visibility("default"))) FusedQuantMatMulFusionPass : public ge::fusion::PatternFusionPass {
protected:
    std::vector<ge::fusion::PatternUniqPtr> Patterns() override;
    bool MeetRequirements(const std::unique_ptr<ge::fusion::MatchResult>& result) override;
    ge::fusion::GraphUniqPtr Replacement(const std::unique_ptr<ge::fusion::MatchResult>& result) override;
    ge::Status Run(ge::GraphPtr& graph, ge::CustomPassContext& context) override;
    ge::Status Fuse(ge::GraphPtr& graph, ge::CustomPassContext& context);

private:
    struct RunState;
    std::shared_ptr<RunState> state_;
};
} // namespace ops
#endif
