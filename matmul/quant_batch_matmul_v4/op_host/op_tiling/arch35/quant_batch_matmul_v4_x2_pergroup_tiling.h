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
 * \file quant_batch_matmul_v4_x2_pergroup_tiling.h
 * \brief QuantBatchMatmulV4 wrapper over the qbmmv3 X2 per-group tiling (DAV_RESV).
 *
 * Wraps X2PerGroupTiling instead of duplicating it: the tiling computation is the
 * qbmmv3 per-group logic; this wrapper only adapts the v4 input ports, validates the
 * y_scale contract (FP32[1], present iff y is INT8) and re-encodes the tiling key in
 * the QuantBatchMatmulV4 layout with kernel types 12/13/14.
 */
#pragma once

#include "quant_batch_matmul_v4_checker_for_mmads8s4.h"
#include "../../../../quant_batch_matmul_v3/op_host/op_tiling/arch35/quant_batch_matmul_v3_pergroup_tilling.h"

namespace optiling {

// Registered before LUT_PRIORITY so the DAV_RESV registerList tries the per-group route
// first. 0-9 are taken by quant_batch_matmul_v4_tiling_registry.cpp; the registry rejects
// duplicate priorities at process startup, so this template must use 10.
constexpr int32_t X2_PERGROUP_V4_PRIORITY = 10;

class QuantBatchMatmulV4X2PerGroupTiling : public X2PerGroupTiling {
public:
    explicit QuantBatchMatmulV4X2PerGroupTiling(gert::TilingContext* context) : X2PerGroupTiling(context) {}
    ~QuantBatchMatmulV4X2PerGroupTiling() override = default;

    uint64_t GetTilingKey() const override;

protected:
    // QuantBatchMatmulV4 input order: x1, x2, bias, x1_scale, x2_scale, y_scale,
    // x1_offset, x2_offset, y_offset, x2_table.
    uint32_t GetX1Idx() const override { return X1_INDEX_V4; }
    uint32_t GetX2Idx() const override { return X2_INDEX_V4; }
    uint32_t GetScaleIdx() const override { return X2_SCALE_INDEX_V4; }
    uint32_t GetOffsetIdx() const override { return X2_OFFSET_INDEX_V4; }
    uint32_t GetBiasIdx() const override { return BIAS_INDEX_V4; }
    uint32_t GetPertokenIdx() const override { return X1_SCALE_INDEX_V4; }

    // The shared tiling-util checker assumes the qbmmv3 port layout; dispatch to the v4
    // checker, whose per-group branch carries the y_scale/bias FP16/FP32-scale rules.
    bool CheckDtype() const override;
    bool CheckShape(const std::vector<gert::Shape*>& mandatoryShape, const gert::StorageShape* biasShape,
                    const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN) const override;
    // x2_scale is optional on the v4 IR: fail cleanly when absent instead of dereferencing.
    bool AnalyzeDtype() override;
    // The OPTIONAL x2_scale port is invisible to the mandatory accessors the base
    // CheckContext/GetScaleShape use; override them like the v4 LUT (ASW) route does.
    // Scale presence is enforced in AnalyzeDtype.
    ge::graphStatus CheckContext() override;
    const gert::Shape& GetScaleShape(const size_t index) override;
    // The requant form outputs INT8: admit it in the mode gate (IsX2PerGroupScale) so the
    // per-group strategy is selected; the y/y_scale linkage is enforced by the v4 checker.
    bool IsX2PerGroupOutputDtype() const override
    {
        return inputParams_.cDtype == ge::DT_FLOAT16 || inputParams_.cDtype == ge::DT_INT8;
    }
    // QuantBatchMatmulV4CompileInfo is not layout-compatible with the v3 struct the shared
    // base reinterprets (no l2Size/socVersionStr); query the platform like the v4 ASW route.
    bool SetPlatformInfoForTiling() override;
};
} // namespace optiling
