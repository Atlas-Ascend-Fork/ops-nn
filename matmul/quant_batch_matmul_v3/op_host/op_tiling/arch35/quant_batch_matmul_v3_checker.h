/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v3_checker.h
 * \brief
 */
#pragma once
#include "quant_batch_matmul_v3_checker_base.h"

namespace optiling {

class QuantBatchMatmulV3Checker : public QuantBatchMatmulV3CheckerBase {
public:
    QuantBatchMatmulV3Checker(gert::TilingContext* context, const QuantBatchMatmulInfo& inputParams, NpuArch npuArch)
        : QuantBatchMatmulV3CheckerBase(context, inputParams), npuArch_(npuArch)
    {}

    ~QuantBatchMatmulV3Checker() override = default;
    bool CheckDtype() const override;
    bool CheckShape(const std::vector<gert::Shape*>& mandatoryShape, const gert::StorageShape* biasShape,
                    const gert::StorageShape* pertokenShape, const std::vector<int64_t>& dimValueOfMKN) const override;

protected:
    bool CheckABDtypes() const;
    bool CheckScalesDtype() const;
    bool CheckScaleDtypeWithPertoken() const;
    bool CheckBiasDtype() const;
    bool CheckOutputDtype() const;
    bool CheckDtypesInRange() const;
    bool CheckDtype4WeightNz() const;
    bool CheckWeightNzAbDtypes() const;
    bool CheckWeightNzDtype4Hifloat8() const;
    bool CheckWeightNzDtype4Fp4E2M1() const;
    bool CheckWeightNzDtype4Fp8E4M3() const;
    bool CheckInputValidInPerblockMode(const gert::Shape& scaleShape, const gert::StorageShape* pertokenShape,
                                       const gert::Shape& x1Shape, const gert::Shape& x2Shape) const;
    bool CheckDimValidInPerblockMode(size_t x1ShapeLen, size_t x2ShapeLen, size_t pertokenShapeLen,
                                     size_t scaleShapeLen) const;
    bool CheckBatchValidInPerblockMode(const gert::Shape& scaleShape, const gert::Shape& pertoken,
                                       const gert::Shape& x1Shape, const gert::Shape& x2Shape) const;
    bool CheckInputValidInMxPerGroupMode(const gert::Shape& scaleShape, const gert::StorageShape* pertokenShape,
                                         const gert::Shape& x1Shape, const gert::Shape& x2Shape,
                                         const std::vector<int64_t>& dimValueOfMKN) const;
    bool CheckInputValidInHif4PerGroupMode(const gert::Shape& scaleShape, const gert::StorageShape* pertokenShape,
                                           const gert::Shape& x1Shape, const gert::Shape& x2Shape,
                                           const std::vector<int64_t>& dimValueOfMKN) const;
    bool CheckShapeValidInPerblockMode(const gert::Shape& scaleShape, const gert::Shape& pertoken,
                                       const gert::Shape& x1Shape, const gert::Shape& x2Shape) const;
    bool CheckGroupValidInPerblockMode() const;
    bool PerTokenDimValueCheck(const gert::Shape& scaleShape, const gert::StorageShape* pertokenShape) const;
    bool CheckShapeInRangeForOptionalInputs(const gert::Shape& scaleShape, const gert::StorageShape* biasShape,
                                            const gert::StorageShape* pertokenShape,
                                            const gert::StorageShape* offsetShape, size_t outDimNum) const;
    bool CheckDimValue(const gert::Shape& scaleShape, const gert::StorageShape* biasShape,
                       const gert::StorageShape* pertokenShape, const gert::StorageShape* offsetShape,
                       const std::vector<int64_t>& dimValueOfMKN) const;
    bool CheckShapeInBoundary(const gert::Shape& shape, uint32_t shapeIdx) const;
    bool BiasShapeCheck(const gert::Shape& biasShape) const;
    bool ExtraInputCheck() const;
    bool LogicXOR(bool cond1, bool cond2) const;
    bool CheckKAxisGreaterThanTwo(const std::vector<int64_t>& dimValueOfMKN, const char* dtypeDesc) const;
    bool CheckInnerAxisIsEven(const std::vector<int64_t>& dimValueOfMKN, const char* dtypeDesc) const;
    bool CheckPacked4BitConstraints(const std::vector<int64_t>& dimValueOfMKN, const char* dtypeDesc) const;
    bool CheckABDtypesSame() const;
    bool IsFp4Input() const;
    bool IsHif4Input() const;

    bool CheckPerGroupPertokenScaleShapeCheck(const gert::StorageShape* pertokenShape, uint64_t groupDivisor,
                                              int64_t expectedLastDim, const char* quantMode) const;
    bool CheckPerGroupScaleShapeCheck(const gert::Shape& scaleShape, uint64_t groupDivisor, int64_t expectedLastDim,
                                      const char* quantMode, bool scaleTransposedWithNzFormat) const;
    bool CheckBatchValidInPerGroupMode(const gert::Shape& scaleShape, const gert::Shape& pertoken,
                                       const gert::Shape& x1Shape, const gert::Shape& x2Shape,
                                       const char* quantMode) const;
    bool CheckGroupSizeInPerGroupMode(uint64_t expectedGroupSizeK, const char* quantMode) const;

private:
    bool IsArch92() const { return npuArch_ == NpuArch::DAV_9201 || npuArch_ == NpuArch::DAV_9202; }
    const std::vector<ge::DataType>& GetLegalInputDtypes() const;
    const std::vector<ge::DataType>& GetLegalOutputDtypes() const;
    const char* GetLegalInputDtypesDesc() const;
    const char* GetLegalOutputDtypesDesc() const;

    NpuArch npuArch_;
};
} // namespace optiling
