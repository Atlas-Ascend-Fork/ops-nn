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
 * \file weight_quant_batch_matmul_v2_checker_for_920r1.h
 * \brief
 */
#pragma once
#include "../weight_quant_batch_matmul_v2_tiling.h"

namespace optiling {

class WeightQuantBatchMatmulV2CheckerFor920R1 {
public:
    WeightQuantBatchMatmulV2CheckerFor920R1(gert::TilingContext* context) : context_(context) {}

    ~WeightQuantBatchMatmulV2CheckerFor920R1() {};

    ge::graphStatus Check();

private:
    bool isA16MxFp4_ = false;
    bool isA16HiF4_ = false;
    bool isA16W4C016PerG_ = false;
    bool isNZC016_ = false;
    ge::graphStatus CheckContext();
    bool CheckDtype();
    bool CheckAntiquantScaleDtype();
    bool CheckAttr();
    bool CheckShape();
    bool CheckInputShape(const gert::StorageShape* xShape, const gert::StorageShape* weightShape);
    bool CheckInputDimNum(const gert::StorageShape* xShape, const gert::StorageShape* weightShape);
    bool CheckInputSize(const gert::StorageShape* xShape, const gert::StorageShape* weightShape);
    bool CheckAntiQuantShape(const gert::StorageShape* antiQuantScaleShape,
                             const gert::StorageShape* antiQuantOffsetShape);
    bool CheckAntiQuantScaleDim(size_t antiQuantScaleDimNum, size_t maxAntiQuantScaleShapeLen);
    bool CheckAntiQuantOffsetNotProvided(const gert::StorageShape* antiQuantOffsetShape);
    bool CheckAntiQuantPerChannelSize(size_t antiQuantScaleShapeSize);
    bool BuildAntiQuantExpectShape(gert::Shape& expectShape, uint64_t& kNum, bool isA16W8C016PerG);
    bool BuildPerGroupExpectShape(gert::Shape& expectShape, uint64_t& kNum, bool isA16W8C016PerG);
    bool BuildPerGroupQuantExpectShape(gert::Shape& expectShape, uint64_t& kNum);
    bool CheckAntiQuantScaleAndOffsetShape(const gert::Shape& expectShape,
                                           const gert::StorageShape* antiQuantScaleShape,
                                           const gert::StorageShape* antiQuantOffsetShape);
    bool CheckShapeAdvanced();
    bool CheckKNAlignment(uint64_t alignment, const char* reason, bool checkK = true) const;
    bool CheckAlignmentAndGroupSize();
    gert::TilingContext* context_ = nullptr;
    WeightQuantBatchMatmulInfo inputParams_;
};
} // namespace optiling
