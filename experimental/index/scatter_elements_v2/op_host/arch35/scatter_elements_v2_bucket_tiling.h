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
 * \file scatter_elements_v2_bucket_tiling.h
 * \brief Independent arch35 tiling template for large 1D non-deterministic none bucket scatter (500xxxx).
 */
#ifndef SCATTER_ELEMENTS_V2_BUCKET_TILING_H_
#define SCATTER_ELEMENTS_V2_BUCKET_TILING_H_

#include <cstdint>
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "scatter_elements_v2_base_tiling.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ScatterElementsV2BucketTilingData)
TILING_DATA_FIELD_DEF(uint32_t, count);
TILING_DATA_FIELD_DEF(uint32_t, varSize);
TILING_DATA_FIELD_DEF(uint32_t, chunk);
TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
TILING_DATA_FIELD_DEF(uint32_t, pitch);
TILING_DATA_FIELD_DEF(uint32_t, sorted);
TILING_DATA_FIELD_DEF(uint32_t, recordOffset);
TILING_DATA_FIELD_DEF(uint32_t, auxOffset);
TILING_DATA_FIELD_DEF(uint32_t, tempOffset);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ScatterElementsV2_5001002, ScatterElementsV2BucketTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElementsV2_5000001, ScatterElementsV2BucketTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElementsV2_5000002, ScatterElementsV2BucketTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElementsV2_5000004, ScatterElementsV2BucketTilingData)
REGISTER_TILING_DATA_CLASS(ScatterElementsV2_5001004, ScatterElementsV2BucketTilingData)

class ScatterElementsV2BucketTiling : public ScatterElementsV2Arch35BaseTiling {
public:
    explicit ScatterElementsV2BucketTiling(gert::TilingContext* context) : ScatterElementsV2Arch35BaseTiling(context) {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    void DumpTilingInfo() override;

private:
    bool PlanBucketScatter();

    uint32_t indexBytes_ = 0;
    uint32_t valueBytes_ = 0;
    ScatterElementsV2BucketTilingData bucketPlan_;
};
} // namespace optiling
#endif // SCATTER_ELEMENTS_V2_BUCKET_TILING_H_
