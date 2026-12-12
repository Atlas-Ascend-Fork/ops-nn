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
 * \file reverse_sequence_rowperm_tiling.h
 * \brief 行置换模板 tiling: POST(最内连续段)较大的形态整行连续搬运, sDim==1 整体恒等搬运
 */

#ifndef REVERSE_SEQUENCE_ROWPERM_TILING_H_
#define REVERSE_SEQUENCE_ROWPERM_TILING_H_

#pragma once
#include "register/tilingdata_base.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "util/math_util.h"
#include "reverse_sequence_tiling_common.h"

namespace optiling {

using Ops::NN::Optiling::TilingBaseClass;

class ReverseSequenceRowPermTiling : public TilingBaseClass {
public:
    explicit ReverseSequenceRowPermTiling(gert::TilingContext* context) : TilingBaseClass(context) {}

    ~ReverseSequenceRowPermTiling() override {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    void DumpTilingInfo() override;
    void SetTilingData() const;

public:
    uint64_t coreNum_ = 1;
    uint64_t ubSize_ = 0;

private:
    bool SbaDmaWouldRun() const;

    ReverseInputInfo inputData_;
    bool isArch92_ = false;
    bool pureCopy_ = false;
    int64_t sDim_ = 0;
    int64_t bDim_ = 0;
    int64_t aLenElems_ = 0;
    int64_t rowBytes_ = 0;
    int64_t totalRows_ = 0;
    int64_t sStride_ = 0;
    int64_t bStride_ = 0;
    int64_t chunksPerRow_ = 0;
    int64_t chunkElems_ = 0;
    int64_t blockFactor_ = 0;
    int64_t blockTail_ = 0;
    int64_t usedCoreNum_ = 0;
};

} // namespace optiling
#endif // REVERSE_SEQUENCE_ROWPERM_TILING_H_
