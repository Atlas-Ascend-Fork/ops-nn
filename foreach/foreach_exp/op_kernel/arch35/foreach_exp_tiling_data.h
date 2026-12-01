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
 * \file foreach_exp_tiling_data.h
 * \brief tiling data struct for foreach_exp
 */

#ifndef FOREACH_EXP_TILING_DATA_H
#define FOREACH_EXP_TILING_DATA_H

constexpr int32_t FOREACH_EXP_MAX_TENSOR_NUM = 256;
// SIMT threads per block, shared by the host tiling, the kernel and the tiling UT.
constexpr uint32_t FOREACH_EXP_SIMT_THREAD_NUM = 1024;

// The header is placed first so that the tensor-owned kernel only copies this small part
// of the tiling data; the per-tensor prefix is then read from GM directly inside the VF.
struct ForeachExpTilingHeader {
    int32_t needCoreNum = 0;
    int32_t tensorCount = 0;
    int64_t totalElements = 0;
    int32_t useLegacy = 0;
    int32_t useTensorOwned = 0;
};

struct ForeachExpTilingData {
    ForeachExpTilingHeader header;
    int64_t prefix[FOREACH_EXP_MAX_TENSOR_NUM + 1] = {0};
};

#endif // FOREACH_EXP_TILING_DATA_H
