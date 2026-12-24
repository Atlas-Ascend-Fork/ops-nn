/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_tiling.h
 * \brief Layout twin of LRNGradTiling (UT only).
 *
 * Field twin of the PyPTO codegen generated LRNGradTiling_tiling.h (a plain class, explicitly included by
 * op_host/arch35/lrn_grad_tiling.cpp and shared by host and kernel): UT builds and runs independently of
 * codegen through this header. The fields are kept in sync with the following three places:
 * the LRNGradTiling dataclass in op_kernel/lrn_grad.py, the codegen generated
 * LRNGradTiling_tiling.h, and the LRNGradTilingData macro definition in op_host/arch35/lrn_grad_tiling.cpp
 * (nTotal/channels/hw/radius are int64, alpha/beta/bias are float).
 */

#ifndef LRN_GRAD_TILING_H_
#define LRN_GRAD_TILING_H_

#include <cstdint>

class LRNGradTiling {
public:
    int64_t nTotal; // batch size N
    int64_t channels;
    int64_t hw;
    int64_t radius; // depth_radius
    float alpha;
    float beta;
    float bias;
    float negTwoAb; // -2*alpha*beta, computed in f64 on the host (recomputing in f32 on the kernel side would overflow)
};

#endif // LRN_GRAD_TILING_H_
