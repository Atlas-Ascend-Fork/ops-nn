/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHUNK_LOSS_L1_LAYOUT_ARCH22_H_
#define CHUNK_LOSS_L1_LAYOUT_ARCH22_H_

namespace NsChunkLoss {
// Pass1 needs 384 KiB. Pass2 can use one 64-KiB dZ slot and three 128-KiB W slots.
constexpr unsigned int kArch22L1Bytes = 448u * 1024u;
} // namespace NsChunkLoss

#endif
