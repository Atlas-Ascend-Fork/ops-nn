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
// Pass1 uses two X slots and two W slots. Pass2 reserves one W-tile stride for dZ and two for W.
constexpr unsigned int kArch22L1Bytes = 384u * 1024u;
} // namespace NsChunkLoss

#endif
