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
 * \file lru_cache_v2_proto.h
 * \brief
 */

#ifndef LRU_CACHE_V2_PROTO_H_
#define LRU_CACHE_V2_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
 *@brief set associative LRU cache for embedding, run on aicore.
 *
 *@par Inputs:
 * @li index_list: A tensor. Must be int32 or int64. Exchange index list.
 * @li data: A tensor. Must be float16 or float32. Host data, shape is [N, embedding_dim].
 * @li cache: A tensor. Must be float16 or float32. Gm cache, shape is [tag_num * embedding_dim].
 * @li tag: A tensor. Must be int32 or int64. Cache's tag, shape is [tag_num], tag_num = set_num * way_num.
 * @li is_last_call: A tensor. Must be int32 or int64, shape is [1]. Only the value 1 is the flush marker:
 *  write every non-empty cache slot back to data and do not process index_list; any other value (0 included)
 *  is an incremental call that processes index_list.
 *
 *@par Outputs:
 * @li data: A tensor. Output data, in-place updated data.
 * @li cache: A tensor. Output gm cache, in-place updated cache.
 * @li tag: A tensor. Output cache's tag, in-place updated tag.
 * @li index_offset_list: A tensor. Offset of every index in cache, -1 means not in cache before current call.
 * @li not_in_cache_index_list: A tensor. The OVERFLOW of this call: the missed indices that could not be
 *  exchanged into the cache (each set's misses beyond its exchange bound way_num - cache_count). Missed
 *  indices that were exchanged into the cache are not listed. The first not_in_cache_number[0] entries are valid.
 * @li not_in_cache_number: A tensor. Shape is [1]. Number of the overflowed misses, 0 on a flush.
 *
 *@par Attributes:
 * @li pre_route_count: Required, int, must be power of 2. The pre-route count used to compute the cache set.
 */

// The built-in operator prototypes define LRUCacheV2 as well. The guard macro
// lets whichever header is included first define the operator, so that a
// build unit that sees both does not register it twice.
#ifndef OPS_PROTO_DEF_LRUCACHEV2
#define OPS_PROTO_DEF_LRUCACHEV2
REG_OP(LRUCacheV2)
    .INPUT(index_list, TensorType::BasicType())
    .INPUT(data, TensorType::BasicType())
    .INPUT(cache, TensorType::BasicType())
    .INPUT(tag, TensorType::BasicType())
    .INPUT(is_last_call, TensorType::BasicType())
    .OUTPUT(data, TensorType::BasicType())
    .OUTPUT(cache, TensorType::BasicType())
    .OUTPUT(tag, TensorType::BasicType())
    .OUTPUT(index_offset_list, TensorType::BasicType())
    .OUTPUT(not_in_cache_index_list, TensorType::BasicType())
    .OUTPUT(not_in_cache_number, TensorType::BasicType())
    .REQUIRED_ATTR(pre_route_count, Int)
    .OP_END_FACTORY_REG(LRUCacheV2)
#endif

} // namespace ge
#endif // LRU_CACHE_V2_PROTO_H_
