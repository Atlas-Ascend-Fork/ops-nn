# LRUCacheV2

## Product Support

|Product             |  Supported  |
|:-------------------------|:----------:|
| <term>Ascend 960DT products</term> |√|
| <term>Ascend 950PR&950DT products</term> |√|
| <term>Atlas A3 products</term> | √ |
| <term>Atlas A2 products</term> | √ |
| <term>Atlas 200I/500 A2 inference products</term> |      ×     |
| <term>Atlas inference products</term> |      ×     |
| <term>Atlas training products</term> |      ×     |

## Description

- Function: set-associative LRU cache for recommendation embedding tables. `way_num` is fixed to 64, `set_num = tag_num / 64`, and the set of an index is `(index >> log2(pre_route_count)) % set_num`. Every cache slot carries a recency timestamp; the timestamps and the call counter live in the operator workspace and PERSIST across calls, so "least recently used" is measured across calls. The operator processes `index_list` in two phases:
  - **Phase 1 (classify)**: every index is classified as hit/miss against the INITIAL `tag` state; no tag is modified in this phase. Hit: the entry's timestamp is set to THIS call's timestamp, the set's `cache_count` grows by one (hit OCCURRENCES, repeated hits included) and the entry's element offset in the cache is output in `index_offset_list`; Miss: output -1 and record the index in its set's miss list. Since tags are untouched, an index that missed earlier in the same call is still a miss when it repeats.
  - **Phase 2 (exchange)**: each set independently replays its miss list and takes at most `way_num - cache_count` misses. The k-th exchanged miss evicts the k-th entry of the set in ASCENDING timestamp order (ties resolved to the HIGHEST way index): the entry least recently used across ALL calls goes first, while entries hit in this call carry the largest timestamp and are never chosen. The evicted entry is written back to `data`, the missed index is loaded from `data` into the cache, the tag is updated and the slot's timestamp is set to this call's. Misses the set could not take are its OVERFLOW and go to `not_in_cache_index_list`.
  - When `is_last_call` is **exactly 1** (the flush marker; any other value is an incremental call), the call counter still advances and the whole cache is flushed back to `data`; `index_offset_list`, `not_in_cache_index_list` and `not_in_cache_number` are all written as 0 (this makes the outputs independent of the output buffer's initial content).

> ⚠️ `data`, `cache` and `tag` are updated in place (inputs and outputs share names and memory). The phase-2 load reads the IN-PLACE updated `data`: a row written back by an earlier exchange is visible to later loads.

## Parameters

|Name|In/Out/Attr|Description|Dtype|Format|
|---|---|---|---|---|
|index_list|Input|1-D index sequence. An index outside [0, N) is a miss: not exchanged, not counted as overflow, offset -1.|INT32, INT64|ND|
|data|Input|Host embedding table, shape [N, embedding_dim].|FLOAT16, FLOAT|ND|
|cache|Input|GM cache, 1-D, length tag_num * embedding_dim.|FLOAT16, FLOAT|ND|
|tag|Input|Cache tag, 1-D, length tag_num = set_num * way_num.|INT32, INT64|ND|
|is_last_call|Input|1-D tensor of shape [1] with exactly one element (a 0-D scalar is rejected by the tiling). **Exactly 1** is the flush marker: every non-empty cache slot is written back to data and index_list is not processed; any other value (0 included) is an incremental call.|INT32, INT64|ND|
|data|Output|Shares name and storage with the input data (updated in place): evicted entries, on a flush every non-empty slot, are written back to it.|FLOAT16, FLOAT|ND|
|cache|Output|Shares name and storage with the input cache (updated in place): exchanged-in entries are written to it.|FLOAT16, FLOAT|ND|
|tag|Output|Shares name and storage with the input tag (updated in place): the slot of an exchanged-in entry receives its index.|INT32, INT64|ND|
|index_offset_list|Output|Element offset of every index in the flattened cache, i.e. (set_id * 64 + way_id) * embedding_dim; -1 for a miss; all 0 on a flush.|INT32, INT64|ND|
|not_in_cache_index_list|Output|The OVERFLOW of this call: each set's misses beyond its exchange bound `way_num - cache_count`; missed indices that were exchanged into the cache are NOT listed. The first not_in_cache_number entries are valid and their order is not deterministic; all 0 on a flush.|INT32, INT64|ND|
|not_in_cache_number|Output|1-D tensor of shape [1] whose single element is the number of overflowed misses; 0 on a flush.|INT32, INT64|ND|
|pre_route_count|Attribute|Set-index factor, must be power of 2.|INT|-|

## Constraints

- `way_num` is fixed to 64; `tag_num` must be a multiple of 64; `set_num = tag_num / 64` must be a power of 2.
- `cache` element count must equal `tag_num * embedding_dim`.
- **dtype combinations**: `index_list`, `tag` and `is_last_call` must share one integer width (all INT32 or all INT64), and `data` and `cache` must share one float type (both FLOAT16 or both FLOAT); there are 4 legal combinations: {INT32, INT64} x {FLOAT16, FLOAT}. `index_offset_list`, `not_in_cache_index_list` and `not_in_cache_number` take the dtype of `index_list`.
- `pre_route_count` must be a power of 2.
- **size bounds**: `tag_num <= 1048576` (2^20); with INT32 indices the `index_list` length must be <= 2^31 - 1; the total byte size of cache and of data (`tag_num x embedding_dim x dtype size`, `N x embedding_dim x dtype size`) must not exceed 2^63 - 1. The tiling rejects any configuration beyond these bounds.
- `is_last_call` should only be 0 (incremental access) or 1 (flush); any other value takes the incremental path.
- An index outside `[0, N)` is treated as a miss: not exchanged, not counted as overflow, and its `index_offset_list` entry is -1.
- **Offset range on the int32 path**: `index_offset_list` takes the dtype of `index_list`. With INT32 indices `(tag_num - 1) * embedding_dim` must not exceed `2^31 - 1`, otherwise a hit offset would overflow int32 into a value that is neither a valid offset nor the -1 miss marker; the tiling rejects such a shape — use INT64 indices or shrink the cache. INT64 has no such limit.
- **Exchange bound**: per call a set exchanges at most `way_num - cache_count` (64 minus the set's hit occurrences in this call) misses, clamped at 0. Misses beyond that overflow: no eviction, no load, reported in `not_in_cache_index_list` and counted in `not_in_cache_number`, their `index_offset_list` stays -1. `cache_count` counts hit OCCURRENCES, so repeated hits of one entry consume the bound several times; a set hit at least 64 times in one call overflows every miss.
- **`tag` must be well-formed**: when `tag[i]` is within `[0, N)` its home set must equal `i / 64`; values outside `[0, N)` are empty slots (never hit, never written back). Otherwise different sets may read and write the same `data` row concurrently and the device result differs from the serial reference.
- **Cross-call state**: the timestamps and the call counter live in the workspace and rely on the runtime reusing the workspace while the same graph is re-executed (verified for the GE graph mode; a fresh workspace is zero-initialised). A check word guards this: whenever it does not match (first call, a newly allocated workspace, or a changed `tag_num`) the state is reset and the operator degrades to within-call LRU.
- The order of the first `not_in_cache_number` entries of `not_in_cache_index_list` is not deterministic on device (cross-set concurrent allocation); sort before comparing.

## Invocation Description

| Invocation method | Invocation sample | Description |
|----------|----------|------|
| Graph-mode invocation | [test_geir_lru_cache_v2](./examples/test_geir_lru_cache_v2.cpp) | Invoke the LRUCacheV2 operator by constructing a graph through the [operator IR](./op_graph/lru_cache_v2_proto.h). |
