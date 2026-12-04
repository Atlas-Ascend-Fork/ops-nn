# aclnnUnionSparseGen

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:04:10.431Z pushedAt=2026-11-25T07:56:35.370Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Generates the ascending KV (Key/Value) block union, the number of union blocks, and the query bitmask per KV position required for sparse attention. It does not perform attention computation.

- Formula:

Let the number of queries per group be $W$ and the KV block size be $Y$. Each request is grouped contiguously by valid query length, with at most $W$ queries per group. Queries are not merged across requests.

The following formula describes one group of queries for a single sparse head. The group contains $n$ valid queries. The valid query length and valid KV length of request $b$ are $Q_b$ and $V_b$, respectively. $q_i$ is the 0-based position of query $i$ within the request. The mask type $m$ determines the right boundary $E_i$ of the KV positions visible to query $i$. The boundary itself is not included in the visible range:

| Mask type $m$ | Visible boundary $E_i$ |
|---|---|
| 0: non-causal | $E_i=V_b$ |
| 1: bottom-right aligned causal | $E_i=V_b-Q_b+q_i+1$ |

Each query reads the input prefix by the number of blocks per row, with the length limited to [0,K], where $K$ is the block index capacity per row. Negative numbers and block numbers completely outside the valid KV range do not participate in computation. Block numbers are relative to the KV starting point of the request. The selected block set $S_i$ is also controlled by the tail block mode $R$:

| Tail block mode $R$ | Selected block set $S_i$ |
|---|---|
| 0: explicit list | All valid explicit blocks are reserved. Blocks whose causal mask is all 0 are also reserved. |
| 1: auto-fill tail | Only fully visible blocks with numbers less than $\lfloor\max(E_i,0)/Y\rfloor$ are reserved from explicit blocks. When $E_i>0$ and $E_i$ is not divisible by $Y$, the tail block $\lfloor E_i/Y\rfloor$ is added. |

The ascending deduplicated union $D$ and the actual number of union blocks $C$ are:

$$
D=\operatorname{sort}\left(\bigcup_{i=0}^{n-1}S_i\right),\qquad C=|D|.
$$

Let $d_r=D[r]$. The KV position corresponding to the intra-block offset $t$ is $p=Yd_r+t$, where $0\le r<C$ and $0\le t<Y$. The query bitmask $M$ expanded in the order of union blocks is:

$$
M[rY+t]=\sum_{i=0}^{n-1}2^i\,\mathbf{1}[d_r\in S_i]\,\mathbf{1}[p<E_i].
$$

$\mathbf{1}[\cdot]$ takes 1 when the condition holds, and 0 otherwise. Therefore, the $i$-th bit of $M$ indicates whether query $i$ selects and can see this KV position. The non-causal mode also preserves the query selection relationship and the valid KV boundary. When the causal boundary is not greater than 0, the corresponding query bits are all 0. When the tail block mode is 0, the two mask types do not change the block union and the number of blocks. When the mode is 1, the visible boundary also participates in block selection, and thus may change the union and the number of blocks.

The input shapes are [H,T,K] and [H,T], respectively, where $H$ is the number of sparse heads, $T$ is the number of query storage rows, and $B$ is the number of requests. The output shapes are [H,G,U], [H,G], and [H,G,UY] in order. The common Torch entry computes the number of output groups $G$, the maximum number of logical blocks $L_{\max}$, and the output capacity per group $U$ from the CPU lengths:

$$
\begin{aligned}
G&=\sum_{b=0}^{B-1}\left\lceil\frac{Q_b}{W}\right\rceil,\\
L_{\max}&=\max\left(1,\left\lceil\frac{V_0}{Y}\right\rceil,\ldots,\left\lceil\frac{V_{B-1}}{Y}\right\rceil\right),\\
U&=\min\bigl(W(K+R),L_{\max}\bigr).
\end{aligned}
$$

When there is no request, $G=0$ and $L_{\max}=1$. The ACLNN direct call uses the caller-preallocated output and validates $G$ and $U$ according to Constraints. The GE graph mode derives $G$ and $U$ from the input shapes and attributes. Each group writes $D$ only in the first $C$ positions, and fills -1 for the remaining block indices. The count of extra output groups and the masks of unused or out-of-bounds KV positions are filled with 0. For the source and combination requirements of valid lengths, see Constraints.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call "aclnnUnionSparseGenGetWorkspaceSize" to obtain the required workspace size and the executor containing the computation flow, and then call "aclnnUnionSparseGen" to perform the computation.

```cpp
aclnnStatus aclnnUnionSparseGenGetWorkspaceSize(
  const aclTensor* sparseBlockIdx,
  const aclTensor* sparseBlockCount,
  const aclTensor* cuSqlenQOptional,
  const aclTensor* cuSqlenKvOptional,
  const aclTensor* seqUsedQOptional,
  const aclTensor* seqUsedKvOptional,
  const aclIntArray* blockShape,
  int64_t          unionSize,
  int64_t          maskType,
  int64_t          maxQSeqlen,
  int64_t          maxKvSeqlen,
  int64_t          layoutSparsePattern,
  bool             isInputIdxSorted,
  int64_t          residualBlockMode,
  int64_t          totalqUnionNum,
  int64_t          maxLogicalBlocks,
  aclTensor*       unionSparseIdx,
  aclTensor*       unionSparseCount,
  aclTensor*       exactMask,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```cpp
aclnnStatus aclnnUnionSparseGen(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnUnionSparseGenGetWorkspaceSize

- **Parameters**

| Parameter | Input/Output | Description | Instructions | Data Type | Data Format | Dimension (Shape) | Non-contiguous Tensor |
|---|---|---|---|---|---|---|---|
| sparseBlockIdx (const aclTensor*) | Input | The logical KV block index selected by each query, used to construct the selected block set $S_i$. | Shape [H,T,K]. Empty tensor is supported. | INT32 | ND | 3 | √ |
| sparseBlockCount (const aclTensor*) | Input | The valid prefix length per row, used to determine the read range of $S_i$. | Shape [H,T]. Empty tensor is supported. During computation, the number of valid blocks is limited to [0,K]. | INT32 | ND | 2 | √ |
| cuSqlenQOptional (const aclTensor*) | Optional input | The query storage prefix sum, used for query storage location. When seqUsedQOptional is not provided, its difference determines $Q_b$. | Shape [B+1]. When nullptr is passed, equal-width slots are used. For combination requirements, see Constraints. | INT64 | ND | 1 | √ |
| cuSqlenKvOptional (const aclTensor*) | Optional input | The KV storage prefix sum. When seqUsedKvOptional is not provided, its difference determines $V_b$. | Shape [B+1]. When omitted, the actual length or the fixed-length attribute is selected according to Constraints. | INT64 | ND | 1 | √ |
| seqUsedQOptional (const aclTensor*) | Optional input | The actual query length of each request, corresponding to $Q_b$. It takes priority over the query prefix sum difference. | Shape [B]. Empty tensor is supported. When omitted, the prefix difference or the fixed-length attribute is selected according to Constraints. | INT32 | ND | 1 | √ |
| seqUsedKvOptional (const aclTensor*) | Optional input | The actual KV length of each request, corresponding to $V_b$. It takes priority over the KV prefix sum difference. | Shape [B]. Empty tensor is supported. When omitted, the prefix difference or the fixed-length attribute is selected according to Constraints. | INT32 | ND | 1 | √ |
| blockShape (const aclIntArray*) | Input | The query/KV block size. The second element corresponds to $Y$. | Must be [1,Y], where Y is 4, 8, 16, or 128. Cannot be nullptr. | INT64 | - | - | - |
| unionSize (int64_t) | Input | The number of queries per group, corresponding to $W$. | Only 8 is supported. | - | - | - | - |
| maskType (int64_t) | Input | The mask mode, corresponding to $m$. It determines the visible boundary $E_i$. | Supports 0 (non-causal) and 1 (bottom-right aligned causal). | - | - | - | - |
| maxQSeqlen (int64_t) | Input | The fixed-length Q slot width. | Ignored when the Q length tensor is provided. Otherwise it must be non-negative. For combination requirements, see Constraints. | - | - | - | - |
| maxKvSeqlen (int64_t) | Input | The fixed-length KV valid length $V_b$. | Ignored when the KV length tensor is provided. Otherwise it must be non-negative. | - | - | - | - |
| layoutSparsePattern (int64_t) | Input | The sparse pattern layout, indicating that the input uses the [H,T,K] layout. | Only 4 is supported. | - | - | - | - |
| isInputIdxSorted (bool) | Input | The sorting commitment for the valid prefix of the input used to construct $S_i$. | Supports true or false. true indicates that the valid prefix is non-decreasing. | - | - | - | - |
| residualBlockMode (int64_t) | Input | The source mode of the selected block set $S_i$. | Corresponds to $R$. Supports 0 (explicit list) or 1 (filter fully visible blocks and pad the tail). | - | - | - | - |
| totalqUnionNum (int64_t) | Input | The hint for the number of output groups $G$. | When -1 is passed, the $G$ of the preallocated output is used. Other values must be consistent with $G$. | - | - | - | - |
| maxLogicalBlocks (int64_t) | Input | The upper limit $L$ of logical blocks for sorting and the membership table. | Supports -1 or [1, INT32_MAX]. ACLNN validates the output capacity according to $U=\min(W(K+R),L)$. For the derivation rule, see Constraints. | - | - | - | - |
| unionSparseIdx (aclTensor*) | Output | The ascending deduplicated union, corresponding to $D$. | Preallocated shape [H,G,U]. Empty tensor is supported. The padding value is -1. | INT32 | ND | 3 | √ |
| unionSparseCount (aclTensor*) | Output | The actual number of union blocks per output group, corresponding to $C$. | Preallocated shape [H,G]. Empty tensor is supported. | INT32 | ND | 2 | √ |
| exactMask (aclTensor*) | Output | The query bitmask per KV position, corresponding to $M$. | Preallocated shape [H,G,UY]. Empty tensor is supported. The $i$-th bit corresponds to query $i$ within the group. | INT32 | ND | 3 | √ |
| workspaceSize (uint64_t*) | Output | Returns the number of bytes of device workspace required for computation. It does not participate in the formula. | Returned by the first-phase API. | - | - | - | - |
| executor (aclOpExecutor**) | Output | Returns the executor containing the computation flow. It does not participate in the formula. | Returned by the first-phase API for use by the second-phase API. | - | - | - | - |

- **Return Value**

aclnnStatus: return status code. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md). The first-phase API checks the parameter descriptions and attributes, and may return the following errors:

| Return Value | Error Code | Description |
|---|---|---|
| ACLNN_ERR_PARAM_NULLPTR | 161001 | A required input, output, blockShape, workspaceSize, or executor is a null pointer. |
| ACLNN_ERR_PARAM_INVALID | 161002 | The data type, format, dimension, attribute, length combination, output shape, or address range does not meet the constraints. |

## aclnnUnionSparseGen

- **Parameters**

| Parameter | Input/Output | Description |
|---|---|---|
| workspace (void*) | Input | The device workspace address. The size is allocated according to the workspaceSize returned by the first-phase API. |
| workspaceSize (uint64_t) | Input | The number of bytes of device workspace returned by the first-phase API. |
| executor (aclOpExecutor*) | Input | The executor returned by the first-phase API. |
| stream (aclrtStream) | Input | The stream on which the computation is executed. |

- **Return Value**

aclnnStatus: return status code. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Only `blockShape=[1,Y]`, `Y∈{4,8,16,128}`, `unionSize=8`, `maskType∈{0,1}`, `layoutSparsePattern=4`, `isInputIdxSorted=true/false`, and `residualBlockMode=0/1` are supported. The window or Union consumption mask mode is not exposed. blockShape must be non-null and have exactly two elements.
- The cu prefix is INT64, and the other input and output tensors are INT32. All are on the same Device, and the data format is ND. `K>0`, dimensions are non-negative, and the dimensions and INT32 byte ranges of the inputs and outputs must all be representable by INT64.
- Non-contiguous inputs are supported. ACLNN converts them to contiguous before computation. Non-contiguous outputs whose element storage locations do not overlap are supported, and are written back according to the output shape, stride, and storageOffset. The caller must provide valid strides and sufficient underlying storage.
- sparseBlockIdx is [H,T,K], and sparseBlockCount is [H,T]. When `isInputIdxSorted=true`, the valid prefix of each row must be non-decreasing. false allows unordered, and both allow duplicates. Block IDs are relative to the KV starting point of the request. Negative IDs and IDs exceeding the valid KV logical domain of the request are ignored. `residual=0` reserves valid explicit blocks. `residual=1` selects blocks by query: only blocks fully within the visible range (`d < floor(max(V,0)/Y)`) are reserved from explicit blocks, and when `V>0` and `V%Y!=0`, the incomplete tail block `floor(V/Y)` is added, then merged and deduplicated. The tail block participates in unionSparseIdx, unionSparseCount, and exactMask. When `maskType=1`, `V=KV-Q+query local position+1`. When `maskType=0`, V is the actual valid KV length of the request. A complete tail block is not auto-filled, and an already selected tail block is not counted again.
- When cuSqlenQOptional is non-null, it is [B+1], starts from 0, is non-decreasing, and has T as the last element. The request storage starting point is cuQ[b], and the Q capacity is the adjacent difference. When seqUsedQOptional is non-null, it is [B], and its values must be within the corresponding Q capacity.

  Q and KV independently select the length source: seqUsed takes priority, followed by the cu adjacent difference. When either the corresponding cu or seqUsed is non-null, any int64 value of max is ignored. Only when both are null is max used as the fixed-length valid length of each request, requiring `max≥0`.

  | cuX | seqUsedX | Valid length | maxX |
  | --- | --- | --- | --- |
  | provided | provided | `seqUsedX[b]`, must not exceed the cuX difference capacity | completely ignored |
  | provided | nullptr | `cuX[b+1]−cuX[b]` | completely ignored |
  | nullptr | provided | `seqUsedX[b]` | completely ignored |
  | nullptr | nullptr | `Q=min(maxQ,remaining Q rows)`, KV=maxKV | fixed-length slot width/length, must be non-negative |

  When Q has cu, it is located by prefix. When Q has only seqUsed, B is determined by its length, requiring `T%B=0`, `slot=T/B`. Request b starts from `b×slot`, and `seqUsedQ[b]≤slot`. When both Q length tensors are null, `slot=maxQ`, `B=ceil(T/slot)`. Request b starts from `b×slot`, valid Q=`min(slot,T-b×slot)`, and the last slot is allowed to be shorter than slot.

  When KV has only seqUsed, it is not limited by the Q slot. All provided length tensors must have the same B. The cu shape is [B+1], and seqUsed is [B].

  When all four tensors are null, a positive maxQ determines B through `ceil(T/maxQ)`, and the last short slot is also counted as one batch. When `maxQ=0`, `T=0` is required and it is processed as an empty batch. When a KV length tensor is present, a non-empty B can be determined, allowing `maxQ=0` and `T=0`. When `B=0`, `T=0` and the actual number of groups is 0. When extra output groups are explicitly provided, they are all filled as empty. Fixed-length KV requires `ceil(maxKV/Y)≤INT32_MAX`. `KV≥Q` is not required. The default `max=-1` is valid only when ignored.

- ACLNN determines G, L, and U according to the above rules. `G=0` empty output is supported. Empty output also validates attributes and shapes.
- The capacity is determined automatically by the formula and cannot be silently truncated. When `residual=0`, the union and count are the same under both mask types. The out-of-bounds tail tokens and padding masks are all 0. The bitmask uses the INT32 bit pattern. In this round, W8 uses only the lower 8 bits, and W32 is not exposed.
- aclnnUnionSparseGen defaults to a deterministic implementation.

## Deterministic Computation

Deterministic computation is supported by default.

## Examples

The sample code is as follows. For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <cstdio>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_union_sparse_gen.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)       \
  do {                                \
    printf(message, ##__VA_ARGS__);    \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                           ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
  CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return 1);
  return 0;
}

int main(int argc, char**) {
  // With no argument, locate by cu prefix. With any argument (for example, ./example fixed), run the fixed-slot call.
  const bool fixedSlots = argc > 1;
  // 1. Initialize device/stream.
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct inputs and outputs: H=1, Q=2, KV=128, K=1, Y=128, W=8, G=1, Lmax=1, U=1.
  std::vector<int64_t> sparseShape = {1, 2, 1};
  std::vector<int64_t> countShape = {1, 2};
  std::vector<int64_t> lengthShape = {2};
  std::vector<int64_t> usedShape = {1};
  std::vector<int64_t> unionShape = {1, 1, 1};
  std::vector<int64_t> unionCountShape = {1, 1};
  std::vector<int64_t> maskShape = {1, 1, 128};
  std::vector<int32_t> sparseHostData = {0, 0};
  std::vector<int32_t> countHostData = {1, 1};
  std::vector<int64_t> cuQHostData = {0, 2};
  std::vector<int64_t> cuKvHostData = {0, 128};
  std::vector<int32_t> seqQHostData = {2};
  std::vector<int32_t> seqKvHostData = {128};
  std::vector<int32_t> unionHostData(1, 0);
  std::vector<int32_t> unionCountHostData(1, 0);
  std::vector<int32_t> maskHostData(128, 0);

  void* sparseDeviceAddr = nullptr;
  void* countDeviceAddr = nullptr;
  void* cuQDeviceAddr = nullptr;
  void* cuKvDeviceAddr = nullptr;
  void* seqQDeviceAddr = nullptr;
  void* seqKvDeviceAddr = nullptr;
  void* unionDeviceAddr = nullptr;
  void* unionCountDeviceAddr = nullptr;
  void* maskDeviceAddr = nullptr;
  aclTensor* sparseBlockIdx = nullptr;
  aclTensor* sparseBlockCount = nullptr;
  aclTensor* cuSqlenQ = nullptr;
  aclTensor* cuSqlenKv = nullptr;
  aclTensor* seqUsedQ = nullptr;
  aclTensor* seqUsedKv = nullptr;
  aclTensor* unionSparseIdx = nullptr;
  aclTensor* unionSparseCount = nullptr;
  aclTensor* exactMask = nullptr;

  ret = CreateAclTensor(sparseHostData, sparseShape, &sparseDeviceAddr, ACL_INT32, &sparseBlockIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(countHostData, countShape, &countDeviceAddr, ACL_INT32, &sparseBlockCount);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuQHostData, lengthShape, &cuQDeviceAddr, ACL_INT64, &cuSqlenQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(cuKvHostData, lengthShape, &cuKvDeviceAddr, ACL_INT64, &cuSqlenKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(seqQHostData, usedShape, &seqQDeviceAddr, ACL_INT32, &seqUsedQ);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(seqKvHostData, usedShape, &seqKvDeviceAddr, ACL_INT32, &seqUsedKv);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(unionHostData, unionShape, &unionDeviceAddr, ACL_INT32, &unionSparseIdx);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(unionCountHostData, unionCountShape, &unionCountDeviceAddr,
                        ACL_INT32, &unionSparseCount);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = CreateAclTensor(maskHostData, maskShape, &maskDeviceAddr, ACL_INT32, &exactMask);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the two-phase API. maskType=1 indicates causal.
  // The fixed slot does not pass cuQ/cuKV, and uses seqUsedQ/seqUsedKv. The slot width is determined by T/B, and maxQSeqlen is ignored.
  // The valid Q/KV are the same in prefix mode and fixed-slot mode, and the three outputs are also the same.
  const int64_t shapeValues[] = {1, 128};
  auto* blockShape = aclCreateIntArray(shapeValues, 2);
  CHECK_RET(blockShape != nullptr, return 1);
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  ret = aclnnUnionSparseGenGetWorkspaceSize(
      sparseBlockIdx, sparseBlockCount, fixedSlots ? nullptr : cuSqlenQ,
      fixedSlots ? nullptr : cuSqlenKv, seqUsedQ, seqUsedKv,
      blockShape, 8, int64_t{1}, fixedSlots ? 2 : -1, -1, 4, true, 0, 1, 1,
      unionSparseIdx, unionSparseCount, exactMask, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
            LOG_PRINT("aclnnUnionSparseGenGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  }
  ret = aclnnUnionSparseGen(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnUnionSparseGen failed. ERROR: %d\n", ret); return ret);

  // 4. Synchronize the execution result and copy the output to Host.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  aclDestroyIntArray(blockShape);
  ret = aclrtMemcpy(unionHostData.data(), sizeof(int32_t), unionDeviceAddr,
                    sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = aclrtMemcpy(unionCountHostData.data(), sizeof(int32_t), unionCountDeviceAddr,
                    sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  ret = aclrtMemcpy(maskHostData.data(), maskHostData.size() * sizeof(int32_t), maskDeviceAddr,
                    maskHostData.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  LOG_PRINT("unionSparseIdx=[%d], unionSparseCount=[%d]\n", unionHostData[0], unionCountHostData[0]);
  LOG_PRINT("exactMask first=%d, last=%d\n", maskHostData.front(), maskHostData.back());
  // Expected output: unionSparseIdx=[0], unionSparseCount=[1], the first 127 items of exactMask are 3, and the last item is 2.

  bool correct = unionHostData[0] == 0 && unionCountHostData[0] == 1;
  for (size_t i = 0; i < maskHostData.size(); ++i) {
    correct = correct && maskHostData[i] == (i + 1 == maskHostData.size() ? 2 : 3);
  }

  // 5. Release resources.
  aclDestroyTensor(sparseBlockIdx);
  aclDestroyTensor(sparseBlockCount);
  aclDestroyTensor(cuSqlenQ);
  aclDestroyTensor(cuSqlenKv);
  aclDestroyTensor(seqUsedQ);
  aclDestroyTensor(seqUsedKv);
  aclDestroyTensor(unionSparseIdx);
  aclDestroyTensor(unionSparseCount);
  aclDestroyTensor(exactMask);
  aclrtFree(sparseDeviceAddr);
  aclrtFree(countDeviceAddr);
  aclrtFree(cuQDeviceAddr);
  aclrtFree(cuKvDeviceAddr);
  aclrtFree(seqQDeviceAddr);
  aclrtFree(seqKvDeviceAddr);
  aclrtFree(unionDeviceAddr);
  aclrtFree(unionCountDeviceAddr);
  aclrtFree(maskDeviceAddr);
  if (workspaceAddr != nullptr) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return correct ? 0 : 1;
}
```
