# aclnnInplaceCrossEntropySumExpAndIndexLogit

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:05:59.683Z pushedAt=2026-11-25T07:56:35.391Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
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

- **Description**: This operator is a fused operator (in-place update version) for the local CrossEntropy computation segment in the vocab parallelism (Tensor Parallelism) scenario. For the TP rank local logits sharded along the vocab dimension, after `all_reduce(MAX)` and before `all_reduce(SUM)` of `predictedLogits` / `sumExpLogits`, it completes logits shift (subtract the global maximum value), target out-of-bounds mask determination, local target offset computation, gather of the logit corresponding to the target, and `exp` and local sum along the vocab dimension in one pass. The difference from [aclnnCrossEntropySumExpAndIndexLogit](../../cross_entropy_sum_exp_and_index_logit/docs/aclnnCrossEntropySumExpAndIndexLogit.md) is that `exp_logits` is no longer returned as an independent output, but overwrites the input parameter `vocabParallelLogits` in place, reducing the intermediate tensor materialization overhead. It targets the training scenario of ultra-large vocabulary large models.

- **Formula**:

  Let `vocabParallelLogits` be the local vocab shard of the current rank, `globalLogitsMax` be the global maximum logit, and `[vocabStartIndex, vocabEndIndex)` be the vocab shard range. For each token `i` and each local vocab position `j`:

  **1. target mask:**

  $
  targetMask[i] = \begin{cases} 1, & target[i] < vocabStartIndex \text{ or } target[i] \geq vocabEndIndex \\ 0, & \text{otherwise} \end{cases}
  $

  **2. Local target offset:**

  $$
  targetOffset[i] = \begin{cases} 0, & targetMask[i] = 1 \\ target[i] - vocabStartIndex, & targetMask[i] = 0 \end{cases}
  $$

  **3. predicted logit gather (logits shifting):**

  $$
  predictedLogits[i] = \begin{cases} 0, & targetMask[i] = 1 \\ vocabParallelLogits[i, targetOffset[i]] - globalLogitsMax[i], & targetMask[i] = 0 \end{cases}
  $$

  **4. exp computation (in-place write-back to vocabParallelLogits):**

  $$
  vocabParallelLogits[i, j] \leftarrow \exp\big(vocabParallelLogits[i, j] - globalLogitsMax[i]\big)
  $$

  **5. Local sum:**

  $$
  sumExpLogits[i] = \sum_{j=0}^{V\_local-1} vocabParallelLogits[i, j]
  $$

- **Special handling**: Intermediate computation uses FLOAT (the `BFLOAT16` input is automatically converted to higher precision). The exp operand has the global maximum subtracted to suppress overflow, and underflow naturally returns 0 as FLOAT. This operator does not involve division, so divide-by-zero protection is not required. The accumulation of `sumExpLogits` along the V_local dimension is completed within a single core (no cross-core reduction and no AtomicAdd). The accumulation order is fixed. Multiple calls with the same input return the same result. The operator defaults to a deterministic implementation.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize` API to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then call the `aclnnInplaceCrossEntropySumExpAndIndexLogit` API to execute the computation.

```cpp
aclnnStatus aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
  aclTensor       *vocabParallelLogits,
  const aclTensor *target,
  const aclTensor *globalLogitsMax,
  int64_t          vocabStartIndex,
  int64_t          vocabEndIndex,
  const aclTensor *predictedLogitsOut,
  const aclTensor *sumExpLogitsOut,
  const aclTensor *targetOffsetOut,
  const aclTensor *targetMaskOut,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnInplaceCrossEntropySumExpAndIndexLogit(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1200px"><colgroup>
  <col style="width: 160px">
  <col style="width: 100px">
  <col style="width: 260px">
  <col style="width: 260px">
  <col style="width: 140px">
  <col style="width: 80px">
  <col style="width: 280px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>vocabParallelLogits (aclTensor*)</td>
      <td>Input/Output</td>
      <td>The local vocab shard logits of the current TP rank, that is, vocabParallelLogits in the formula. After the call, this tensor is overwritten in place by the exp result.</td>
      <td>Does not support empty tensors. Values do not support ±inf and nan.</td>
      <td>FLOAT, BFLOAT16</td>
      <td>ND</td>
      <td><ul><li>Only supports 2D [N, V_local] or 3D [S, B, V_local].</li><li>shape[:-1] must be exactly consistent with target.shape.</li><li>The last dimension V_local range: [16, 200k]; for BFLOAT16 it must be a multiple of 16, and for FLOAT it must be a multiple of 8.</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>target (aclTensor*)</td>
      <td>Input</td>
      <td>Global vocab index, corresponding to target in the formula.</td>
      <td>Empty tensors are not supported. The values must be non-negative integers (the operator does not validate target values; negative values are treated as out of range, with targetMaskOut set to 1).</td>
      <td>INT32</td>
      <td>ND</td>
      <td><ul><li>shape is exactly consistent with vocabParallelLogits.shape[:-1].</li><li>After flattening, N = prod(shape) range: [1, 32k].</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalLogitsMax (aclTensor*)</td>
      <td>Input</td>
      <td>The global maximum logit obtained after all_reduce(MAX), that is, globalLogitsMax in the formula.</td>
      <td>Does not support empty tensors. The data type must be consistent with vocabParallelLogits. The value must satisfy globalLogitsMax[i] >= max_j(vocabParallelLogits[i, j]).</td>
      <td>Same as vocabParallelLogits</td>
      <td>ND</td>
      <td>shape is exactly consistent with target.</td>
      <td>√</td>
    </tr>
    <tr>
      <td>vocabStartIndex (int64_t)</td>
      <td>Input</td>
      <td>The starting index (global) of the current rank vocab shard, that is, vocabStartIndex in the formula.</td>
      <td>Must satisfy vocabEndIndex > vocabStartIndex, and vocabStartIndex is greater than or equal to 0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>vocabEndIndex (int64_t)</td>
      <td>Input</td>
      <td>The ending index (global) of the current rank vocab shard, that is, vocabEndIndex in the formula.</td>
      <td>Must satisfy vocabEndIndex - vocabStartIndex == vocabParallelLogits.size(-1).</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>predictedLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>The result of the logit corresponding to the target minus globalLogitsMax, that is, predictedLogits in the formula.</td>
      <td>shape is the same as target; the corresponding position is 0 when the target is not in the current rank shard.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>Same as target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sumExpLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>The local sum of exp(logits - globalLogitsMax) along the last dimension, that is, sumExpLogits in the formula.</td>
      <td>shape is the same as target.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>Same as target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>targetOffsetOut (aclTensor*)</td>
      <td>Output</td>
      <td>target - vocabStartIndex, that is, targetOffset in the formula.</td>
      <td>shape is the same as target; set to 0 when the target is not in the current rank shard.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>Same as target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>targetMaskOut (aclTensor*)</td>
      <td>Output</td>
      <td>The vocab out-of-bounds mask, where 1 indicates that the target is not in the current rank shard and 0 indicates that it is in the shard, that is, targetMask in the formula.</td>
      <td>shape is the same as target.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>Same as target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 970px"><colgroup>
  <col style="width: 263px">
  <col style="width: 88px">
  <col style="width: 619px">
  </colgroup>
  <thead>
  <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
  </tr></thead>
  <tbody>
  <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>vocabParallelLogits, target, globalLogitsMax, predictedLogitsOut, sumExpLogitsOut, targetOffsetOut, and targetMaskOut are null pointers.</td>
  </tr>
  <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>The data type of vocabParallelLogits or globalLogitsMax is not in the supported range (FLOAT / BFLOAT16), or the two data types are inconsistent; the data type of target is not INT32.</td>
  </tr>
  <tr>
      <td>predictedLogitsOut, sumExpLogitsOut, targetOffsetOut, or targetMaskOut is a non-contiguous tensor.</td>
  </tr>
  <tr>
      <td rowspan="11">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="11">561002</td>
      <td>The dimension of vocabParallelLogits is not 2 or 3.</td>
  </tr>
  <tr>
      <td>vocabParallelLogits.shape[:-1] is inconsistent with target.shape.</td>
  </tr>
  <tr>
      <td>globalLogitsMax.shape is inconsistent with target.shape.</td>
  </tr>
  <tr>
      <td>vocabStartIndex is less than 0, or vocabEndIndex &lt;= vocabStartIndex.</td>
  </tr>
  <tr>
      <td>vocabEndIndex - vocabStartIndex != vocabParallelLogits.size(-1).</td>
  </tr>
  <tr>
      <td>V_local does not meet the alignment constraint (not a multiple of 16 for BFLOAT16 or not a multiple of 8 for FLOAT).</td>
  </tr>
  <tr>
      <td>N is not in the range [1, 32k] or V_local is not in the range [16, 200k].</td>
  </tr>
  <tr>
      <td>vocabParallelLogits, target, or globalLogitsMax is an empty Tensor (any dimension is 0).</td>
  </tr>
  <tr>
      <td>The stride of the last dimension of a non-contiguous vocabParallelLogits is not 1, or the S/B dimensions are non-contiguous for 3D input (stride[0] != B * stride[1]).</td>
  </tr>
  <tr>
      <td>The row stride of a non-contiguous vocabParallelLogits does not meet the dtype alignment constraint (a multiple of 16 for BFLOAT16 or a multiple of 8 for FLOAT), or the row stride is less than V_local.</td>
  </tr>
  <tr>
      <td>Inconsistent output shape: the shape of predictedLogitsOut, sumExpLogitsOut, targetOffsetOut, or targetMaskOut is inconsistent with target.shape.</td>
  </tr>
  </tbody>
  </table>

## aclnnInplaceCrossEntropySumExpAndIndexLogit

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 953px"><colgroup>
  <col style="width: 173px">
  <col style="width: 112px">
  <col style="width: 668px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>The workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- **Deterministic computation**:
  aclnnInplaceCrossEntropySumExpAndIndexLogit defaults to a deterministic implementation.

- **Batch Consistency Instruction**:
  aclnnInplaceCrossEntropySumExpAndIndexLogit defaults to a Batch consistency implementation.

- **In-place semantics**:
  - `vocabParallelLogits` is both input and output, and is overwritten in place by exp(vocabParallelLogits - globalLogitsMax) after the call.
  - The operator returns 4 outputs (predictedLogitsOut, sumExpLogitsOut, targetOffsetOut, targetMaskOut), excluding exp_logits.
  - exp_logits is obtained through `vocabParallelLogits` after the call, and the dtype follows the input.

- **Input shape restrictions**:
    - vocabParallelLogits supports only 2D [N, V_local] or 3D [S, B, V_local].
    - vocabParallelLogits.shape[:-1] must be exactly the same as target.shape.
    - globalLogitsMax.shape must be exactly the same as target.shape.
    - V_local alignment constraint: V_local must be a multiple of 16 for BFLOAT16 input and a multiple of 8 for FLOAT input (to ensure 32-byte UB alignment).
    - N (prod(target.shape)) range: [1, 32k].
    - V_local range: [16, 200k].

- **Non-contiguous input and output**:
    - vocabParallelLogits supports non-contiguous input, and exp_logits supports non-contiguous output.
    - predictedLogitsOut, sumExpLogitsOut, targetOffsetOut, and targetMaskOut must be contiguous tensors; otherwise ACLNN_ERR_PARAM_INVALID (161002) is returned.
    - The stride of the last dimension of a non-contiguous vocabParallelLogits must be 1.
    - For 3D input, the S/B dimensions must be contiguous, that is, stride[0] == B * stride[1].
    - The row stride of a non-contiguous vocabParallelLogits (stride[0] for 2D, stride[1] for 3D) must be >= V_local. Overlapping as_strided views between rows are prohibited.

## Examples

The sample code is as follows, for reference only. For specific compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

In the example, N=4 and V_local=16. `vocabStartIndex` is 0, and `vocabEndIndex` is set to `V_local` (that is, 16), so the vocab shard range is [0, 16). All `target` values fall within this range; therefore, the output `targetMaskOut` is all 0s. `globalLogitsMax` is set to the maximum of the local logits of each token, that is, {1.5, 2.5, 3.5, 4.5}, which satisfies the constraint globalLogitsMax[i] >= max_j(vocabParallelLogits[i, j]).

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_inplace_cross_entropy_sum_exp_and_index_logit.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
        *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }
}

void PrintOutIntResult(std::vector<int64_t>& shape, void** deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<int32_t> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
        *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // Boilerplate, resource initialization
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
    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
        strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. Boilerplate, device/stream initialization, see acl API
    int32_t deviceId = 1;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct input and output according to the API definition
    // The example uses a 2D shape: N=4, V_local=16 (for FLOAT, V_local must be a multiple of 8)
    int64_t N = 4;
    int64_t vLocal = 16;
    int64_t vocabStart = 0;
    int64_t vocabEnd = vLocal;

    std::vector<int64_t> logitsShape = {N, vLocal};
    std::vector<int64_t> targetShape = {N};

    void* logitsDeviceAddr = nullptr;
    void* targetDeviceAddr = nullptr;
    void* maxDeviceAddr = nullptr;
    void* predictedDeviceAddr = nullptr;
    void* sumExpDeviceAddr = nullptr;
    void* offsetDeviceAddr = nullptr;
    void* maskDeviceAddr = nullptr;

    aclTensor* logitsTensor = nullptr;
    aclTensor* targetTensor = nullptr;
    aclTensor* maxTensor = nullptr;
    aclTensor* predictedTensor = nullptr;
    aclTensor* sumExpTensor = nullptr;
    aclTensor* offsetTensor = nullptr;
    aclTensor* maskTensor = nullptr;

    // Construct sample input data
    std::vector<float> logitsHostData(N * vLocal, 0);
    for (int64_t i = 0; i < N; i++) {
        for (int64_t j = 0; j < vLocal; j++) {
            logitsHostData[i * vLocal + j] = static_cast<float>(i) * 1.0f + static_cast<float>(j) * 0.1f;
        }
    }
    std::vector<int32_t> targetHostData = {2, 5, 10, 15};
    std::vector<float> maxHostData = {1.5f, 2.5f, 3.5f, 4.5f};
    std::vector<float> predictedHostData(N, 0);
    std::vector<float> sumExpHostData(N, 0);
    std::vector<int32_t> offsetHostData(N, 0);
    std::vector<int32_t> maskHostData(N, 0);

    ret = CreateAclTensor(logitsHostData, logitsShape, &logitsDeviceAddr,
        aclDataType::ACL_FLOAT, &logitsTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr,
        aclDataType::ACL_INT32, &targetTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maxHostData, targetShape, &maxDeviceAddr,
        aclDataType::ACL_FLOAT, &maxTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(predictedHostData, targetShape, &predictedDeviceAddr,
        aclDataType::ACL_FLOAT, &predictedTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumExpHostData, targetShape, &sumExpDeviceAddr,
        aclDataType::ACL_FLOAT, &sumExpTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsetHostData, targetShape, &offsetDeviceAddr,
        aclDataType::ACL_INT32, &offsetTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maskHostData, targetShape, &maskDeviceAddr,
        aclDataType::ACL_INT32, &maskTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // Call the first-phase API
    // In-place version: vocabParallelLogits is both input and output (exp_logits written back in place), returns 4 outputs
    ret = aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
        logitsTensor,
        targetTensor,
        maxTensor,
        vocabStart,
        vocabEnd,
        predictedTensor,
        sumExpTensor,
        offsetTensor,
        maskTensor,
        &workspaceSize,
        &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret);

    // Allocate device memory according to the workspaceSize computed by the first-phase API
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Call the second-phase API
    ret = aclnnInplaceCrossEntropySumExpAndIndexLogit(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnInplaceCrossEntropySumExpAndIndexLogit failed. ERROR: %d\n", ret);
        return ret);

    // 4. Boilerplate, synchronize and wait for the task to complete
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output values
    // The inplace version returns 4 outputs (predicted, sum_exp, offset, mask)
    // exp_logits = logitsTensor after the call (in-place carrier)
    LOG_PRINT("predictedLogits:\n");
    PrintOutResult(targetShape, &predictedDeviceAddr);
    LOG_PRINT("sumExpLogits:\n");
    PrintOutResult(targetShape, &sumExpDeviceAddr);
    LOG_PRINT("expLogits (in-place carrier = logits after call):\n");
    PrintOutResult(logitsShape, &logitsDeviceAddr);
    LOG_PRINT("targetOffset:\n");
    PrintOutIntResult(targetShape, &offsetDeviceAddr);
    LOG_PRINT("targetMask:\n");
    PrintOutIntResult(targetShape, &maskDeviceAddr);

    // 6. Release aclTensor
    aclDestroyTensor(logitsTensor);
    aclDestroyTensor(targetTensor);
    aclDestroyTensor(maxTensor);
    aclDestroyTensor(predictedTensor);
    aclDestroyTensor(sumExpTensor);
    aclDestroyTensor(offsetTensor);
    aclDestroyTensor(maskTensor);

    // 7. Release device resources
    aclrtFree(logitsDeviceAddr);
    aclrtFree(targetDeviceAddr);
    aclrtFree(maxDeviceAddr);
    aclrtFree(predictedDeviceAddr);
    aclrtFree(sumExpDeviceAddr);
    aclrtFree(offsetDeviceAddr);
    aclrtFree(maskDeviceAddr);

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
