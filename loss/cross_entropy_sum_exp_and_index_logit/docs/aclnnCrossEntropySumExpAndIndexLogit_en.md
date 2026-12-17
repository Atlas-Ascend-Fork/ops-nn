# aclnnCrossEntropySumExpAndIndexLogit

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:05:43.990Z pushedAt=2026-11-25T07:56:35.384Z nl=2 -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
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

- **Description**: This operator is a fused operator for the local computation segment of CrossEntropy in the vocab parallelism (Tensor Parallelism) use case. For the local logits of a TP rank after vocab-dimension sharding, it completes, in one pass, the logit shift (subtract the global maximum value), target out-of-bounds mask determination, local target offset computation, gather of the logit corresponding to the target, and the local summation of `exp` along the vocab dimension. This happens after `all_reduce(MAX)` and before the `all_reduce(SUM)` of `predictedLogits` / `sumExpLogits`. It reduces the overhead of launching small operators, GM read/write, and intermediate tensor materialization. It targets large-model training with very large vocabularies.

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

  **4. Exponential computation:**

  $$
  expLogits[i, j] = \exp\big(vocabParallelLogits[i, j] - globalLogitsMax[i]\big)
  $$

  **5. Local sum:**

  $$
  sumExpLogits[i] = \sum_{j=0}^{V\_local-1} expLogits[i, j]
  $$

- **Special handling**: Intermediate computation uses FLOAT (the `BFLOAT16` input is automatically converted to higher precision). The exp operand has the global maximum subtracted to suppress overflow, and underflow naturally returns 0 as FLOAT. This operator does not involve division, so divide-by-zero protection is not required. The accumulation of `sumExpLogits` along the V_local dimension is completed within a single core (no cross-core reduction and no AtomicAdd). The accumulation order is fixed. Multiple calls with the same input return the same result. The operator defaults to a deterministic implementation.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call `aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize` to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then call `aclnnCrossEntropySumExpAndIndexLogit` to execute the computation.

```cpp
aclnnStatus aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
  const aclTensor *vocabParallelLogits,
  const aclTensor *target,
  const aclTensor *globalLogitsMax,
  int64_t          vocabStartIndex,
  int64_t          vocabEndIndex,
  const aclTensor *predictedLogitsOut,
  const aclTensor *sumExpLogitsOut,
  const aclTensor *expLogitsOut,
  const aclTensor *targetOffsetOut,
  const aclTensor *targetMaskOut,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnCrossEntropySumExpAndIndexLogit(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize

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
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>vocabParallelLogits (aclTensor*)</td>
      <td>Input</td>
      <td>The local vocab shard logits of the current TP rank, that is, vocabParallelLogits in the formula.</td>
      <td>Empty tensor not supported. Values of ±inf and nan are not supported.</td>
      <td>FLOAT, BFLOAT16</td>
      <td>ND</td>
      <td><ul><li>Only 2D [N, V_local] or 3D [S, B, V_local] is supported.</li><li>shape[:-1] must be exactly consistent with target.shape.</li><li>The last dimension V_local range: [16, 200k]. For BFLOAT16, it must be a multiple of 16. For FLOAT, it must be a multiple of 8.</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>target (aclTensor*)</td>
      <td>Input</td>
      <td>Global vocab index, corresponding to target in the formula.</td>
      <td>Does not support empty Tensor. The value must be a non-negative integer (the operator does not check target values; a negative value is treated as out of range, and targetMaskOut is set to 1).</td>
      <td>INT32</td>
      <td>ND</td>
      <td><ul><li>The shape is exactly consistent with vocabParallelLogits.shape[:-1].</li><li>After flattening, N = prod(shape) range: [1, 32k].</li></ul></td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalLogitsMax (aclTensor*)</td>
      <td>Input</td>
      <td>The global maximum logit obtained after all_reduce(MAX), that is, globalLogitsMax in the formula.</td>
      <td>Empty tensor not supported. The data type must be consistent with vocabParallelLogits. The value must satisfy globalLogitsMax[i] >= max_j(vocabParallelLogits[i, j]) (that is, greater than or equal to all logits of the same token in this rank).</td>
      <td>Same as vocabParallelLogits</td>
      <td>ND</td>
      <td>The shape is exactly consistent with target.</td>
      <td>√</td>
    </tr>
    <tr>
      <td>vocabStartIndex (int64_t)</td>
      <td>Input</td>
      <td>The start index (global) of the vocab shard of the current rank, that is, vocabStartIndex in the formula.</td>
      <td>Must satisfy vocabEndIndex > vocabStartIndex, and vocabStartIndex must be greater than or equal to 0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>vocabEndIndex (int64_t)</td>
      <td>Input</td>
      <td>The end index (global) of the vocab shard of the current rank, that is, vocabEndIndex in the formula.</td>
      <td>Must satisfy vocabEndIndex - vocabStartIndex == vocabParallelLogits.size(-1).</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>predictedLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>The result of subtracting global_max from the logit corresponding to the target, that is, predictedLogits in the formula.</td>
      <td>The shape is the same as target. The corresponding position is 0 when the target is not in the current rank shard.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>Same as target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>sumExpLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>The local summation of exp(logits - global_max) along the last dimension, that is, sumExpLogits in the formula.</td>
      <td>The shape is the same as target.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>Same as target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>expLogitsOut (aclTensor*)</td>
      <td>Output</td>
      <td>exp(vocabParallelLogits - globalLogitsMax), that is, expLogits in the formula.</td>
      <td>The shape is the same as vocabParallelLogits.</td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>Same as vocabParallelLogits.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>targetOffsetOut (aclTensor*)</td>
      <td>Output</td>
      <td>target - vocabStartIndex, that is, targetOffset in the formula.</td>
      <td>The shape is the same as target. It is set to 0 when the target is not in the current rank shard.</td>
      <td>INT32</td>
      <td>ND</td>
      <td>Same as target.shape</td>
      <td>-</td>
    </tr>
    <tr>
      <td>targetMaskOut (aclTensor*)</td>
      <td>Output</td>
      <td>The vocab out-of-bounds mask. 1 indicates that the target is not in the current rank shard, and 0 indicates that it is in the shard. This is targetMask in the formula.</td>
      <td>The shape is the same as target.</td>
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
      <td>Returns the op executor, which contains the operator computation flow.</td>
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
      <td>vocabParallelLogits, target, globalLogitsMax, predictedLogitsOut, sumExpLogitsOut, expLogitsOut, targetOffsetOut, or targetMaskOut is a null pointer.</td>
  </tr>
  <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of vocabParallelLogits or globalLogitsMax is not in the supported range (FLOAT / BFLOAT16), or the two data types are inconsistent; the data type of target is not INT32; the data type of predictedLogitsOut, sumExpLogitsOut, or expLogitsOut is not FLOAT, or the data type of targetOffsetOut or targetMaskOut is not INT32.</td>
  </tr>
  <tr>
      <td rowspan="9">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="9">561002</td>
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
      <td>V_local does not meet the alignment constraint (not a multiple of 16 for BFLOAT16 or a multiple of 8 for FLOAT).</td>
  </tr>
  <tr>
      <td>N is not in the range [1, 32k] or V_local is not in the range [16, 200k].</td>
  </tr>
  <tr>
      <td>vocabParallelLogits, target, or globalLogitsMax is an empty Tensor (any dimension is 0).</td>
  </tr>
  <tr>
      <td>Output shape mismatch: the shape of predictedLogitsOut, sumExpLogitsOut, targetOffsetOut, or targetMaskOut is inconsistent with target.shape, or the shape of expLogitsOut is inconsistent with vocabParallelLogits.shape.</td>
  </tr>
  </tbody>
  </table>

## aclnnCrossEntropySumExpAndIndexLogit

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
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- **Deterministic computation**:
  aclnnCrossEntropySumExpAndIndexLogit defaults to a deterministic implementation.

- **Batch Consistency Instruction**:
  aclnnCrossEntropySumExpAndIndexLogit defaults to a batch consistency implementation.

- **Input shape restrictions**:
    - vocabParallelLogits supports only 2D [N, V_local] or 3D [S, B, V_local].
    - vocabParallelLogits.shape[:-1] must be exactly the same as target.shape.
    - globalLogitsMax.shape must be exactly the same as target.shape.
    - V_local alignment constraint: V_local must be a multiple of 16 for BFLOAT16 input and a multiple of 8 for FLOAT input (to ensure 32-byte UB alignment).
    - N (prod(target.shape)) range: [1, 32k].
    - V_local range: [16, 200k].

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

In the example, N=4 and V_local=16. `vocabStartIndex` is 0, and `vocabEndIndex` is set to `V_local` (that is, 16), so the vocab shard range is [0, 16). All `target` values fall within this range; therefore, the output `targetMaskOut` is all 0s. `globalLogitsMax` is set to the maximum of the local logits of each token, that is, {1.5, 2.5, 3.5, 4.5}, which satisfies the constraint globalLogitsMax[i] >= max_j(vocabParallelLogits[i, j]).

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_cross_entropy_sum_exp_and_index_logit.h"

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
    // Boilerplate. Initialize resources.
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
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType,
        strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. Boilerplate. Initialize device/stream. See the acl API.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct inputs and outputs according to the API definition.
    // The example uses a 2D shape: N=4, V_local=16 (for FLOAT, V_local must be a multiple of 8).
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
    void* expLogitsDeviceAddr = nullptr;
    void* offsetDeviceAddr = nullptr;
    void* maskDeviceAddr = nullptr;

    aclTensor* logitsTensor = nullptr;
    aclTensor* targetTensor = nullptr;
    aclTensor* maxTensor = nullptr;
    aclTensor* predictedTensor = nullptr;
    aclTensor* sumExpTensor = nullptr;
    aclTensor* expLogitsTensor = nullptr;
    aclTensor* offsetTensor = nullptr;
    aclTensor* maskTensor = nullptr;

    // Construct sample input data.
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
    std::vector<float> expLogitsHostData(N * vLocal, 0);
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
    ret = CreateAclTensor(expLogitsHostData, logitsShape, &expLogitsDeviceAddr,
        aclDataType::ACL_FLOAT, &expLogitsTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(offsetHostData, targetShape, &offsetDeviceAddr,
        aclDataType::ACL_INT32, &offsetTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maskHostData, targetShape, &maskDeviceAddr,
        aclDataType::ACL_INT32, &maskTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // Call the first-phase API.
    ret = aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize(
        logitsTensor,
        targetTensor,
        maxTensor,
        vocabStart,
        vocabEnd,
        predictedTensor,
        sumExpTensor,
        expLogitsTensor,
        offsetTensor,
        maskTensor,
        &workspaceSize,
        &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnCrossEntropySumExpAndIndexLogitGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret);

    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Call the second-phase API.
    ret = aclnnCrossEntropySumExpAndIndexLogit(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnCrossEntropySumExpAndIndexLogit failed. ERROR: %d\n", ret); return ret);

    // 4. Boilerplate. Synchronously wait for the task to end.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output values.
    LOG_PRINT("predictedLogits:\n");
    PrintOutResult(targetShape, &predictedDeviceAddr);
    LOG_PRINT("sumExpLogits:\n");
    PrintOutResult(targetShape, &sumExpDeviceAddr);
    LOG_PRINT("expLogits:\n");
    PrintOutResult(logitsShape, &expLogitsDeviceAddr);
    LOG_PRINT("targetOffset:\n");
    PrintOutIntResult(targetShape, &offsetDeviceAddr);
    LOG_PRINT("targetMask:\n");
    PrintOutIntResult(targetShape, &maskDeviceAddr);

    // 6. Release aclTensor.
    aclDestroyTensor(logitsTensor);
    aclDestroyTensor(targetTensor);
    aclDestroyTensor(maxTensor);
    aclDestroyTensor(predictedTensor);
    aclDestroyTensor(sumExpTensor);
    aclDestroyTensor(expLogitsTensor);
    aclDestroyTensor(offsetTensor);
    aclDestroyTensor(maskTensor);

    // 7. Release device resources.
    aclrtFree(logitsDeviceAddr);
    aclrtFree(targetDeviceAddr);
    aclrtFree(maxDeviceAddr);
    aclrtFree(predictedDeviceAddr);
    aclrtFree(sumExpDeviceAddr);
    aclrtFree(expLogitsDeviceAddr);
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
