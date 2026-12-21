# aclnnChunkLoss

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:04:41.228Z pushedAt=2026-11-25T07:56:35.377Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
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

- Description: Fuses the language model head linear transformation with sparse cross-entropy, and returns the gradient with respect to the hidden states. The inputs are a chunk of hidden states `hidden`, vocabulary weights `weight`, and labels `labels`. The calculation is performed in a streaming manner on the Device side along the vocabulary dimension, without materializing the full logits. The outputs include the scalar `loss`, the online states `maxOut`/`sumOut`, and the gradient `dH` with respect to `hidden`. This API does not calculate the gradient of `weight`. The caller splits the input into chunks of `(M, H)` and calls the API phase by phase. Each phase uses the same `alpha`, and the `loss` values are then added together. The result is consistent with a single calculation over the whole input. This API does not accept chunkSize.
- Formula:

  `hidden` is $X$, with shape $[M, H]$. `labels` is $y$, with shape $[M]$. `weight` is $W$, with shape $[V, H]$.

  $$
  Z = X W^{\mathsf T}
  $$

  The negative log-likelihood of the $i$-th token is:

  $$
  \mathrm{nll}_i =
  \begin{cases}
  0 & y_i = \mathrm{ignoreIndex} \\
  \mathrm{logsumexp}(Z_i) - Z_{i, y_i} & 0 \le y_i < V
  \end{cases}
  $$

  $$
  loss = \alpha \sum_{i=0}^{M-1} \mathrm{nll}_i
  $$

  $$
  \mathrm{dZ}_i =
  \begin{cases}
  0 & y_i = \mathrm{ignoreIndex} \\
  \alpha\left(\mathrm{softmax}(Z_i) - e_{y_i}\right) & 0 \le y_i < V
  \end{cases}
  $$

  $$
  \mathrm{dH} = \mathrm{dZ}\, W
  $$

  Where:

  - $M$ is the number of tokens, equal to dimension 0 of `hidden` and the length of `labels`.
  - $H$ is the last dimension of `hidden` and `weight`.
  - $V$ is dimension 0 of `weight`, that is, the vocabulary size.
  - $e_{y_i}$ is a one-hot vector of length $V$: only the $y_i$-th position is 1, and the rest are 0.
  - $\alpha$ is the input parameter `alpha`. On the Device side, it is multiplied with loss/`dZ` in FLOAT32 for normalization. `alpha` must be finite and greater than 0, and must remain a finite number greater than 0 after conversion to FLOAT32.
  - $Z$, $\mathrm{logsumexp}$, $\mathrm{softmax}$, and `loss` are accumulated in FLOAT32 on the Device side.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call `aclnnChunkLossGetWorkspaceSize` to obtain the workspace size required for the calculation and the executor that includes the operator calculation process, and then call `aclnnChunkLoss` to execute the calculation.

```cpp
aclnnStatus aclnnChunkLossGetWorkspaceSize(
    const aclTensor *hidden,
    const aclTensor *weight,
    const aclTensor *labels,
    double           alpha,
    int64_t          ignoreIndex,
    aclTensor       *loss,
    aclTensor       *maxOut,
    aclTensor       *sumOut,
    aclTensor       *dH,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnChunkLoss(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnChunkLossGetWorkspaceSize

- **Parameters**

  <table style="table-layout: fixed; width: 1500px">
  <colgroup>
  <col style="width: 200px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 340px">
  <col style="width: 180px">
  <col style="width: 100px">
  <col style="width: 140px">
  <col style="width: 140px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>hidden (const aclTensor*)</td>
      <td>Input</td>
      <td>Hidden states of one chunk, corresponding to X in the formula.</td>
      <td>
      <ul>
      <li>Does not support an empty tensor.</li>
      <li>The data type remains consistent with weight.</li>
      <li>The shape is [M, H], where M and H are all greater than or equal to 1.</li>
      </ul>
      </td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>[M, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight (const aclTensor*)</td>
      <td>Input</td>
      <td>Language model head weights, corresponding to W in the formula. Stored row by row, where row v corresponds to the v-th vocabulary item.</td>
      <td>
      <ul>
      <li>Does not support an empty tensor.</li>
      <li>The data type remains consistent with hidden.</li>
      <li>The last dimension must be equal to the last dimension of hidden.</li>
      <li>Does not include bias.</li>
      </ul>
      </td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>[V, H]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>labels (const aclTensor*)</td>
      <td>Input</td>
      <td>Target tokens aligned with hidden, corresponding to y in the formula.</td>
      <td>
      <ul>
      <li>Does not support an empty tensor.</li>
      <li>The length is equal to dimension 0 M of hidden.</li>
      <li>Elements equal to ignoreIndex are not counted in loss, and the corresponding dH behavior is 0.</li>
      <li>The value range of the remaining elements must be [0, V).</li>
      </ul>
      </td>
      <td>INT64</td>
      <td>ND</td>
      <td>[M]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alpha (double)</td>
      <td>Input</td>
      <td>Normalization multiplier of loss, corresponding to alpha in the formula.</td>
      <td>Must be a finite number greater than 0, and must remain a finite number greater than 0 after conversion to FLOAT32. As a normalization multiplier: for mean reduction, it is usually the reciprocal of the number of valid tokens; for sum reduction, it is 1.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>ignoreIndex (int64_t)</td>
      <td>Input</td>
      <td>The value in labels to be ignored, corresponding to ignoreIndex in the formula.</td>
      <td>Labels equal to this value do not produce loss. The caller must pass it in explicitly (commonly -100).</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>loss (aclTensor*)</td>
      <td>Output</td>
      <td>The scalar loss of this chunk, corresponding to loss in the formula.</td>
      <td>
      <ul>
      <li>Does not support an empty tensor.</li>
      <li>The data type is fixed to FLOAT32.</li>
      <li>The shape is a 0-dimensional scalar.</li>
      </ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>Scalar</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxOut (aclTensor*)</td>
      <td>Output</td>
      <td>The maximum value of logits in each row, corresponding to max in the formula.</td>
      <td>
      <ul>
      <li>Does not support an empty tensor.</li>
      <li>The length is equal to dimension 0 M of hidden.</li>
      </ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>[M]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>sumOut (aclTensor*)</td>
      <td>Output</td>
      <td>The result of summing exp(Z - max) in each row, corresponding to sum in the formula.</td>
      <td>
      <ul>
      <li>Does not support an empty tensor.</li>
      <li>The length is equal to dimension 0 M of hidden.</li>
      </ul>
      </td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>[M]</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dH (aclTensor*)</td>
      <td>Output</td>
      <td>The gradient of loss with respect to hidden, corresponding to dH in the formula.</td>
      <td>
      <ul>
      <li>Does not support an empty tensor.</li>
      <li>The dtype remains consistent with hidden.</li>
      <li>The shape is [M, H]; the gradient of the ignore rows is 0.</li>
      </ul>
      </td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>[M, H]</td>
      <td>√</td>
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
      <td>Returns the op executor, which includes the operator calculation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 300px">
  <col style="width: 150px">
  <col style="width: 550px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in hidden, weight, labels, loss, maxOut, sumOut, dH, workspaceSize, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>The data type of hidden, weight, labels, loss, maxOut, sumOut, or dH is not in the supported range, or they do not match each other.</td>
    </tr>
    <tr>
      <td>At least one of the tensors hidden, weight, labels, loss, maxOut, sumOut, or dH has neither ND storage format nor ND view format.</td>
    </tr>
    <tr>
      <td>The dimension of hidden, weight, labels, loss, maxOut, sumOut, or dH is not in the supported range.</td>
    </tr>
    <tr>
      <td>The shape of hidden, weight, labels, maxOut, sumOut, or dH does not satisfy the constraints.</td>
    </tr>
    <tr>
      <td>alpha is not a finite number or is less than or equal to 0, or after conversion to FLOAT32, alpha is not a finite number or is less than or equal to 0.</td>
    </tr>
  </tbody>
  </table>

## aclnnChunkLoss

- **Parameters**

  <table style="table-layout: fixed; width: 1000px">
  <colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 700px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>The workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnChunkLossGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator calculation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Only a rank-0 tensor `[]` is accepted for `loss`.
- The shapes of `hidden`, `weight`, and `labels` satisfy: `hidden` is $[M, H]$, `weight` is $[V, H]$, and `labels` is $[M]$; and $M$, $H$, and $V$ are all greater than or equal to 1.
- `alpha` must be finite and greater than 0, and must remain a finite number greater than 0 after conversion to FLOAT32. If it falls outside the positive FLOAT32 range (for example, overflows to inf or underflows to 0), the first-phase API returns 161002.
- The reduction method is fixed to first summing the nll of all tokens, and then multiplying by `alpha`. For multiple chunk calls, pass the same `alpha` in each phase, and then add the `loss` of each phase.
- Does not support language model head bias, does not support label smoothing, and does not output the gradient of `weight`.
- The values in `labels` that are not `ignoreIndex` must fall within $[0, V)$; out-of-range behavior is undefined and is guaranteed by the caller. The aclnn layer does not perform per-element interception on label values.
- Supports non-contiguous input/output tensors: the input is converted to contiguous internally before calculation, and the output is written back to the tensor view provided by the user.
- Deterministic computation:

  <!-- npu="910b" id7 -->
  - <term>Atlas A2 products</term>: The kernel defaults to a deterministic reduction implementation (multi-writer AtomicAdd is disabled; loss/dH use private partial + fixed-order sequential reduction). Whether a separate branch supports switching through aclrtSetSysParamOpt is not separately handled.
  <!-- end id7 -->
  <!-- npu="950" id9 -->
  - <term>Ascend 950PR&950DT products</term>: supported. After determinism is enabled (for example, by setting `ACL_OPT_DETERMINISTIC` through `aclrtSetSysParamOpt`), the Host tiling reads the determinism switch, and the kernel uses a reproducible reduction path for `loss`/`dH` (private partial, ordered reduction, or equivalent deterministic accumulation). The execution result is consistent across multiple runs with the same input.
  <!-- end id9 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_chunk_loss.h"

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

uint16_t FloatToFp16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000U;
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffU) - 127 + 15;
    uint32_t mantissa = bits & 0x7fffffU;
    if (exponent <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13));
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // Boilerplate: resource initialization.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
    aclDataType dataType, aclTensor** tensor)
{
    auto size = static_cast<size_t>(GetShapeSize(shape)) * sizeof(T);
    if (shape.empty()) {
        size = sizeof(T);
    }
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Calculate the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create an aclTensor (the shape is empty for a 0-dimensional scalar).
    *tensor = aclCreateTensor(shape.empty() ? nullptr : shape.data(),
        shape.size(),
        dataType,
        shape.empty() ? nullptr : strides.data(),
        0,
        aclFormat::ACL_FORMAT_ND,
        shape.empty() ? nullptr : shape.data(),
        shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct inputs and outputs: M=4, H=8, V=16. The third label is equal to ignoreIndex.
    std::vector<int64_t> hiddenShape = {4, 8};
    std::vector<int64_t> weightShape = {16, 8};
    std::vector<int64_t> labelsShape = {4};
    std::vector<int64_t> lossShape; // 0-dimensional scalar
    std::vector<int64_t> maxOutShape = {4};
    std::vector<int64_t> sumOutShape = {4};
    std::vector<int64_t> dHShape = {4, 8};

    std::vector<uint16_t> hiddenHostData(32, FloatToFp16(0.1f));
    std::vector<uint16_t> weightHostData(128, FloatToFp16(0.01f));
    std::vector<int64_t> labelsHostData = {1, 2, -100, 0};
    std::vector<float> lossHostData = {0.0f};
    std::vector<float> maxOutHostData(4, 0.0f);
    std::vector<float> sumOutHostData(4, 0.0f);
    std::vector<uint16_t> dHHostData(32, 0);
    double alpha = 4.0;
    int64_t ignoreIndex = -100;

    void* hiddenDeviceAddr = nullptr;
    void* weightDeviceAddr = nullptr;
    void* labelsDeviceAddr = nullptr;
    void* lossDeviceAddr = nullptr;
    void* maxOutDeviceAddr = nullptr;
    void* sumOutDeviceAddr = nullptr;
    void* dHDeviceAddr = nullptr;
    aclTensor* hidden = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* labels = nullptr;
    aclTensor* loss = nullptr;
    aclTensor* maxOut = nullptr;
    aclTensor* sumOut = nullptr;
    aclTensor* dH = nullptr;

    ret = CreateAclTensor(hiddenHostData, hiddenShape, &hiddenDeviceAddr, aclDataType::ACL_FLOAT16, &hidden);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(weightHostData, weightShape, &weightDeviceAddr, aclDataType::ACL_FLOAT16, &weight);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(labelsHostData, labelsShape, &labelsDeviceAddr, aclDataType::ACL_INT64, &labels);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(lossHostData, lossShape, &lossDeviceAddr, aclDataType::ACL_FLOAT, &loss);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(maxOutHostData, maxOutShape, &maxOutDeviceAddr, aclDataType::ACL_FLOAT, &maxOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumOutHostData, sumOutShape, &sumOutDeviceAddr, aclDataType::ACL_FLOAT, &sumOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dHHostData, dHShape, &dHDeviceAddr, aclDataType::ACL_FLOAT16, &dH);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // Call the first-phase API of aclnnChunkLoss.
    ret = aclnnChunkLossGetWorkspaceSize(
        hidden, weight, labels, alpha, ignoreIndex, loss, maxOut, sumOut, dH, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnChunkLossGetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret);
    // Allocate device memory based on the workspaceSize calculated by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnChunkLoss.
    ret = aclnnChunkLoss(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnChunkLoss failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronously wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output value and copy the device-side result to the host side.
    float result = 0.0f;
    ret = aclrtMemcpy(&result, sizeof(result), lossDeviceAddr, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("loss is: %f\n", result);

    // 6. Release aclTensor.
    aclDestroyTensor(hidden);
    aclDestroyTensor(weight);
    aclDestroyTensor(labels);
    aclDestroyTensor(loss);
    aclDestroyTensor(maxOut);
    aclDestroyTensor(sumOut);
    aclDestroyTensor(dH);
    // 7. Release device resources.
    aclrtFree(hiddenDeviceAddr);
    aclrtFree(weightDeviceAddr);
    aclrtFree(labelsDeviceAddr);
    aclrtFree(lossDeviceAddr);
    aclrtFree(maxOutDeviceAddr);
    aclrtFree(sumOutDeviceAddr);
    aclrtFree(dHDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
