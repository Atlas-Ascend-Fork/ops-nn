# aclnnSoftplusBackward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:42:15.940Z pushedAt=2026-11-25T07:56:35.193Z nl=2 -->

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
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

## Function

- Description: backward propagation of [aclnnSoftplus](../../softplus_v2/docs/aclnnSoftplus.md).

- Formula:

  $$
  gradInput = gradOutput  \cdot  \begin{cases}
  \frac{1}{1+e^{(-\beta * self)}}, ~~~~~~~\beta * self \le threshold \\
  1, ~~~~~~~~~~~~~~~~~~~~~\beta * self > threshold
  \end{cases}
  $$

<!-- npu="950" id8 -->
- On <term>Ascend 950PR&950DT products</term>, the backward formula follows PyTorch CUDA's `torch.ops.aten.softplus_backward`, with the **known limitation** that exponential overflow can produce `NaN`.
<!-- end id8 -->

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call "aclnnSoftplusBackwardGetWorkspaceSize" to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then call "aclnnSoftplusBackward" to execute the computation.

```Cpp
aclnnStatus aclnnSoftplusBackwardGetWorkspaceSize(
  const aclTensor* gradOutput,
  const aclTensor* self,
  const aclScalar* beta,
  const aclScalar* threshold,
  aclTensor*       gradInput,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnSoftplusBackward(
  void*          workspace,
  uint64_t       workspaceSize,
  aclOpExecutor* executor,
  aclrtStream    stream)
```

## aclnnSoftplusBackwardGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1450px"><colgroup>
  <col style="width: 271px">
  <col style="width: 115px">
  <col style="width: 200px">
  <col style="width: 300px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>Data type</th>
      <th>Data format</th>
      <th>Shape</th>
      <th>Non-contiguous tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>gradOutput (aclTensor*)</td>
      <td>Input</td>
      <td>Input gradient. gradOutput in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>The shape must be consistent with self and gradInput.</li></ul></td>
      <td>FLOAT, FLOAT16, DOUBLE, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>self (aclTensor*)</td>
      <td>Input</td>
      <td>Input data. self in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>Forward input value of softplus.</li><li>The shape must be consistent with gradOutput and gradInput.</li></ul></td>
      <td>INT8, INT16, INT32, INT64, UINT8, BOOL, FLOAT16, FLOAT, DOUBLE, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
      <tr>
      <td>beta (aclScalar*)</td>
      <td>Input</td>
      <td>beta in the formula. Indicates the degree of approximation to relu.</td>
      <td><ul><li>The data types must comply with the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md" target="_blank">deduction relationship</a>).</li><li>Supports types that can be converted to FLOAT.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>threshold (aclScalar*)</td>
      <td>Input</td>
      <td>threshold in the formula. Indicates the threshold. When the value exceeds this threshold, the function restores to a linear function.</td>
      <td><ul><li>The data types must comply with the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md" target="_blank">deduction relationship</a>).</li><li>Supports types that can be converted to FLOAT.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gradInput (aclTensor*)</td>
      <td>Output</td>
      <td>gradInput in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>The shape must be consistent with gradOutput and self.</li><li>The shape of gradInput is the same as self. The data type must be within the supported range of the current platform.</li></ul></td>
      <td>FLOAT, FLOAT16, DOUBLE, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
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
      <td>Returns the op executor, which contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    </tbody>
  </table>

   <!-- npu="910" id7 -->
   - <term>Atlas training products</term>: Supported data types are FLOAT, FLOAT16, and DOUBLE.
   <!-- end id7 -->

- **Return value**:

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed gradOutput, self, beta, threshold, or gradInput is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>The data types of gradOutput, self, and gradInput are not within the supported range.</td>
    </tr>
    <tr>
      <td>The shapes of gradOutput, self, and gradInput are different.</td>
    </tr>
  </tbody></table>

## aclnnSoftplusBackward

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
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side. Obtained by the first-phase API aclnnSoftplusBackwardGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnSoftplusBackward defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_softplus_backward.h"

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
    int64_t shape_size = 1;
    for (auto i : shape) {
        shape_size *= i;
    }
    return shape_size;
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate memory on the device side.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // Call aclrtMemcpy to copy host-side data to the device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create an aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. Refer to the acl API manual.
    // Fill in deviceId based on the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // Handle check as needed.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct inputs and outputs. Customize the construction based on the API.
    std::vector<int64_t> gradOutputShape = {4, 2};
    std::vector<int64_t> selfShape = {4, 2};
    std::vector<int64_t> gradInputShape = {4, 2};
    void* gradOutputDeviceAddr = nullptr;
    void* selfDeviceAddr = nullptr;
    void* gradInputDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    aclTensor* gradOutput = nullptr;
    aclTensor* self = nullptr;
    aclTensor* gradInput = nullptr;
    aclScalar* beta = nullptr;
    aclScalar* threshold = nullptr;

    std::vector<float> gradOutputHostData = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    std::vector<float> selfHostData = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    std::vector<float> gradInputHostData = {0, 0, 0, 0, 0, 0, 0, 0};
    float betaValue = 1.1f;
    float thresholdValue = 1.2f;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    int64_t size = 0;
    std::vector<float> resultData;

    // Create gradOutput, self, and gradInput aclTensor.
    // DEMO.04: For each failure branch, go to CLEANUP to release allocated resources instead of returning directly.
    ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr, aclDataType::ACL_FLOAT,
                          &gradOutput);
    if (ret != ACL_SUCCESS) {
        goto CLEANUP;
    }
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    if (ret != ACL_SUCCESS) {
        goto CLEANUP;
    }
    ret = CreateAclTensor(gradInputHostData, gradInputShape, &gradInputDeviceAddr, aclDataType::ACL_FLOAT, &gradInput);
    if (ret != ACL_SUCCESS) {
        goto CLEANUP;
    }
    beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
    if (beta == nullptr) {
        ret = ACL_ERROR_FAILURE;
        goto CLEANUP;
    }
    threshold = aclCreateScalar(&thresholdValue, aclDataType::ACL_FLOAT);
    if (threshold == nullptr) {
        ret = ACL_ERROR_FAILURE;
        goto CLEANUP;
    }

    // 3. Call the CANN operator library API. Modify it to the specific API.
    // Call the first-phase API of aclnnSoftplusBackward.
    ret = aclnnSoftplusBackwardGetWorkspaceSize(gradOutput, self, beta, threshold, gradInput, &workspaceSize,
                                                &executor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSoftplusBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
        goto CLEANUP;
    }
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
            goto CLEANUP;
        }
    }
    // Call the second-phase API of aclnnSoftplusBackward.
    ret = aclnnSoftplusBackward(workspaceAddr, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclnnSoftplusBackward failed. ERROR: %d\n", ret);
        goto CLEANUP;
    }
    // 4. (Boilerplate) Synchronize and wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
        goto CLEANUP;
    }
    // 5. Obtain the output value. Copy the result from device-side memory to the host side. Modify it based on the specific API definition.
    size = GetShapeSize(gradInputShape);
    resultData.resize(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), gradInputDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
        goto CLEANUP;
    }
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

CLEANUP:
    // 6. Release aclTensor based on the specific API definition.
    if (gradOutput != nullptr) {
        aclDestroyTensor(gradOutput);
    }
    if (self != nullptr) {
        aclDestroyTensor(self);
    }
    if (gradInput != nullptr) {
        aclDestroyTensor(gradInput);
    }
    // DEMO.04: Release aclScalar, paired with aclCreateScalar.
    if (beta != nullptr) {
        aclDestroyScalar(beta);
    }
    if (threshold != nullptr) {
        aclDestroyScalar(threshold);
    }

    // 7. Release device resources. Modify it based on the specific API definition.
    if (gradOutputDeviceAddr != nullptr) {
        aclrtFree(gradOutputDeviceAddr);
    }
    if (selfDeviceAddr != nullptr) {
        aclrtFree(selfDeviceAddr);
    }
    if (gradInputDeviceAddr != nullptr) {
        aclrtFree(gradInputDeviceAddr);
    }
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
```
