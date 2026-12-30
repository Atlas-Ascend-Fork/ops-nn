# aclnnHardswishBackwardV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-20T11:22:01.161Z -->

## Applicable Products

<!-- npu="960" id96 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id96 -->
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

- Description: Backward propagation of [aclnnHardswish](../../hard_swish/docs/aclnnHardswish&aclnnInplaceHardswish_en.md). Computes the gradient of tensor self.
- API functional difference: Compared with [aclnnHardswishBackward](../../hard_swish_grad/docs/aclnnHardswishBackward_en.md), aclnnHardswishBackwardV2 makes slight adjustments to the formula. For details, see "Formula". The specific difference is that the segment boundaries of gradSelf are changed from self < -3 and self > 3 to self ≤ -3 and self ≥ 3. Accordingly, the output at the boundary points changes: the output is 0 instead of self/3 + 0.5 (that is, -0.5) at self = -3, and 1 instead of self/3 + 0.5 (that is, 1.5) at self = 3.
- Compatibility note: When migrating from aclnnHardswishBackward to aclnnHardswishBackwardV2, if the input contains the boundary values -3 or 3, the gradient output differs from that of the original API. Evaluate the migration impact based on the actual service scenario.
- Formula:

  $$
  out_{i} = gradOutput_{i} \times gradSelf_{i}
  $$

  The calculation formula of gradSelf is as follows:

  $$
  gradSelf_{i} = \begin{cases}
  0, & self_{i} \le -3, \\
  self_{i} / 3 + 0.5, & -3 \lt self_{i} \lt 3, \\
  1, & self_{i} \ge 3
  \end{cases}
  $$

  For non-finite values, the operator computes by comparison, selection, and multiplication: when `self` is NaN, both comparison results are false, and `gradSelf` is 1.
  When `gradOutput` is positive or negative Inf and `gradSelf` is 0, the output follows the IEEE 754 multiplication semantics, and the result is NaN.

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). Call "aclnnHardswishBackwardV2GetWorkspaceSize" to obtain the workspace size required for the computation and the executor containing the operator computation process, and then call "aclnnHardswishBackwardV2" to perform the computation.

```Cpp
aclnnStatus aclnnHardswishBackwardV2GetWorkspaceSize(
  const aclTensor* gradOutput,
  const aclTensor* self,
  aclTensor*       out,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnHardswishBackwardV2(
  void*             workspace,
  uint64_t          workspaceSize,
  aclOpExecutor*    executor,
  aclrtStream stream)
```

## aclnnHardswishBackwardV2GetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1400px"><colgroup>
  <col style="width: 271px">
  <col style="width: 115px">
  <col style="width: 200px">
  <col style="width: 250px">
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
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>gradOutput (aclTensor*)</td>
      <td>Input</td>
      <td>Input tensor. Corresponds to gradOutput in the formula.</td>
      <td>Supports empty tensors.</td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>self (aclTensor*)</td>
      <td>Input</td>
      <td>Input data. Corresponds to self in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The shape must be the same as those of gradOutput and out.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>Output tensor, which is out in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The shape must be the same as those of gradOutput and self.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
       <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    </tbody>
  </table>

   <!-- npu="910" id7 -->
   - <term>Atlas training products</term>: data types FLOAT16 and FLOAT32 are supported.
   <!-- end id7 -->

- **Return value**

aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in gradOutput, self, or out is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>The data types of gradOutput and self are not in the supported range.</td>
    </tr>
    <tr>
      <td>The data types of gradOutput, self, and out are different.</td>
    </tr>
      <tr>
      <td>The shapes of gradOutput and self are different.</td>
    </tr>
    <tr>
      <td>The shapes of out and self are different.</td>
    </tr>
    <tr>
      <td>The shape dimension of gradOutput, self, or out exceeds 8.</td>
    </tr>
  </tbody></table>

## aclnnHardswishBackwardV2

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
      <td>Workspace memory address requested on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device, obtained by calling the first-phase API aclnnHardswishBackwardV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Executor of the op, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream used to execute tasks.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- deterministic computation:
  - aclnnHardswishBackwardV2 defaults to a deterministic implementation.

- The data formats of gradOutput, self, and out must be consistent, and ND is supported.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_hardswish_backward_v2.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i : shape) {
    shape_size *= i;
  }
  return shape_size;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate: resource initialization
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
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate memory on the device.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // Call aclrtMemcpy to copy data from the host to the device memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
    (void)aclrtFree(*deviceAddr);
    *deviceAddr = nullptr;
    return ret;
  }

  // Calculate the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create an aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  if (*tensor == nullptr) {
    LOG_PRINT("aclCreateTensor failed.\n");
    (void)aclrtFree(*deviceAddr);
    *deviceAddr = nullptr;
    return -1;
  }
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize the device/stream. For details, see the acl API manual.
  // Set deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  // Handle the check as required.
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Custom construction is required based on the API.
  std::vector<int64_t> gradOutShape = {4, 2};
  std::vector<int64_t> selfShape = {4, 2};
  std::vector<int64_t> outShape = {4, 2};
  void* selfDeviceAddr = nullptr;
  void* gradOutDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  aclTensor* self = nullptr;
  aclTensor* gradOut = nullptr;
  aclTensor* out = nullptr;
  std::vector<float> selfHostData = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> gradOutHostData = {0, 1, 2, 3, 4, 5, 6, 7};
  std::vector<float> outHostData = {0, 0, 0, 0, 0, 0, 0, 0};
  uint64_t workspaceSize = 0;
  void* workspaceAddr = nullptr;
  aclOpExecutor* executor = nullptr;
  int64_t size = 0;
  std::vector<float> resultData;

  // Create the self aclTensor.
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create self tensor failed. ERROR: %d\n", ret); goto cleanup);
  // Create the gradOut aclTensor.
  ret = CreateAclTensor(gradOutHostData, gradOutShape, &gradOutDeviceAddr, aclDataType::ACL_FLOAT, &gradOut);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create gradOut tensor failed. ERROR: %d\n", ret); goto cleanup);
  // Create the out aclTensor
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create out tensor failed. ERROR: %d\n", ret); goto cleanup);
  // 3. Call the CANN operator library API. Replace it with the specific API.
  // Call the first-phase API of aclnnHardswishBackwardV2
  ret = aclnnHardswishBackwardV2GetWorkspaceSize(gradOut, self, out, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardswishBackwardV2GetWorkspaceSize failed. ERROR: %d\n", ret);
            goto cleanup);
  // Allocate device memory based on the workspaceSize calculated by the first-phase API
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
  }
  // Call the second-phase API of aclnnHardswishBackwardV2
  ret = aclnnHardswishBackwardV2(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnHardswishBackwardV2 failed. ERROR: %d\n", ret); goto cleanup);
  // 4. (Boilerplate) Synchronously wait for the task execution to complete
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto cleanup);
  // 5. Obtain the output value and copy the result from the device to the host. Modify the code based on the specific API definition.
  size = GetShapeSize(outShape);
  resultData.resize(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

cleanup:
  // 6. Release the aclTensor. Modify the code based on the specific API definition. (If creation fails, the pointer is nullptr, so release is skipped.)
  if (self != nullptr) {
    aclDestroyTensor(self);
  }
  if (gradOut != nullptr) {
    aclDestroyTensor(gradOut);
  }
  if (out != nullptr) {
    aclDestroyTensor(out);
  }

  // 7. Release device resources
  if (selfDeviceAddr != nullptr) {
    aclrtFree(selfDeviceAddr);
  }
  if (gradOutDeviceAddr != nullptr) {
    aclrtFree(gradOutDeviceAddr);
  }
  if (outDeviceAddr != nullptr) {
    aclrtFree(outDeviceAddr);
  }
  if (workspaceSize > 0 && workspaceAddr != nullptr) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();

  return ret;
}
```
