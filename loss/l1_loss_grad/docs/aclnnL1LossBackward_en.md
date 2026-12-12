# aclnnL1LossBackward

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:07:15.325Z pushedAt=2026-11-25T07:56:35.400Z nl=2 -->

## Applicable Products

<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id12 -->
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
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

## Function

  Computes the backward propagation of [aclnnL1Loss](../../lp_loss/docs/aclnnL1Loss.md). reduction specifies the loss computation method. It supports 'none', 'mean', and 'sum'. 'none' indicates that no reduction is applied. 'mean' indicates that the sum of the output will be divided by the number of elements in the output. 'sum' indicates that the output will be summed.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call "aclnnL1LossBackwardGetWorkspaceSize" to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then call "aclnnL1LossBackward" to execute the computation.

```Cpp
aclnnStatus aclnnL1LossBackwardGetWorkspaceSize(
    const aclTensor* gradOutput,
    const aclTensor* self,
    const aclTensor* target,
    int64_t          reduction,
    aclTensor*       gradInput,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnL1LossBackward(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnL1LossBackwardGetWorkspaceSize

- **Parameters**

  <table class="tg" style="undefined;table-layout: fixed; width: 1435px"><colgroup>
  <col style="width: 205px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 130px">
  <col style="width: 115px">
  <col style="width: 120px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th class="tg-0pky">Parameter</th>
      <th class="tg-0pky">Input/Output</th>
      <th class="tg-0pky">Description</th>
      <th class="tg-0pky">Instruction</th>
      <th class="tg-0pky">Data Type</th>
      <th class="tg-0pky">Data Format</th>
      <th class="tg-0pky">Dimension (shape)</th>
      <th class="tg-0pky">Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td class="tg-0pky">gradOutput (aclTensor*)</td>
      <td class="tg-0pky">Input</td>
      <td class="tg-0pky">Gradient backward input.</td>
      <td class="tg-0pky">The shape must comply with the <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast relationship</a> with self.<br>The data type must comply with the data type inference rules with self and target (see <a href="../../../docs/en/context/conversion_relationship.md" target="_blank">conversion relationship</a>).</td>
      <td class="tg-0pky">FLOAT, FLOAT16, BFLOAT16</td>
      <td class="tg-0pky">ND</td>
      <td class="tg-0pky">0-8</td>
      <td class="tg-0pky">√</td>
    </tr>
    <tr>
      <td class="tg-0pky">self (aclTensor*)</td>
      <td class="tg-0pky">Input</td>
      <td class="tg-0pky">Input tensor</td>
      <td class="tg-0pky">The shape must comply with the <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast relationship</a> with gradOutput and target.<br>The data type must comply with the data type inference rules with gradOutput and target (see <a href="../../../docs/en/context/conversion_relationship.md" target="_blank">conversion relationship</a>).</td>
      <td class="tg-0pky">FLOAT, FLOAT16, BFLOAT16</td>
      <td class="tg-0pky">ND</td>
      <td class="tg-0pky">0-8</td>
      <td class="tg-0pky">√</td>
    </tr>
    <tr>
      <td class="tg-0pky">target (aclTensor*)</td>
      <td class="tg-0pky">Input</td>
      <td class="tg-0pky">Ground truth label</td>
      <td class="tg-0pky">The shape must comply with the <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast relationship</a> with gradOutput and self.<br>The data type must comply with the data type inference rules with self and gradOutput (see <a href="../../../docs/en/context/conversion_relationship.md" target="_blank">conversion relationship</a>).</td>
      <td class="tg-0pky">FLOAT, FLOAT16, BFLOAT16</td>
      <td class="tg-0pky">ND</td>
      <td class="tg-0pky">0-8</td>
      <td class="tg-0pky">√</td>
    </tr>
    <tr>
      <td class="tg-0pky">reduction (int64_t)</td>
      <td class="tg-0pky">Input</td>
      <td class="tg-0pky">Specifies the reduction to apply to the output.</td>
      <td class="tg-0pky">Supports 0('none')|1('mean')|2('sum').<br>-'none' indicates that no reduction is applied<br>-'mean' indicates that the sum of the output will be divided by the number of elements in the output<br>-'sum' indicates that the output will be summed</td>
      <td class="tg-0pky">INT64</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
    </tr>
    <tr>
      <td class="tg-0pky">gradInput (aclTensor*)</td>
      <td class="tg-0pky">Output</td>
      <td class="tg-0pky">Computation output</td>
      <td class="tg-0pky">The shape is the result of <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> on gradOutput, self, and target.<br>The data type must comply with the data type inference rules with self (see <a href="../../../docs/en/context/conversion_relationship.md" target="_blank">conversion relationship</a>)</td>
      <td class="tg-0pky">FLOAT, FLOAT16, BFLOAT16, DOUBLE</td>
      <td class="tg-0pky">ND</td>
      <td class="tg-0pky">0-8</td>
      <td class="tg-0pky">√</td>
    </tr>
    <tr>
      <td class="tg-0pky">workspaceSize (uint64_t*)</td>
      <td class="tg-0pky">Output</td>
      <td class="tg-0pky">Returns the workspace size to allocate on the device.</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
    </tr>
    <tr>
      <td class="tg-0pky">executor (aclOpExecutor**)</td>
      <td class="tg-0pky">Output</td>
      <td class="tg-0pky">Returns the op executor, which contains the operator computation flow.</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
      <td class="tg-0pky">-</td>
    </tr>
  </tbody></table>

  The "Data Type" column in the above table lists the full set of data types supported by each product. The differences by product are as follows:

  <!-- npu="950,960" id7 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: gradOutput, self, target, and gradInput support FLOAT, FLOAT16, and BFLOAT16.
  <!-- end id7 -->
  <!-- npu="A3" id8 -->
  - <term>Atlas A3 products</term>: gradOutput, self, target, and gradInput support FLOAT, FLOAT16, and BFLOAT16.
  <!-- end id8 -->
  <!-- npu="910b" id9 -->
  - <term>Atlas A2 products</term>: gradOutput, self, target, and gradInput support FLOAT, FLOAT16, and BFLOAT16.
  <!-- end id9 -->
  <!-- npu="310p" id10 -->
  - <term>Atlas inference products</term>: gradOutput, self, target, and gradInput support FLOAT and FLOAT16. BFLOAT16 is not supported. When the data type inference result is BFLOAT16, 161002 is returned.
  <!-- end id10 -->
  <!-- npu="910" id11 -->
  - <term>Atlas training products</term>: gradOutput, self, target, and gradInput support FLOAT and FLOAT16. BFLOAT16 is not supported. When the data type inference result is BFLOAT16, 161002 is returned.
  <!-- end id11 -->

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

    <table class="tg" style="undefined;table-layout: fixed; width: 991px"><colgroup>
    <col style="width: 269px">
    <col style="width: 90px">
    <col style="width: 632px">
    </colgroup>
    <thead>
      <tr>
        <th class="tg-0pky">Return Value</th>
        <th class="tg-0pky">Error Code</th>
        <th class="tg-0pky">Description</th>
      </tr></thead>
    <tbody>
      <tr>
        <td class="tg-0pky">ACLNN_ERR_PARAM_NULLPTR</td>
        <td class="tg-0pky">161001</td>
        <td class="tg-0pky">The passed gradOutput, self, target, or gradInput is a null pointer.</td>
      </tr>
      <tr>
        <td class="tg-0pky" rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
        <td class="tg-0pky" rowspan="7">161002</td>
        <td class="tg-0pky">The reduction value is not within the range of 0-2.</td>
      </tr>
      <tr>
        <td class="tg-0pky">The data types of gradOutput, self, and target cannot complete data type inference pairwise (the inference result is undefined). For example, one of them is COMPLEX while the others are floating-point types.</td>
      </tr>
      <tr>
        <td class="tg-0pky">Data type inference succeeds, but the inference result cannot be cast to the data type of gradInput. For example, the inference result is FLOAT while gradInput is INT32.</td>
      </tr>
      <tr>
        <td class="tg-0pky">Data type inference succeeds and can be cast to gradInput, but the inference result is not within the data types supported by the current product. For example, the inference result is BFLOAT16 on <term>Atlas training products</term> or <term>Atlas inference products</term>, or the inference result is UINT16, INT32, or another type not listed in the above table on any product.</td>
      </tr>
      <tr>
        <td class="tg-0pky">The dimension of gradOutput, self, target, or gradInput exceeds 8.</td>
      </tr>
      <tr>
        <td class="tg-0lax">The shapes of gradOutput, self, and target cannot be <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a>.</td>
      </tr>
      <tr>
        <td class="tg-0lax">The shape after <a href="../../../docs/en/context/broadcast_relationship.md" target="_blank">broadcast</a> on gradOutput, self, and target is inconsistent with gradInput.</td>
      </tr>
    </tbody>
    </table>

  The conditions in the above table are listed in the actual validation order inside the API: reduction value → data type inference → cast feasibility from the inference result to gradInput → whether the inference result is in the product support list → dimension limit → broadcast relationship → output shape consistency. When a single call hits multiple conditions, the earlier condition is the actual trigger cause. All conditions return the same error code 161002. The specific cause cannot be distinguished by the error code and must be determined with logs.

## aclnnL1LossBackward

- **Parameters:**
    <table style="undefined;table-layout: fixed; width: 1244px"><colgroup>
      <col style="width: 200px">
      <col style="width: 162px">
      <col style="width: 882px">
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
          <td>Workspace memory address allocated on the device.</td>
        </tr>
        <tr>
          <td>workspaceSize</td>
          <td>Input</td>
          <td>Workspace size allocated on the device, obtained by the first-phase API aclnnL1LossBackwardGetWorkspaceSize.</td>
        </tr>
        <tr>
          <td>executor</td>
          <td>Input</td>
          <td>Op executor, which contains the operator computation flow.</td>
        </tr>
        <tr>
          <td>stream</td>
          <td>Input</td>
          <td>Specifies the stream for executing the task.</td>
        </tr>
      </tbody>
    </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Data type and dimension:
    - The data types of gradOutput, self, and target must comply with the [deduction relationship](../../../docs/en/context/deduction_relationship.md). The inference result must be within the data types supported by the current product (see the product difference description in "Parameters"), and must be castable to the data type of gradInput.
    - The shapes of gradOutput, self, target, and gradInput support 0-8 dimensions, where 0 dimension indicates a scalar input.

- Empty tensor:
    - When any of gradOutput, self, and target is an empty tensor (containing an axis of length 0), aclnnL1LossBackwardGetWorkspaceSize returns ACLNN_SUCCESS and workspaceSize is 0. No data is written to gradInput, and gradInput retains the memory content before the call. The caller must ensure that the content of gradInput is not used in this scenario.

- inf/nan input:
    - When the input contains inf or nan, the output behavior is undefined. This API does not guarantee it.

- Dynamic shape and dynamic rank:
    - The operator registers the dynamic shape and dynamic rank capability flags. However, the public semantics of the dynamic dimension flag -1 and the dynamic rank flag -2 on this API are undefined. Do not rely on them.

- Data format:
    - Only ND is declared as supported. When a non-ND storage format (such as FRACTAL_NZ or NCHW) is passed in, this API does not intercept it. It only prints a warning log in the FRACTAL_NZ scenario. The precision of the computation result is not guaranteed.

- Non-contiguous tensor:
    - This API supports non-contiguous tensors. Internally, it performs a contiguous conversion on gradOutput, self, and target once each. The output is written back through ViewCopy. Therefore, gradInput can also be a non-contiguous tensor.

- Deterministic computation:
    - aclnnL1LossBackward defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_l1_loss_backward.h"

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
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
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
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host data to device memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
  // Fill in deviceId based on your actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct input and output. Construct gradOutput based on the API definition.
  std::vector<int64_t> gradOutputShape = {2, 2};
  std::vector<int64_t> selfShape = {2, 2};
  std::vector<int64_t> targetShape = {2, 2};
  std::vector<int64_t> gradInputShape = {2, 2};
  void* gradOutputDeviceAddr = nullptr;
  void* selfDeviceAddr = nullptr;
  void* targetDeviceAddr = nullptr;
  void* gradInputDeviceAddr = nullptr;
  aclTensor* gradOutput = nullptr;
  aclTensor* self = nullptr;
  aclTensor* target = nullptr;
  aclTensor* gradInput = nullptr;
  std::vector<float> gradOutputHostData = {0, 1, 2, 3};
  std::vector<float> selfHostData = {0, 1, 2, 3};
  std::vector<float> targetHostData = {1, 1, 1, 1};
  std::vector<float> gradInputHostData(4, 0);
  // Create gradOutput aclTensor.
  ret = CreateAclTensor(gradOutputHostData, gradOutputShape, &gradOutputDeviceAddr,
                        aclDataType::ACL_FLOAT, &gradOutput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create self aclTensor.
  ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create target aclTensor.
  ret = CreateAclTensor(targetHostData, targetShape, &targetDeviceAddr, aclDataType::ACL_FLOAT, &target);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create gradInput aclTensor.
  ret = CreateAclTensor(gradInputHostData, gradInputShape, &gradInputDeviceAddr, aclDataType::ACL_FLOAT, &gradInput);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create reduction.
  int64_t reduction = 1;

  // 3. Call the CANN operator library API. Change it to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnL1LossBackward.
  ret = aclnnL1LossBackwardGetWorkspaceSize(gradOutput, self, target, reduction, gradInput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnL1LossBackwardGetWorkspaceSize failed. ERROR: %d\n", ret);
            return ret);
  // Allocate device memory based on the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnL1LossBackward.
  ret = aclnnL1LossBackward(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnL1LossBackward failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronize and wait for the task to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value. Copy the result from device memory to host. Modify it based on the specific API definition.
  auto size = GetShapeSize(gradInputShape);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), gradInputDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  // 6. Release aclTensor and aclScalar. Modify it based on the specific API definition.
  aclDestroyTensor(gradOutput);
  aclDestroyTensor(self);
  aclDestroyTensor(target);
  aclDestroyTensor(gradInput);

  // 7. Release device resources. Modify it based on the specific API definition.
  aclrtFree(gradOutputDeviceAddr);
  aclrtFree(selfDeviceAddr);
  aclrtFree(targetDeviceAddr);
  aclrtFree(gradInputDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
