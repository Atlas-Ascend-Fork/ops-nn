# aclnnForeachAddcdivScalarV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:55:47.001Z pushedAt=2026-11-25T07:56:35.320Z nl=2 -->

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
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Performs element-wise addition, multiplication, and division on multiple tensors. $x2_{i}$ is divided by $x3_{i}$ element-wise, the result is multiplied by scalar, and then added to $x1_{i}$. Compared with [aclnnForeachAddcdivScalar](aclnnForeachAddcdivScalar.md), this API changes the structure type of the input parameter scalar from aclTensor to aclScalar. Select an appropriate API based on actual requirements.
- Formula:

  $$
  x1 = [{x1_0}, {x1_1}, ... {x1_{n-1}}], x2 = [{x2_0}, {x2_1}, ... {x2_{n-1}}], x3 = [{x3_0}, {x3_1}, ... {x3_{n-1}}]\\
  y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
  $$

  $$
  y_i = {x1}_{i}+ \frac{{x2}_{i}}{{x3}_{i}}\times{scalar} (i=0,1,...n-1)
  $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnForeachAddcdivScalarV2GetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process. Then call the "aclnnForeachAddcdivScalarV2" API to execute the computation.

```Cpp
aclnnStatus aclnnForeachAddcdivScalarV2GetWorkspaceSize(
  const aclTensorList *x1,
  const aclTensorList *x2,
  const aclTensorList *x3,
  const aclScalar     *scalar,
  aclTensorList       *out,
  uint64_t            *workspaceSize,
  aclOpExecutor      **executor)
```

```Cpp
aclnnStatus aclnnForeachAddcdivScalarV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnForeachAddcdivScalarV2GetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 170px">
  <col style="width: 120px">
  <col style="width: 271px">
  <col style="width: 330px">
  <col style="width: 223px">
  <col style="width: 101px">
  <col style="width: 190px">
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
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x1 (aclTensorList*)</td>
      <td>Input</td>
      <td>Represents the first input tensor list of the addition in the mixed operation. `x1` in the formula.</td>
      <td><ul><li>Null tensors are not supported.</li><li>An empty tensor list (length 0) is processed as a no-op and returns success.</li><li>The data types of all tensors in this parameter must be consistent.</li><li>The shape must be consistent with the shapes of the input parameters `x2` and `x3`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2 (aclTensorList*)</td>
      <td>Input</td>
      <td>Represents the first input tensor list of the division in the mixed operation. Corresponds to `x2` in the formula.</td>
      <td><ul><li>Null tensors are not supported.</li><li>The data types of all tensors in this parameter must be consistent.</li><li>The data type, data format, and shape must be consistent with the input parameter `x1`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x3 (aclTensorList*)</td>
      <td>Input</td>
      <td>Represents the second input tensor list of the division in the mixed operation. Corresponds to `x3` in the formula.</td>
      <td><ul><li>Null tensors are not supported.</li><li>The data types of all tensors in this parameter must be consistent.</li><li>The data type, data format, and shape must be consistent with the input parameter `x1`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scalar (aclScalar*)</td>
      <td>Input</td>
      <td>Represents the second input scalar of the multiplication in the mixed operation. Corresponds to `scalar` in the formula.</td>
      <td>The data type has a specific correspondence with the data type of the input parameter `x1`: <ul><li>When the data type of `x1` is FLOAT32 or BFLOAT16, the supported data types are FLOAT32 and DOUBLE.</li><li>When the data type of `x1` is FLOAT16, the supported data types are FLOAT16 and DOUBLE.</li></ul></td>
      <td>FLOAT32, FLOAT16, DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensorList*)</td>
      <td>Output</td>
      <td>Represents the output tensor list of the mixed operation. Corresponds to `y` in the formula.</td>
      <td><ul><li>Null tensors are not supported.</li><li>The data types of all tensors in this parameter must be consistent.</li><li>The data type and data format must be consistent with the data type and data format of the input parameter `x1`. The shape size must be greater than or equal to the shape size of the input parameter `x1`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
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
      <td>Returns the op executor, which contains the operator computation process.</td>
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

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed x1, x2, x3, scalar, or out is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>The data type of x1, x2, x3, scalar, or out is not within the supported range.</td>
    </tr>
    <tr>
      <td>The data types of x1, x2, x3, and out are inconsistent.</td>
    </tr>
    <tr>
      <td>The shapes of x1, x2, x3, and out do not meet the constraints (including the case where the shape size of out is smaller than the shape size of x1).</td>
    </tr>
    <tr>
      <td>The tensor list of x1, x2, x3, or out contains a null tensor pointer.</td>
    </tr>
    <tr>
      <td>The element data types of the tensors in x1, x2, x3, or out are inconsistent.</td>
    </tr>
    <tr>
      <td>The dimension of a tensor in x1, x2, x3, or out exceeds 8.</td>
    </tr>
    <tr>
      <td>The data format of x1, x2, x3, or out is not within the supported range.</td>
    </tr>
  </tbody></table>

## aclnnForeachAddcdivScalarV2

- **Parameters**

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
      <td>Workspace size allocated on the Device side. Obtained by the first-phase API aclnnForeachAddcdivScalarV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to be executed.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- The tensor list lengths of `x1`, `x2`, and `x3` must be consistent. The number of tensors in `out` must be greater than or equal to the number of tensors in `x1`. The number of tensors in a single tensor list must not exceed 256.
- Deterministic computation:
  - aclnnForeachAddcdivScalarV2 defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_addcdiv_scalar_v2.h"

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

int Init(int32_t deviceId, aclrtStream *stream)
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
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate Device-side memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host-side data to the Device-side memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensors.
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
  // Fill in deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the inputs and outputs. Customize the construction based on the API.
  std::vector<int64_t> selfShape1 = {2, 3};
  std::vector<int64_t> selfShape2 = {1, 3};
  std::vector<int64_t> otherShape1 = {2, 3};
  std::vector<int64_t> otherShape2 = {1, 3};
  std::vector<int64_t> anotherShape1 = {2, 3};
  std::vector<int64_t> anotherShape2 = {1, 3};
  std::vector<int64_t> outShape1 = {2, 3};
  std::vector<int64_t> outShape2 = {1, 3};
  void* input1DeviceAddr = nullptr;
  void* input2DeviceAddr = nullptr;
  void* other1DeviceAddr = nullptr;
  void* other2DeviceAddr = nullptr;
  void* another1DeviceAddr = nullptr;
  void* another2DeviceAddr = nullptr;
  void* out1DeviceAddr = nullptr;
  void* out2DeviceAddr = nullptr;
  aclTensor* input1 = nullptr;
  aclTensor* input2 = nullptr;
  aclTensor* other1 = nullptr;
  aclTensor* other2 = nullptr;
  aclTensor* another1 = nullptr;
  aclTensor* another2 = nullptr;
  aclScalar* alpha = nullptr;
  aclTensor* out1 = nullptr;
  aclTensor* out2 = nullptr;
  std::vector<float> input1HostData = {1, 2, 3, 4, 5, 6};
  std::vector<float> input2HostData = {7, 8, 9};
  std::vector<float> other1HostData = {1, 2, 3, 4, 5, 6};
  std::vector<float> other2HostData = {7, 8, 9};
  std::vector<float> another1HostData = {1, 2, 3, 4, 5, 6};
  std::vector<float> another2HostData = {7, 8, 9};
  std::vector<float> out1HostData(6, 0);
  std::vector<float> out2HostData(3, 0);
  float alphaValue = 1.2f;
  aclTensorList* tensorListInput1 = nullptr;
  aclTensorList* tensorListInput2 = nullptr;
  aclTensorList* tensorListAnother = nullptr;
  aclTensorList* tensorListOutput = nullptr;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  void* workspaceAddr = nullptr;
  std::vector<aclTensor*> tempInput1;
  std::vector<aclTensor*> tempInput2;
  std::vector<aclTensor*> tempAnother;
  std::vector<aclTensor*> tempOutput;
  int64_t size = 0;
  std::vector<float> out1Data;
  std::vector<float> out2Data;

  // Create input1 aclTensor.
  ret = CreateAclTensor(input1HostData, selfShape1, &input1DeviceAddr, aclDataType::ACL_FLOAT, &input1);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // Create input2 aclTensor.
  ret = CreateAclTensor(input2HostData, selfShape2, &input2DeviceAddr, aclDataType::ACL_FLOAT, &input2);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // Create other1 aclTensor.
  ret = CreateAclTensor(other1HostData, otherShape1, &other1DeviceAddr, aclDataType::ACL_FLOAT, &other1);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // Create other2 aclTensor.
  ret = CreateAclTensor(other2HostData, otherShape2, &other2DeviceAddr, aclDataType::ACL_FLOAT, &other2);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // Create another1 aclTensor.
  ret = CreateAclTensor(another1HostData, anotherShape1, &another1DeviceAddr, aclDataType::ACL_FLOAT, &another1);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // Create another2 aclTensor.
  ret = CreateAclTensor(another2HostData, anotherShape2, &another2DeviceAddr, aclDataType::ACL_FLOAT, &another2);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // Create alpha aclScalar.
  alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr, LOG_PRINT("aclCreateScalar failed.\n"); ret = ACL_ERROR_FAILURE; goto cleanup);
  // Create out1 aclTensor.
  ret = CreateAclTensor(out1HostData, outShape1, &out1DeviceAddr, aclDataType::ACL_FLOAT, &out1);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
  // Create out2 aclTensor.
  ret = CreateAclTensor(out2HostData, outShape2, &out2DeviceAddr, aclDataType::ACL_FLOAT, &out2);
  CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

  tempInput1 = {input1, input2};
  tensorListInput1 = aclCreateTensorList(tempInput1.data(), tempInput1.size());
  tempInput2 = {other1, other2};
  tensorListInput2 = aclCreateTensorList(tempInput2.data(), tempInput2.size());
  tempAnother = {another1, another2};
  tensorListAnother = aclCreateTensorList(tempAnother.data(), tempAnother.size());
  tempOutput = {out1, out2};
  tensorListOutput = aclCreateTensorList(tempOutput.data(), tempOutput.size());

  // 3. Call the CANN operator library API. Change to the specific API name.
  // Call the first-phase API of aclnnForeachAddcdivScalarV2.
  ret = aclnnForeachAddcdivScalarV2GetWorkspaceSize(tensorListInput1, tensorListInput2, tensorListAnother, alpha, tensorListOutput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachAddcdivScalarV2GetWorkspaceSize failed. ERROR: %d\n", ret); goto cleanup);
  // Allocate Device memory based on the workspaceSize computed by the first-phase API.
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
  }
  // Call the second-phase API of aclnnForeachAddcdivScalarV2.
  ret = aclnnForeachAddcdivScalarV2(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachAddcdivScalarV2 failed. ERROR: %d\n", ret); goto cleanup);

  // 4. (Boilerplate) Synchronize and wait for the task to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto cleanup);

  // 5. Obtain the output value. Copy the result from the Device-side memory to the host side. Modify based on the specific API definition.
  size = GetShapeSize(outShape1);
  out1Data.resize(size, 0);
  ret = aclrtMemcpy(out1Data.data(), out1Data.size() * sizeof(out1Data[0]), out1DeviceAddr,
                    size * sizeof(out1Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("out1 result[%ld] is: %f\n", i, out1Data[i]);
  }

  size = GetShapeSize(outShape2);
  out2Data.resize(size, 0);
  ret = aclrtMemcpy(out2Data.data(), out2Data.size() * sizeof(out2Data[0]), out2DeviceAddr,
                    size * sizeof(out2Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("out2 result[%ld] is: %f\n", i, out2Data[i]);
  }

cleanup:
  // 6. Release aclTensor and aclScalar. Modify based on the specific API definition.
  if (tensorListInput1 != nullptr) {
    aclDestroyTensorList(tensorListInput1);
  } else {
    if (input1 != nullptr) {
      aclDestroyTensor(input1);
    }
    if (input2 != nullptr) {
      aclDestroyTensor(input2);
    }
  }
  if (tensorListInput2 != nullptr) {
    aclDestroyTensorList(tensorListInput2);
  } else {
    if (other1 != nullptr) {
      aclDestroyTensor(other1);
    }
    if (other2 != nullptr) {
      aclDestroyTensor(other2);
    }
  }
  if (tensorListAnother != nullptr) {
    aclDestroyTensorList(tensorListAnother);
  } else {
    if (another1 != nullptr) {
      aclDestroyTensor(another1);
    }
    if (another2 != nullptr) {
      aclDestroyTensor(another2);
    }
  }
  if (tensorListOutput != nullptr) {
    aclDestroyTensorList(tensorListOutput);
  } else {
    if (out1 != nullptr) {
      aclDestroyTensor(out1);
    }
    if (out2 != nullptr) {
      aclDestroyTensor(out2);
    }
  }
  if (alpha != nullptr) {
    aclDestroyScalar(alpha);
  }

  // 7. Release Device resources. Modify based on the specific API definition.
  if (input1DeviceAddr != nullptr) {
    aclrtFree(input1DeviceAddr);
  }
  if (input2DeviceAddr != nullptr) {
    aclrtFree(input2DeviceAddr);
  }
  if (other1DeviceAddr != nullptr) {
    aclrtFree(other1DeviceAddr);
  }
  if (other2DeviceAddr != nullptr) {
    aclrtFree(other2DeviceAddr);
  }
  if (another1DeviceAddr != nullptr) {
    aclrtFree(another1DeviceAddr);
  }
  if (another2DeviceAddr != nullptr) {
    aclrtFree(another2DeviceAddr);
  }
  if (out1DeviceAddr != nullptr) {
    aclrtFree(out1DeviceAddr);
  }
  if (out2DeviceAddr != nullptr) {
    aclrtFree(out2DeviceAddr);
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
