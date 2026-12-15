# aclnnForeachNorm

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-21T01:29:12.165Z -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- Description: Performs a norm operation on each tensor in the input tensor list.
- Formula:

  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:

    $$
    x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
    $$

    $$
    y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
    $$

    where $x_i$ denotes the $i$-th tensor in the input list, $m_i$ denotes the number of elements in $x_i$, and $y_i$ denotes the norm result of $x_i$:

    $$
    y_i = \left(\sum_{j=0}^{m_i-1}|x_{i,j}|^{p}\right)^{\frac{1}{{p}}}
    $$
  <!-- end id8 -->

  <!-- npu="950,960" id9 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:

    $$
    x = [{x_0}, {x_1}, ... {x_{n-1}}]\\
    $$

    $$
    y = [{y_0}, {y_1}, ... {y_{n-1}}]\\
    $$

    where $x_i$ denotes the $i$-th tensor in the input list, $m_i$ denotes the number of elements in $x_i$, and $y_i$ denotes the norm result of $x_i$:

    - scalar = +Inf:

      $$
      y_i = \max_{0 \le j < m_i}|x_{i,j}|
      $$

    - int(scalar) = 1:

      $$
      y_i = \sum_{j=0}^{m_i-1}|x_{i,j}|
      $$

    - other:

      $$
      y_i = \left(\sum_{j=0}^{m_i-1}|x_{i,j}|^{2}\right)^{\frac{1}{{2}}}
      $$
  <!-- end id9 -->

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call "aclnnForeachNormGetWorkspaceSize" to obtain the workspace size required for the computation and the executor that contains the operator computation process, and then call "aclnnForeachNorm" to execute the computation.

```Cpp
aclnnStatus aclnnForeachNormGetWorkspaceSize(
  const aclTensorList *x,
  const aclScalar     *scalar,
  const aclTensorList *out,
  uint64_t            *workspaceSize,
  aclOpExecutor      **executor)
```

```Cpp
aclnnStatus aclnnForeachNorm(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnForeachNormGetWorkspaceSize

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
        <th>Shape</th>
        <th>Non-contiguous Tensor</th>
      </tr></thead>
    <tbody>
    <tr>
      <td>x (aclTensorList*)</td>
      <td>Input</td>
      <td>Input tensor list on which the norm operation is performed, corresponding to x in the formula.</td>
      <td><ul><li>Empty tensors are supported.</li><li>All tensors in this parameter must have the same data type.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scalar (aclScalar*)</td>
      <td>Input</td>
      <td>Order of the norm operation, corresponding to p in the formula.</td>
      <td>-</td>
      <td>FLOAT32, DOUBLE, INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensorList*)</td>
      <td>Output</td>
      <td>Output tensor list of the norm operation, corresponding to y in the corresponding formula.</td>
      <td><ul><li>The number of tensors in this parameter is the same as that of input parameter x. On products that support empty tensor lists, when x is an empty list, out is also an empty list.</li><li>All tensors in this parameter have the same data type.</li><li>Shape size of each tensor is 1, that is, empty tensors in the list are not supported.</li><li>The data type and data format are the same as those of input parameter x.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>0-8</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the size of the workspace to be allocated on the device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns an op executor, which contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  - The `x` and `out` lists have the same length, with a maximum of 256 tensors each. An empty TensorList is not the same as a list containing empty tensors. Support for an empty TensorList is product-specific:

  <!-- npu="A3,910b" id13 -->
  - <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: Empty tensor lists are supported; both `x` and `out` are empty lists.
  <!-- end id13 -->

  <!-- npu="950,960" id10 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: Empty tensor lists are not supported; the `x` and `out` list lengths must be in the range [1, 256].
  <!-- end id10 -->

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
      <td>x, scalar, or out is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td>The data types of x, scalar, and out are not supported.</td>
    </tr>
    <tr>
      <td>The data types of x and out are inconsistent.</td>
    </tr>
    <tr>
      <td>The tensor list length of x or out exceeds the upper limit.</td>
    </tr>
    <tr>
      <td>x or out uses private storage formats such as FRACTAL_NZ; non-private formats such as NCHW are normalized to ND without interception.</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="4">561002</td>
      <td>The shape size of out is not 1.</td>
    </tr>
    <tr>
      <td>The data types of tensors in x or out are inconsistent.</td>
    </tr>
    <tr>
      <td>The dimensions of tensors in x or out exceed 8.</td>
    </tr>
    <tr>
      <td>The number of tensors in x and out is inconsistent.</td>
    </tr>
  </tbody></table>

  <!-- npu="950,960" id12 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: If the tensor list length of `x` or `out` exceeds 256, `ACLNN_ERR_PARAM_INVALID` (161002) is returned.
  <!-- end id12 -->

## aclnnForeachNorm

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
      <td>Workspace memory address on the device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size on the device, obtained by calling the first-phase API aclnnForeachNormGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor that contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream used to execute the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnForeachNorm defaults to a deterministic implementation.

## Example

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_foreach_norm.h"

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
    // Boilerplate for resource initialization.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate memory on the device.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy data from the host to the device.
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

int main() {
  // 1. (boilerplate) Initialize the device/stream. For details, see the acl API documentation.
  // Set deviceId based on the actual device.
  int32_t deviceId = 0;
  aclrtStream stream = nullptr;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Customize the construction as required by the API.
  int exitCode = 0;
  std::vector<int64_t> selfShape1 = {2, 3};
  std::vector<int64_t> selfShape2 = {1, 3};
  std::vector<int64_t> outShape1 = {1, 1};
  std::vector<int64_t> outShape2 = {1, 1};
  void* input1DeviceAddr = nullptr;
  void* input2DeviceAddr = nullptr;
  void* out1DeviceAddr = nullptr;
  void* out2DeviceAddr = nullptr;
  void* workspaceAddr = nullptr;
  aclTensor* input1 = nullptr;
  aclTensor* input2 = nullptr;
  aclScalar* alpha = nullptr;
  aclTensor* out1 = nullptr;
  aclTensor* out2 = nullptr;
  aclTensorList* tensorListInput = nullptr;
  aclTensorList* tensorListOutput = nullptr;
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  std::vector<float> input1HostData = {1, 2, 3, 4, 5, 6};
  std::vector<float> input2HostData = {7, 8, 9};
  std::vector<float> out1HostData(1, 0);
  std::vector<float> out2HostData(1, 0);
  float alphaValue = 2;
  // Create input1 aclTensor.
  ret = CreateAclTensor(input1HostData, selfShape1, &input1DeviceAddr, aclDataType::ACL_FLOAT, &input1);
  CHECK_RET(ret == ACL_SUCCESS, exitCode = ret; goto CLEANUP);
  // Create input2 aclTensor.
  ret = CreateAclTensor(input2HostData, selfShape2, &input2DeviceAddr, aclDataType::ACL_FLOAT, &input2);
  CHECK_RET(ret == ACL_SUCCESS, exitCode = ret; goto CLEANUP);
  // Create alpha aclScalar.
  alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr, exitCode = -1; goto CLEANUP);
  // Create out1 aclTensor.
  ret = CreateAclTensor(out1HostData, outShape1, &out1DeviceAddr, aclDataType::ACL_FLOAT, &out1);
  CHECK_RET(ret == ACL_SUCCESS, exitCode = ret; goto CLEANUP);
  // Create out2 aclTensor.
  ret = CreateAclTensor(out2HostData, outShape2, &out2DeviceAddr, aclDataType::ACL_FLOAT, &out2);
  CHECK_RET(ret == ACL_SUCCESS, exitCode = ret; goto CLEANUP);
  {
    std::vector<aclTensor*> tempInput{input1, input2};
    tensorListInput = aclCreateTensorList(tempInput.data(), tempInput.size());
    std::vector<aclTensor*> tempOutput{out1, out2};
    tensorListOutput = aclCreateTensorList(tempOutput.data(), tempOutput.size());
  }

  // 3. Call the CANN operator library API. Replace it with the specific API name.
  // Call the first-phase API of aclnnForeachNorm.
  ret = aclnnForeachNormGetWorkspaceSize(tensorListInput, alpha, tensorListOutput, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachNormGetWorkspaceSize failed. ERROR: %d\n", ret);
            exitCode = ret; goto CLEANUP);
  // Allocate device memory based on the workspaceSize calculated by the first-phase API.
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); exitCode = ret;
              goto CLEANUP);
  }
  // Call the second-phase API of aclnnForeachNorm.
  ret = aclnnForeachNorm(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnForeachNorm failed. ERROR: %d\n", ret); exitCode = ret;
            goto CLEANUP);

  // 4. (Boilerplate) Synchronize and wait for the task to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); exitCode = ret;
            goto CLEANUP);

  // 5. Obtain the output value and copy the result from device memory to the host. Modify the code based on the specific API definition.
  {
    auto size = GetShapeSize(outShape1);
    std::vector<float> out1Data(size, 0);
    ret = aclrtMemcpy(out1Data.data(), out1Data.size() * sizeof(out1Data[0]), out1DeviceAddr,
                      size * sizeof(out1Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
              exitCode = ret; goto CLEANUP);
    for (int64_t i = 0; i < size; i++) {
      LOG_PRINT("out1 result[%ld] is: %f\n", i, out1Data[i]);
    }
  }

  {
    auto size = GetShapeSize(outShape2);
    std::vector<float> out2Data(size, 0);
    ret = aclrtMemcpy(out2Data.data(), out2Data.size() * sizeof(out2Data[0]), out2DeviceAddr,
                      size * sizeof(out2Data[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret);
              exitCode = ret; goto CLEANUP);
    for (int64_t i = 0; i < size; i++) {
      LOG_PRINT("out2 result[%ld] is: %f\n", i, out2Data[i]);
    }
  }

CLEANUP:
  // 6. Destroy aclTensor and aclScalar. Modify the code based on the specific API definition.
  if (tensorListInput != nullptr) {
    aclDestroyTensorList(tensorListInput);
  } else {
    if (input1 != nullptr) {
      aclDestroyTensor(input1);
    }
    if (input2 != nullptr) {
      aclDestroyTensor(input2);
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

  // 7. Release device resources. Modify the code based on the specific API definition.
  if (input1DeviceAddr != nullptr) {
    aclrtFree(input1DeviceAddr);
  }
  if (input2DeviceAddr != nullptr) {
    aclrtFree(input2DeviceAddr);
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
  return exitCode;
}
```
