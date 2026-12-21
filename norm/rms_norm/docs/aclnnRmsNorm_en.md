# aclnnRmsNorm

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:33:27.652Z pushedAt=2026-11-25T07:56:35.609Z nl=2 -->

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
- <term>Atlas inference products</term>: Supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

- Description: The RmsNorm operator is a normalization operation commonly used in large models. Compared with the LayerNorm operator, it removes the part of subtracting the mean.
- Formula:

  $$
  \operatorname{RmsNorm}(x_i)=\frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * gamma_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnRmsNormGetWorkspaceSize` API to obtain the workspace size required for computation and the executor that contains the operator computation flow, and then call the `aclnnRmsNorm` API to execute the computation.

```Cpp
aclnnStatus aclnnRmsNormGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *gamma,
  double           epsilon,
  const aclTensor *yOut,
  const aclTensor *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnRmsNorm(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnRmsNormGetWorkspaceSize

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
      <td>x (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the input for the normalization computation, corresponding to `x` in the formula.</td>
      <td>Supports empty tensor.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the scaling factor (weight) for the normalization computation, corresponding to `gamma` in the formula.</td>
      <td>The shape must satisfy gamma_shape = x_shape[n:], where n ranges from 0 to x_shape.dims()-1. When n = 0, gamma has the same shape as x, which is equivalent to normalizing all axes. At this point, the number of valid elements in rstdOut is 1.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>Indicates the value added to the mean square (the mean of squared `x`) to avoid division by zero, corresponding to `epsilon` in the formula.</td>
      <td>The default value is 1e-6. This parameter is actually carried with FLOAT32 precision: values whose absolute value is less than about 1.4e-45 underflow to ±0 (at this point the behavior is consistent with passing in 0.0), and values whose absolute value is between about 1.4e-45 and about 1.18e-38 are carried as subnormal numbers (non-zero, with reduced precision).</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the final output after normalization, corresponding to `RmsNorm(x)` in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The shape remains consistent with the shape of the input parameter `x`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>rstdOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the reciprocal of the root mean square (RMS) after normalization, used for the normalization operation, corresponding to the reciprocal of `Rms(x)` in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The number of dimensions remains consistent with `x`. The dimensions that do not need norm remain consistent with the corresponding dimensions of `x`, and the dimensions that need norm (the last several dimensions with the same number of dimensions as `gamma`) are all 1. Example of the relationship among rstdOut shape, x shape, and gamma shape: if x shape is (2, 3, 4, 8) and gamma shape is (8), rstdOut shape is (2, 3, 4, 1); if x shape is (2, 3, 4, 8) and gamma shape is (4, 8), rstdOut shape is (2, 3, 1, 1).</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size that the user needs to allocate on the Device side.</td>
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

  <!-- npu="950" id14 -->
  - <term>Ascend 950PR&950DT products</term>: support negative epsilon. If the mean square value of a normalization group plus epsilon is negative, rstdOut and all yOut elements in that group are NaN; if the sum is greater than or equal to 0, the outputs are computed according to the formula.
  <!-- end id14 -->
  <!-- npu="960,A3,910b,310p" id15 -->
  - <term>Ascend 960DT products</term>, <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, <term>Atlas inference products</term>: epsilon must be greater than or equal to 0.
  <!-- end id15 -->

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
      <td>If the passed-in parameter is a required input, output, or required attribute and is a null pointer, 161001 is returned.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of the input or output is not within the supported range.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>The parameter does not satisfy the requirements in the parameter description.</td>
    </tr>
  </tbody></table>

## aclnnRmsNorm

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
      <td>The workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnRmsNormGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Empty tensor description:

  On the premise that the input constraints of the corresponding product are satisfied, when the product of the sizes of each dimension in the non-normalization dimension is 0, both `yOut` and `rstdOut` are empty tensors. When there is no non-normalization dimension, the product of its dimension sizes is calculated as 1.

- Deterministic computation:
  - aclnnRmsNorm defaults to a deterministic implementation.

<!-- npu="950,960" id8 -->
- <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:

  - `gamma` supports empty tensor.
  - When the product of the sizes of each dimension in the normalization dimension is 0 and the product of the sizes of each dimension in the non-normalization dimension is greater than 0, `x`, `gamma`, and `yOut` are empty tensors, while `rstdOut` is non-empty and each element is NaN.
  - When `x` is an empty tensor, the shape of `rstdOut` allows omitting all normalization dimensions and retaining only the non-normalization dimensions. For example, when the shape of `x` is `(2, 3, 0, 4)` and the shape of `gamma` is `(0, 4)`, the shape of `rstdOut` can be `(2, 3, 1, 1)` or `(2, 3)`.
  - When `x` is an empty tensor and normalization covers all its dimensions, the `rstdOut` after omission is a 0-dimensional scalar containing one FLOAT32 element, with shape `()`, not an empty tensor. For example, when the shapes of `x` and `gamma` are both `(0,)`, the shape of `rstdOut` can be `(1,)` or `()`.
  - The `rstdOut` after omitting the normalization dimensions is equivalent to reshaping the result that retains the normalization dimensions into the shape after omission, with element values (including NaN) remaining unchanged.
  - When the input is Inf, the output is Inf. When the input is NaN, the output is NaN.
<!-- end id8 -->

<!-- npu="A3" id9 -->
- <term>Atlas A3 products</term>:

  - `gamma` does not support empty tensor.
  - When the input is Inf, the output is Inf. When the input is NaN, the output is NaN.
<!-- end id9 -->

<!-- npu="910b" id10 -->
- <term>Atlas A2 products</term>:

  - `gamma` does not support empty tensor.
  - When the input is Inf, the output is Inf. When the input is NaN, the output is NaN.
<!-- end id10 -->

<!-- npu="310p" id11 -->
- <term>Atlas inference products</term>:

  - `gamma` does not support empty tensor.
  - The data type of the parameters `x`, `gamma`, and `yOut` does not support BFLOAT16.
  - The total data amount of the normalization dimension (that is, the product of the sizes of each dimension of `gamma` × the number of bytes of a single element) must be greater than or equal to 32 Bytes.
  - The input does not support Inf and NaN.
<!-- end id11 -->

- Supported data types by platform:

  The following combinations correspond to the data types of `x`, `gamma`, `yOut`, and `rstdOut` in order.

  <!-- npu="950,960,A3,910b" id12 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:

    - FLOAT16, FLOAT32, FLOAT16, FLOAT32.
    - BFLOAT16, FLOAT32, BFLOAT16, FLOAT32.
    - FLOAT16, FLOAT16, FLOAT16, FLOAT32.
    - BFLOAT16, BFLOAT16, BFLOAT16, FLOAT32.
    - FLOAT32, FLOAT32, FLOAT32, FLOAT32.
  <!-- end id12 -->

  <!-- npu="310p" id13 -->
  - <term>Atlas inference products</term>:

    - FLOAT16, FLOAT16, FLOAT16, FLOAT32.
    - FLOAT32, FLOAT32, FLOAT32, FLOAT32.
  <!-- end id13 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_rms_norm.h"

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
    // Boilerplate: initialize resources.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); aclrtResetDevice(deviceId);
              aclFinalize(); return ret);

    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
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

    // Call the aclCreateTensor API to create aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. Refer to the acl API manual.
    // Fill in deviceId based on your own actual device.
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    void* workspaceAddr = nullptr;
    std::vector<float> resultData;
    int64_t size = 0;
    auto ret = Init(deviceId, &stream);
    // Handle check based on your own needs.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct the input and output. Custom construction is needed based on the API definition.
    std::vector<int64_t> xShape = {2, 16};
    std::vector<int64_t> gammaShape = {16};
    std::vector<int64_t> yShape = {2, 16};
    std::vector<int64_t> rstdShape = {2, 1};
    void* xDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* rstdDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* y = nullptr;
    aclTensor* rstd = nullptr;
    std::vector<float> xHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                    0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> gammaHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> yHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                    0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> rstdHostData = {1, 2};
    double epsilon = 1e-6;

    // Create the x aclTensor.
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    // Create the gamma aclTensor.
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    // Create the y aclTensor.
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr, aclDataType::ACL_FLOAT, &y);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    // Create the rstd aclTensor.
    ret = CreateAclTensor(rstdHostData, rstdShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    // 3. Call the CANN operator library API. Modify it to the specific API.
    // Call the first-phase API of aclnnRmsNorm.
    ret = aclnnRmsNormGetWorkspaceSize(x, gamma, epsilon, y, rstd, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRmsNormGetWorkspaceSize failed. ERROR: %d\n", ret); goto cleanup);
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
    }
    // Call the second-phase API of aclnnRmsNorm.
    ret = aclnnRmsNorm(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnRmsNorm failed. ERROR: %d\n", ret); goto cleanup);
    // 4. (Boilerplate) Synchronously wait for the task execution to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto cleanup);
    // 5. Obtain the output value and copy the result on the device-side memory to the host side. Modify it based on the API definition of the specific API.
    size = GetShapeSize(yShape);
    resultData.assign(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), yDeviceAddr, size * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto cleanup);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

cleanup:
    // 6. Release aclTensor and aclScalar. Modify it based on the API definition of the specific API.
    aclDestroyTensor(x);
    aclDestroyTensor(gamma);
    aclDestroyTensor(y);
    aclDestroyTensor(rstd);

    // 7. Release device resources. Modify it based on the API definition of the specific API.
    aclrtFree(xDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(rstdDeviceAddr);
    if (workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
```
