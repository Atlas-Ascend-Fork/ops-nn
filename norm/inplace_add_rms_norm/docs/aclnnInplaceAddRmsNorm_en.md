# aclnnInplaceAddRmsNorm

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:30:19.764Z pushedAt=2026-11-25T07:56:35.589Z nl=2 -->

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

- Description: The RMSNorm operator is a commonly used normalization operation in large models. Compared with the LayerNorm operator, it removes the part of subtracting the mean. The AddRmsNorm operator fuses the Add operator before RMSNorm to reduce data movement.
- Formula:

  $$
  x_i=x1Ref_i+x2Ref_i
  $$

  $$
  \operatorname{RmsNorm}(x_i)=\frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * gamma_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the `aclnnInplaceAddRmsNormGetWorkspaceSize` API to obtain the workspace size required for computation and the executor that includes the operator computation flow. Then call the `aclnnInplaceAddRmsNorm` API to perform computation.

```Cpp
aclnnStatus aclnnInplaceAddRmsNormGetWorkspaceSize(
  aclTensor       *x1Ref,
  aclTensor       *x2Ref,
  const aclTensor *gamma,
  double           epsilon,
  const aclTensor *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnInplaceAddRmsNorm(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnInplaceAddRmsNormGetWorkspaceSize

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
      <td>x1Ref (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Indicates the first input used for the Add computation and the final output result after normalization. They respectively correspond to `x1Ref` and `RmsNorm(x)` in the formula.</td>
      <td>Does not support null Tensor.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2Ref (aclTensor*)</td>
      <td>Input/Output</td>
      <td>Indicates the second input used for the Add computation and the result of the Add computation. They respectively correspond to `x2Ref` and `x` in the formula.</td>
      <td><ul><li>Does not support null Tensor.</li><li>The shape needs to remain consistent with `x1Ref`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the scaling factor (weight) of RmsNorm. It corresponds to `gamma` in the formula.</td>
      <td><ul><li>Does not support null Tensor.</li><li>The shape needs to remain consistent with the last few dimensions of `x1Ref`. The last few dimensions are the dimensions of `x1Ref` that need normalization.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>Indicates the value added to the denominator to ensure numerical stability. It corresponds to `epsilon` in the formula.</td>
      <td>The recommended value is 1e-6.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>rstdOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the standard deviation after normalization. It corresponds to `Rms(x)` in the formula.</td>
      <td><ul><li>Does not support null Tensor.</li><li>The number of dimensions remains consistent with `x1Ref`. The dimensions that do not need normalization (the first few dimensions after subtracting the dimension of `gamma` from the dimension of `x1Ref`) remain consistent with the corresponding dimensions of `x1Ref`. The dimensions that need normalization (the last few dimensions with the same number of dimensions as `gamma`) are all 1. Example of the relationship among the `rstdOut` shape, the `x1Ref` shape, and the `gamma` shape: if the `x1Ref` shape is (2,3,4,8) and the `gamma` shape is (8), the `rstdOut` shape is (2,3,4,1); if the `x1Ref` shape is (2,3,4,8) and the `gamma` shape is (4,8), the `rstdOut` shape is (2,3,1,1).</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size that needs to be allocated on the Device side.</td>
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
  </tbody>
  </table>

  <!-- npu="310p" id8 -->
  - <term>Atlas inference products</term>:
    - The data type of the parameters `x1Ref`, `x2Ref`, and `gamma` does not support BFLOAT16.
    - The parameter `rstdOut` is invalid in the current product usage scenario.
  <!-- end id8 -->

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
      <td>If the passed parameter is a required input, output, or required attribute and is a null pointer, 161001 is returned.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of the input or output is not within the supported range.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>The number of dimensions (rank) of the input/output does not meet the requirements in Constraints (for example, the dimensions of gamma and x1Ref that need normalization are inconsistent, or the relationship among the number of dimensions/prefix dimensions/tail dimensions of rstdOut and x1Ref and gamma does not hold). The shape relationship does not meet the requirements in Constraints (for example, the shape of x2Ref is inconsistent with that of x1Ref). The value of epsilon is a non-finite value or a negative value. Some Tensors among x1Ref, x2Ref, gamma, and rstdOut are null while the others are not.</td>
    </tr>
  </tbody></table>

## aclnnInplaceAddRmsNorm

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
      <td>The workspace size allocated on the Device side. It is obtained by the first-phase API aclnnInplaceAddRmsNormGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the Stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. (For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).)

## Constraints

- Null Tensor description:
  - Supports the use case where `x1Ref`, `x2Ref`, `gamma`, and `rstdOut` are **all** null Tensors (a shape containing 0 is not equivalent to a null pointer or a scalar). In this case, both phase APIs return success and do not perform computation (no-op), and no data is written to the output.
  <!-- npu="A3,910b,310p" id9 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>, <term>Atlas inference products</term>: Other than the all-null case above, the first-stage API returns 561002 when any dimension of an input or output is 0.
  <!-- end id9 -->
  <!-- npu="950,960" id10 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: The empty reduction scenario is supported when all non-normalization dimensions are greater than 0 and a normalization dimension is 0. In this case, `x1Ref`, `x2Ref`, and `gamma` are null Tensors (no data is written), and `rstdOut` is non-empty with all elements being NaN; when a non-normalization dimension is 0, 561002 is returned.
  <!-- end id10 -->
- Boundary value scenario description:
  - When the input is Inf, the output is Inf.
  - When the input is NaN, the output is NaN.
- Deterministic computation:
  - aclnnInplaceAddRmsNorm defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_inplace_add_rms_norm.h"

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
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId); aclFinalize(); return ret);

    return 0;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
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

    // Call the aclCreateTensor API to create aclTensor.
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId based on your actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // Handle check based on your own needs.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct inputs and outputs. Customize the construction based on the API.
    std::vector<int64_t> xShape = {2, 16};
    std::vector<int64_t> gammaShape = {16};
    std::vector<int64_t> rstdShape = {2, 1};
    void* x1RefDeviceAddr = nullptr;
    void* x2RefDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* rstdDeviceAddr = nullptr;
    aclTensor* x1Ref = nullptr;
    aclTensor* x2Ref = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* rstd = nullptr;
    std::vector<float> x1RefHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> x2RefHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                        0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> gammaHostData = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<float> rstdHostData = {1, 2};
    float epsilon = 1e-6;

    // Create the x1Ref aclTensor.
    ret = CreateAclTensor(x1RefHostData, xShape, &x1RefDeviceAddr, aclDataType::ACL_FLOAT, &x1Ref);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the x2Ref aclTensor.
    ret = CreateAclTensor(x2RefHostData, xShape, &x2RefDeviceAddr, aclDataType::ACL_FLOAT, &x2Ref);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the gamma aclTensor.
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the rstd aclTensor.
    ret = CreateAclTensor(rstdHostData, rstdShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 3. Call the CANN operator library API. Modify it to the specific API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // Call the first-phase API of aclnnInplaceAddRmsNorm.
    ret = aclnnInplaceAddRmsNormGetWorkspaceSize(x1Ref, x2Ref, gamma, epsilon, rstd, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceAddRmsNormGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnInplaceAddRmsNorm.
    ret = aclnnInplaceAddRmsNorm(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInplaceAddRmsNorm failed. ERROR: %d\n", ret); return ret);
    // 4. (Boilerplate) Synchronously wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. Obtain the output value. Copy the result on the device-side memory to the host side. Modify it based on the API definition of the specific API.
    auto size = GetShapeSize(xShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), x1RefDeviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("x1Ref result[%ld] is: %f\n", i, resultData[i]);
    }

    std::vector<float> resultData1(size, 0);
    ret = aclrtMemcpy(
        resultData1.data(), resultData1.size() * sizeof(resultData1[0]), x2RefDeviceAddr, size * sizeof(resultData1[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("x2Ref result[%ld] is: %f\n", i, resultData1[i]);
    }

    // 6. Release aclTensor and aclScalar. Modify it based on the API definition of the specific API.
    aclDestroyTensor(x1Ref);
    aclDestroyTensor(x2Ref);
    aclDestroyTensor(gamma);
    aclDestroyTensor(rstd);

    // 7. Release device resources. Modify it based on the API definition of the specific API.
    aclrtFree(x1RefDeviceAddr);
    aclrtFree(x2RefDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(rstdDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
