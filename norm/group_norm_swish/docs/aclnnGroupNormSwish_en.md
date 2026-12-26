# aclnnGroupNormSwish

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:29:10.169Z pushedAt=2026-11-25T07:56:35.583Z nl=2 -->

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
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->
- <term>KirinX90 processor series products</term>: Supported
- <term>Kirin9030 processor series products</term>: Supported

## Function

- Description: Computes the group normalization result out, mean meanOut, reciprocal of standard deviation rstdOut, and the Swish output of the input x.
- Formula:
  - **GroupNorm:**

    Let $E[x] = \bar{x}$ represent the mean of $x$, and $Var[x] = \frac{1}{n} * \sum_{i=1}^n(x_i - E[x])^2$ represent the variance of $x$, then

    $$
    \left\{
    \begin{array} {rcl}
    yOut& &= \frac{x - E[x]}{\sqrt{Var[x] + eps}} * \gamma + \beta \\
    meanOut& &= E[x]\\
    rstdOut& &= \frac{1}{\sqrt{Var[x] + eps}}\\
    \end{array}
    \right.
    $$

  - **Swish:**

    $$
    yOut = \frac{x}{1+e^{-scale * x}}
    $$

    When activateSwish is True, Swish is calculated. In this case, x in the Swish formula is the out obtained by the GroupNorm formula.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnGroupNormSwishGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation flow, and then call the "aclnnGroupNormSwish" API to execute the computation.

```c++
aclnnStatus aclnnGroupNormSwishGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *gamma,
    const aclTensor *beta,
    int64_t          numGroups,
    char            *dataFormatOptional,
    double           eps,
    bool             activateSwish,
    double           swishScale,
    const aclTensor *yOut,
    const aclTensor *meanOut,
    const aclTensor *rstdOut,
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor)
```

```c++
aclnnStatus aclnnGroupNormSwish(
    void *         workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream)
```

## aclnnGroupNormSwishGetWorkspaceSize

- **Parameters**
    <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
      <col style="width: 220px">
      <col style="width: 120px">
      <col style="width: 187px">
      <col style="width: 387px">
      <col style="width: 187px">
      <col style="width: 187px">
      <col style="width: 187px">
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
       <td>Target tensor to be group-normalized, which is x in the yOut Formula.</td>
       <td><ul><li>Empty tensors are not supported.</li><li>Dimensions from 2D to 8D are supported. The 0th dimension is N and the 1st dimension is C. The 0th and 1st dimensions of x must be greater than 0, and the 1st dimension must be divisible by group.</li></ul></td>
       <td>FLOAT16, FLOAT, BFLOAT16</td>
       <td>ND</td>
       <td>2-8</td>
       <td>√</td>
      </tr>
      <tr>
       <td>gamma (aclTensor*)</td>
       <td>Input</td>
       <td>The gamma parameter in group normalization, which is γ in the yOut Formula.</td>
       <td><ul><li>Empty tensors are not supported.</li><li>The number of elements must match the 1st dimension of input x. The data types of gamma and beta must be consistent, and the data type must be the same as x or FLOAT.</li></ul></td>
       <td>FLOAT16, FLOAT, BFLOAT16</td>
       <td>ND</td>
       <td>1</td>
       <td>√</td>
      </tr>
      <tr>
       <td>beta (aclTensor*)</td>
       <td>Input</td>
       <td>The beta parameter in group normalization, which is β in the yOut Formula.</td>
       <td><ul><li>Empty tensors are not supported.</li><li>The number of elements must match the 1st dimension of input x. The data types of gamma and beta must be consistent, and the data type must be the same as x or FLOAT.</li></ul></td>
       <td>FLOAT16, FLOAT, BFLOAT16</td>
       <td>ND</td>
       <td>1</td>
       <td>√</td>
      </tr>
      <tr>
       <td>numGroups (int64_t)</td>
       <td>Input</td>
       <td>The C dimension of input x is divided into group groups.</td>
       <td>group must be greater than 0.</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
      </tr>
      <tr>
       <td>dataFormatOptional (char*)</td>
       <td>Input</td>
       <td>Data format.</td>
       <td>Only NCHW is supported. The 0th dimension is N and the 1st dimension is C.</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
      </tr>
      <tr>
       <td>eps (double)</td>
       <td>Input</td>
       <td>Offset to prevent division by zero, which is the eps value in the yOut and rstdOut Formulas.</td>
       <td>Recommended value: 1e-5. After conversion to float, it must be a finite value and not less than 0. Positive zero and negative zero are allowed.</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
      </tr>
      <tr>
       <td>activateSwish (bool)</td>
       <td>Input</td>
       <td>Whether swish computation is supported.</td>
       <td>If set to true, swish computation continues after groupnorm computation.</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
      </tr>
      <tr>
       <td>swishScale (double)</td>
       <td>Input</td>
       <td>The scale value for Swish computation.</td>
       <td>Recommended value: 1.0. When activateSwish is true, it must be a finite value after conversion to float.</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
       <td>-</td>
      </tr>
      <tr>
       <td>yOut (aclTensor*)</td>
       <td>Output</td>
       <td>Group normalization result.</td>
       <td>The data type and shape are the same as x.</td>
       <td>FLOAT16, FLOAT, BFLOAT16</td>
       <td>ND</td>
       <td>2-8</td>
       <td>x</td>
      </tr>
      <tr>
       <td>meanOut (aclTensor*)</td>
       <td>Output</td>
       <td>meanOut in the Formula.</td>
       <td>The data type is the same as gamma, and the shape is (N, numGroups), where N indicates the size of the 0th dimension of x, and numGroups is the compute input, indicating that the 1st dimension of input x is divided into group groups.</td>
       <td>FLOAT16, FLOAT, BFLOAT16</td>
       <td>ND</td>
       <td>2</td>
       <td>x</td>
      </tr>
      <tr>
       <td>rstdOut (aclTensor*)</td>
       <td>Output</td>
       <td>Reciprocal of the standard deviation of x after grouping.</td>
       <td>The data type is the same as gamma, and the shape is (N, numGroups), where N indicates the size of the 0th dimension of x, and numGroups is the compute input, indicating that the 1st dimension of input x is divided into group groups.</td>
       <td>FLOAT16, FLOAT, BFLOAT16</td>
       <td>ND</td>
       <td>2</td>
       <td>x</td>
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

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1155px"><colgroup>
  <col style="width: 253px">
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
      <td>When the passed x, gamma, beta, yOut, meanOut, or rstdOut is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="2">161002</td>
      <td>The data type of x, gamma, beta, yOut, meanOut, or rstdOut is not within the supported range.</td>
    </tr>
    <tr>
      <td>The data type combination of the input and output parameters does not meet the support requirement. gamma and beta must be consistent, and must be the same as x or FLOAT. yOut must be consistent with x, and meanOut and rstdOut must be consistent with gamma.</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="8">561002</td>
      <td>The dimension of the input or output parameter is not within the supported range.</td>
    </tr>
    <tr>
      <td>The shapes of the input and output parameters are inconsistent.</td>
    </tr>
    <tr>
      <td>The 0th or 1st dimension of x is 0, which does not meet the requirement.</td>
    </tr>
    <tr>
      <td>The 1st dimension (C) of x cannot be divided by numGroups.</td>
    </tr>
    <tr>
      <td>numGroups is less than or equal to 0.</td>
    </tr>
    <tr>
      <td>After conversion to float, eps becomes a non-finite value (NaN or Inf) or is less than 0.</td>
    </tr>
    <tr>
      <td>When activateSwish is true, swishScale becomes a non-finite value (NaN or Inf) after conversion to float.</td>
    </tr>
    <tr>
      <td>dataFormatOptional is not NCHW.</td>
    </tr>
  </tbody></table>

## aclnnGroupNormSwish

- **Parameters**
  <table>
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
       <td>Workspace memory address allocated on the Device side.</td>
      </tr>
      <tr>
       <td>workspaceSize</td>
       <td>Input</td>
       <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnGroupNormSwishGetWorkspaceSize.</td>
      </tr>
      <tr>
       <td>executor</td>
       <td>Input</td>
       <td>Op executor, which includes the operator computation flow.</td>
      </tr>
      <tr>
       <td>stream</td>
       <td>Input</td>
       <td>Stream that specifies the task to be executed.</td>
      </tr>
  </tbody></table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Data Format
  - Use the ND format as specified in the parameter table. This API does not guarantee to return an error for all non-ND format input parameters. A successful return does not mean that the format is supported.
- <term>KirinX90 processor series products</term> and <term>Kirin9030 processor series products</term>: the data types of all inputs and outputs do not support BFLOAT16.
- Deterministic computation
  - aclnnGroupNormSwish defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_group_norm_swish.h"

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
  // Boilerplate: initialize resources.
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

  // Call aclCreateTensor to create an aclTensor.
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
  // Handle check based on your needs.
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  // 2. Construct inputs and outputs. Custom construction is required based on the API.
  std::vector<int64_t> xShape = {2, 3, 4};
  std::vector<int64_t> gammaShape = {3};
  std::vector<int64_t> betaShape = {3};
  std::vector<int64_t> outShape = {2, 3, 4};
  std::vector<int64_t> meanOutShape = {2, 1};
  std::vector<int64_t> rstdOutShape = {2, 1};
  void* xDeviceAddr = nullptr;
  void* gammaDeviceAddr = nullptr;
  void* betaDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  void* meanOutDeviceAddr = nullptr;
  void* rstdOutDeviceAddr = nullptr;
  aclTensor* x = nullptr;
  aclTensor* gamma = nullptr;
  aclTensor* beta = nullptr;
  aclTensor* yOut = nullptr;
  aclTensor* meanOut = nullptr;
  aclTensor* rstdOut = nullptr;
  std::vector<float> xHostData = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
                                     13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  std::vector<float> gammaHostData = {2.0, 2, 2};
  std::vector<float> betaHostData = {2.0, 2, 2};
  std::vector<float> outHostData = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
                                    13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
  std::vector<float> meanOutHostData = {2.0, 2};
  std::vector<float> rstdOutHostData = {2.0, 2};

  int64_t numGroups = 1;
  double eps = 1e-5;
  bool activateSwish = true;
  double scale = 1.0;
  char* dataFormatOptional = "NCHW";
  // Create the x aclTensor.
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the gamma aclTensor.
  ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the beta aclTensor.
  ret = CreateAclTensor(betaHostData, betaShape, &betaDeviceAddr, aclDataType::ACL_FLOAT, &beta);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the out aclTensor.
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &yOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the meanOut aclTensor.
  ret = CreateAclTensor(meanOutHostData, meanOutShape, &meanOutDeviceAddr, aclDataType::ACL_FLOAT, &meanOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the rstdOut aclTensor.
  ret = CreateAclTensor(rstdOutHostData, rstdOutShape, &rstdOutDeviceAddr, aclDataType::ACL_FLOAT, &rstdOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the CANN operator library API. Modify it to the specific API.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnGroupNormSwish.
  ret = aclnnGroupNormSwishGetWorkspaceSize(x, gamma, beta, numGroups, dataFormatOptional, eps, activateSwish, scale, yOut, meanOut, rstdOut, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupNormSwishGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret;);
  }
  // Call the second-phase API of aclnnGroupNormSwish.
  ret = aclnnGroupNormSwish(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupNormSwish failed. ERROR: %d\n", ret); return ret);
  // 4. (Boilerplate) Synchronize and wait for the task to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  // 5. Obtain the output value and copy the result from the device-side memory to the host side. Modify it based on the specific API definition.
  auto size = GetShapeSize(outShape);
  std::vector<float> outResultData(size, 0);
  ret = aclrtMemcpy(outResultData.data(), outResultData.size() * sizeof(outResultData[0]), outDeviceAddr, size * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("outResultData[%ld] is: %f\n", i, outResultData[i]);
  }

  size = GetShapeSize(meanOutShape);
  std::vector<float> meanResultData(size, 0);
  ret = aclrtMemcpy(meanResultData.data(), meanResultData.size() * sizeof(meanResultData[0]), meanOutDeviceAddr, size * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("meanResultData[%ld] is: %f\n", i, meanResultData[i]);
  }

  size = GetShapeSize(rstdOutShape);
  std::vector<float> rstdResultData(size, 0);
  ret = aclrtMemcpy(rstdResultData.data(), rstdResultData.size() * sizeof(rstdResultData[0]), rstdOutDeviceAddr, size * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("rstdResultData[%ld] is: %f\n", i, rstdResultData[i]);
  }

  // 6. Release aclTensor and aclScalar. Modify it based on the specific API definition.
  aclDestroyTensor(x);
  aclDestroyTensor(gamma);
  aclDestroyTensor(beta);
  aclDestroyTensor(yOut);
  aclDestroyTensor(meanOut);
  aclDestroyTensor(rstdOut);

  // 7. Release device resources. Modify it based on the specific API definition.
  aclrtFree(xDeviceAddr);
  aclrtFree(gammaDeviceAddr);
  aclrtFree(betaDeviceAddr);
  aclrtFree(outDeviceAddr);
  aclrtFree(meanOutDeviceAddr);
  aclrtFree(rstdOutDeviceAddr);

  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
