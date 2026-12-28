# aclnnBatchNormElemt

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:27:48.428Z pushedAt=2026-11-25T07:56:35.571Z nl=2 -->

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

- Description: Uses the global mean and the reciprocal of the standard deviation as operator inputs to perform BatchNorm computation on x. This operator is an element-wise BatchNorm operation function used to normalize input data in certain specific use cases. Compared with [aclnnBatchNorm](../../batch_norm_v3/docs/aclnnBatchNorm.md), aclnnBatchNormElemt may be adjusted for specific hardware or optimization requirements.

- Formula:

  <!-- npu="950" id7 -->
  - <term>Ascend 950PR&950DT products</term>:

    $$
    y = (x-E[x]) * invstd * weight + bias
    $$

    Where:

    - E[x] denotes the mean of x.
    - invstd indicates the reciprocal of the standard deviation of x, and directly participates in computation as a multiplier (semantically corresponding to $\frac{1}{\sqrt{Var(x)+eps}}$).
    - eps is a reserved parameter for compatibility and does not participate in computation (historically, eps participated in the inverse solution of variance, which posed numerical risks when eps was a large value, NaN, or ±inf).
  <!-- end id7 -->
  <!-- npu="A3,910b,910" id8 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, and <term>Atlas training products</term>:

    $$
    y = \frac{(x-E[x])}{\sqrt{Var(x)+ eps}} * weight + bias
    $$

    The relationship between standard deviation and variance is as follows:

    $$
    \frac{1}{S} = \frac{1}{\sqrt{Var(x) + eps}}
    $$

    Where:

    - E[x] denotes the mean of x.
    - Var(x) denotes the variance of x.
    - S denotes the standard deviation of x.
  <!-- end id8 -->

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnBatchNormElemtGetWorkspaceSize" API to obtain the input parameters and compute the required workspace size according to the process, and then call the "aclnnBatchNormElemt" API to execute the computation.

```Cpp
aclnnStatus aclnnBatchNormElemtGetWorkspaceSize(
  const aclTensor* input,
  const aclTensor* weight,
  const aclTensor* bias,
  aclTensor*       mean,
  aclTensor*       invstd,
  double           eps,
  aclTensor*       output,
  uint64_t*        workspaceSize,
  aclOpExecutor**  executor)
```

```Cpp
aclnnStatus aclnnBatchNormElemt(
  void                *workspace,
  uint64_t             workspaceSize,
  aclOpExecutor       *executor,
  const aclrtStream    stream)
```

## aclnnBatchNormElemtGetWorkspaceSize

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
      <td>input (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the input for BatchNorm computation, corresponding to `x` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>Supported shapes and formats: 2D (corresponding format is NC), 3D (corresponding format is NCL), 4D (corresponding format is NCHW or NHWC), 5D (corresponding format is NCDHW or NDHWC), 6-8D (corresponding format is ND, where the 2nd dimension is fixed to the channel axis). For the applicable products, channel position, and dimension requirements of NHWC/NDHWC, see Constraints.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NC, NCL, NCHW, NCDHW, ND, NHWC, NDHWC</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weight (aclTensor*)</td>
      <td>Input</td>
      <td>Optional input. Indicates the weight tensor for BatchNorm computation, corresponding to `weight` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type remains consistent with the data type of `input` (some products allow the statistic to be FLOAT16/BFLOAT16, which is internally uniformly computed as FLOAT32; see Constraints).</li><li>The shape length is equal to the channel axis length of the input parameter `input`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>bias (aclTensor*)</td>
      <td>Input</td>
      <td>Optional input. Indicates the bias tensor for BatchNorm computation, corresponding to `bias` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type remains consistent with the data type of `input` (some products allow the statistic to be FLOAT16/BFLOAT16, which is internally uniformly computed as FLOAT32; see Constraints).</li><li>The shape length is equal to the channel axis length of the input parameter `input`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mean (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the mean of the input data, corresponding to `E[x]` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type remains consistent with the data type of `input` (some products allow the statistic to be FLOAT16/BFLOAT16, which is internally uniformly computed as FLOAT32; see Constraints).</li><li>The shape length is equal to the channel axis length of the input parameter `input`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>invstd (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the reciprocal of the standard deviation of the input data, and participates in computation (see Formula).</td>
      <td><ul><li>Supports empty tensors.</li><li>Supports the use case where all element values are greater than 0.</li><li>The data type remains consistent with the data type of `input` (some products allow the statistic to be FLOAT16/BFLOAT16, which is internally uniformly computed as FLOAT32; see Constraints).</li><li>The shape length is equal to the channel axis length of the input parameter `input`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>eps (double)</td>
      <td>Input</td>
      <td>Indicates the value added to the variance to avoid division by zero, corresponding to `eps` in the formula.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>output (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the final output result, corresponding to `y` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type and shape remain consistent with the data type and shape of the input `input`.</li><li>The shape is the same as the shape of the input parameter `input`. Supported shapes and formats: 2D (corresponding format is NC), 3D (corresponding format is NCL), 4D (corresponding format is NCHW or NHWC), 5D (corresponding format is NCDHW or NDHWC), 6-8D (corresponding format is ND, where the 2nd dimension is fixed to the channel axis). For the applicable products, channel position, and dimension requirements of NHWC/NDHWC, see Constraints.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>NC, NCL, NCHW, NCDHW, ND, NHWC, NDHWC</td>
      <td>2-8</td>
      <td>√</td>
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
      <td>Returns the op executor, which includes the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="910" id9 -->
  - <term>Atlas training products</term>: The data types of parameters `input`, `weight`, `bias`, `mean`, `invstd`, and `output` do not support BFLOAT16.
  <!-- end id9 -->

- **Return Value**

  aclnnStatus: Return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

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
      <td>The passed required pointer-type input parameter is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="10">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="10">161002</td>
      <td>The data types of input, output, weight, bias, mean, and invstd are not within the supported range.</td>
    </tr>
    <tr>
      <td>The data format of the input and output data is not within the supported range.</td>
    </tr>
    <tr>
      <td>The shape of the input and output data is not within the supported range.</td>
    </tr>
    <tr>
      <td>Empty tensors with an input C axis of 0 are not supported.</td>
    </tr>
    <tr>
      <td>The dimension of mean/invstd is not one-dimensional, or the shape is not equal to the length of the input C axis.</td>
    </tr>
    <tr>
      <td>When weight is not empty, the dimension of weight is not one-dimensional, or the shape is not equal to the length of the input C axis.</td>
    </tr>
    <tr>
      <td>When bias is not empty, the dimension of bias is not one-dimensional, or the shape is not equal to the length of the input C axis.</td>
    </tr>
    <tr>
      <td>The data format of input and output is inconsistent.</td>
    </tr>
    <tr>
      <td>The data type of output and input is inconsistent; the data type of weight, bias, mean, and invstd is inconsistent with the data type of input (allowed on some products; see Constraints).</td>
    </tr>
    <tr>
      <td>The shape of input and output is inconsistent.</td>
    </tr>
  </tbody></table>

## aclnnBatchNormElemt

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
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnBatchNormElemtGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: Return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Data format and channel position:

  <!-- npu="950" id10 -->
  - <term>Ascend 950PR&950DT products</term>: 5D input supports NDHWC, and 4D input supports NHWC. For these two storage formats, the channel is the last dimension. NDHWC accepts only 5D, and NHWC accepts only 4D. Other dimension combinations (such as 6D NDHWC) are rejected during parameter validation. For other formats, the channel is the 2nd dimension.
  <!-- end id10 -->
  <!-- npu="A3,910b,910" id11 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, and <term>Atlas training products</term>: The channel axis is fixed to the 2nd dimension, regardless of the storage format.
  <!-- end id11 -->

- eps and invstd values:

  <!-- npu="950" id12 -->
  - <term>Ascend 950PR&950DT products</term>: eps is a reserved parameter for compatibility and does not participate in computation. Any value does not affect the output. The invstd element value can be 0 or negative: when it is 0, the output is bias; when it is negative, it participates in computation according to the sign semantics.
  <!-- end id12 -->

- Statistic data type:

  <!-- npu="950" id13 -->
  - <term>Ascend 950PR&950DT products</term>: weight/bias/mean/invstd are allowed to be FLOAT16 or BFLOAT16 types different from input, and are internally uniformly computed as FLOAT32 without reporting an error.
  <!-- end id13 -->

- Deterministic computation:

  <!-- npu="A3,910b,910" id14 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, and <term>Atlas training products</term>: aclnnBatchNormElemt defaults to a non-deterministic implementation. You can enable deterministic computation through aclrtSetSysParamOpt.
  <!-- end id14 -->
  <!-- npu="950" id15 -->
  - <term>Ascend 950PR&950DT products</term>: aclnnBatchNormElemt defaults to a deterministic implementation.
  <!-- end id15 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_batch_norm_elemt.h"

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

int Init(int32_t deviceId, aclrtStream* stream)
{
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
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate Device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // Call aclrtMemcpy to copy the Host-side data to the Device-side memory.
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
    // Fill in deviceId based on your own actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // check: process as needed.
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct the input and output. Custom construction is needed based on the API definition.
    std::vector<int64_t> inputShape = {2, 4, 2};
    std::vector<int64_t> meanShape = {4};
    std::vector<int64_t> invstdShape = {4};
    std::vector<int64_t> outShape = {2, 4, 2};
    double eps = 1e-2;
    void* inputDeviceAddr = nullptr;
    void* meanDeviceAddr = nullptr;
    void* invstdDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* input = nullptr;
    aclTensor* mean = nullptr;
    aclTensor* invstd = nullptr;
    aclTensor* out = nullptr;
    std::vector<float> inputHostData = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    std::vector<float> meanHostData = {1, 2, 3, 4};
    std::vector<float> invstdHostData = {5, 6, 7, 8};
    std::vector<float> outHostData(16, 0);
    // Create the input aclTensor.
    ret = CreateAclTensor(inputHostData, inputShape, &inputDeviceAddr, aclDataType::ACL_FLOAT, &input);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the mean aclTensor.
    ret = CreateAclTensor(meanHostData, meanShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &mean);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the invstd aclTensor.
    ret = CreateAclTensor(invstdHostData, invstdShape, &invstdDeviceAddr, aclDataType::ACL_FLOAT, &invstd);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the out aclTensor.
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // Example of calling the aclnnBatchNormElemt API.
    // 3. Call the CANN operator library API. Modify it to the specific API name.
    // Call the first-phase API of aclnnBatchNormElemt.
    ret =
        aclnnBatchNormElemtGetWorkspaceSize(input, nullptr, nullptr, mean, invstd, eps, out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBatchNormElemtGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnBatchNormElemt.
    ret = aclnnBatchNormElemt(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnBatchNormElemt failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronously wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output value and copy the result on the Device-side memory to the Host side. Modify it based on the specific API definition.
    auto size = GetShapeSize(outShape);
    std::vector<float> resultData(size, 0);
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
    }

    // 6. Release aclTensor and aclScalar. Modify it based on the specific API definition.
    aclDestroyTensor(input);
    aclDestroyTensor(mean);
    aclDestroyTensor(invstd);
    aclDestroyTensor(out);

    // 7. Release Device resources. Modify it based on the specific API definition.
    aclrtFree(inputDeviceAddr);
    aclrtFree(meanDeviceAddr);
    aclrtFree(invstdDeviceAddr);
    aclrtFree(outDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
