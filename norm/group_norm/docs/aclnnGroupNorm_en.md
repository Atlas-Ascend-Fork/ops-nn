# aclnnGroupNorm

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:28:00.210Z pushedAt=2026-11-25T07:56:35.575Z nl=2 -->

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
- <term>Atlas training products</term>: Supported
<!-- end id7 -->

## Function

- Description: Computes the group normalization result out, mean meanOut, and reciprocal of standard deviation rstdOut for the input self.
- Formula:

  Let $x=self$, where $E[x] = \bar{x}$ denotes the mean of $x$, and $Var[x] = \frac{1}{n} * \sum_{i=1}^n(x_i - E[x])^2$ denotes the population variance of $x$. Then

  $$
  out = \frac{x - E[x]}{\sqrt{Var[x] + eps}} * \gamma + \beta
  $$

  $$
  meanOut = E[x]
  $$

  $$
  rstdOut = \frac{1}{\sqrt{Var[x] + eps}}
  $$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call `aclnnGroupNormGetWorkspaceSize` to obtain the workspace size required for computation and the executor that contains the operator computation process. Then call `aclnnGroupNorm` to perform the computation.

```Cpp
aclnnStatus aclnnGroupNormGetWorkspaceSize(
  const aclTensor *self,
  const aclTensor *gamma,
  const aclTensor *beta,
  int64_t          N,
  int64_t          C,
  int64_t          HxW,
  int64_t          group,
  double           eps,
  aclTensor       *out,
  aclTensor       *meanOut,
  aclTensor       *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnGroupNorm(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnGroupNormGetWorkspaceSize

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
      <td>self (aclTensor*)</td>
      <td>Input</td>
      <td>The input for normalization computation, corresponding to `x` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (aclTensor*)</td>
      <td>Input</td>
      <td>The scaling factor (weight) for normalization computation, corresponding to `γ` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>Optional input: a null pointer is allowed, in which case γ=1 is used.</li><li>The data type is the same as self.</li><li>The number of elements must be the same as C.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta (aclTensor*)</td>
      <td>Input</td>
      <td>The offset for normalization computation, corresponding to `β` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>Optional input: a null pointer is allowed, in which case β=0 is used.</li><li>The data type is the same as self.</li><li>The number of elements must be the same as C.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>N (int64_t)</td>
      <td>Input</td>
      <td>The spatial size of the input self in the N dimension.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>C (int64_t)</td>
      <td>Input</td>
      <td>The spatial size of the input self in the C dimension.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>HxW (int64_t)</td>
      <td>Input</td>
      <td>The spatial size of the input self in dimensions other than N and C.</td>
      <td><ul><li>If there are no other dimensions, the value is 1.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>group (int64_t)</td>
      <td>Input</td>
      <td>Divides the C dimension of the input self into group groups.</td>
      <td><ul><li>group must be greater than 0.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>eps (double)</td>
      <td>Input</td>
      <td>The `eps` value in the formulas of out and rstdOut, added to the denominator for numerical stability.</td>
      <td><ul><li>Must be greater than 0. To maintain precision, eps must be greater than or equal to 1e-5.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>The result of normalization computation, corresponding to `out` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type and shape are the same as self.</li><li>The data format is the same as self.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>meanOut (aclTensor*)</td>
      <td>Output</td>
      <td>The mean after normalization, corresponding to `meanOut` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type is the same as self.</li><li>The shape is (N, group).</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rstdOut (aclTensor*)</td>
      <td>Output</td>
      <td>The reciprocal of the standard deviation after normalization, corresponding to `rstdOut` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The data type is the same as self.</li><li>The shape is (N, group).</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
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
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="910,310p" id8 -->
  - <term>Atlas training products</term>, <term>Atlas inference products</term>:

    The data types of the `self`, `gamma`, `beta`, `out`, `meanOut`, and `rstdOut` parameters do not support BFLOAT16.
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
      <td>A required input, output, or required attribute is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="15">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="15">161002</td>
      <td>The data type of self, gamma, beta, out, meanOut, or rstdOut is not in the supported range.</td>
    </tr>
    <tr>
      <td>The data type of gamma, beta, out, meanOut, or rstdOut differs from that of self.</td>
    </tr>
    <tr>
      <td>The dimension of self is less than 2 or greater than 8.</td>
    </tr>
    <tr>
      <td>group is not greater than 0.</td>
    </tr>
    <tr>
      <td>C is not divisible by group.</td>
    </tr>
    <tr>
      <td>eps is not greater than 0.</td>
    </tr>
    <tr>
      <td>The shape of out differs from that of x.</td>
    </tr>
    <tr>
      <td>The shape of meanOut or rstdOut is not (N, group).</td>
    </tr>
    <tr>
      <td>The spatial size of self in the N dimension is not equal to N.</td>
    </tr>
    <tr>
      <td>The spatial size of self in the C dimension is not equal to C.</td>
    </tr>
    <tr>
      <td>The product of the sizes of the third and subsequent dimensions of self is not equal to HxW (when self is 2D, HxW must be 1).</td>
    </tr>
    <tr>
      <td>The number of elements of self is not equal to N*C*HxW.</td>
    </tr>
    <tr>
      <td>gamma is not 1D or its number of elements is not equal to C.</td>
    </tr>
    <tr>
      <td>beta is not 1D or its number of elements is not equal to C.</td>
    </tr>
    <tr>
      <td>The formats of self and out differ.</td>
    </tr>
  </tbody></table>

## aclnnGroupNorm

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
      <td>The workspace size allocated on the Device side, obtained from the first-phase API aclnnGroupNormGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream that executes the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Empty tensor description:
  - An empty tensor is a tensor whose shape contains 0. It is not equivalent to a null pointer or a scalar.
  - When the remaining shape and data type constraints are met, `self` can be an empty tensor. In this case, `out` is an empty tensor and no data is written.
  - The shape of `meanOut` and `rstdOut` is (N, group), determined only by N and group:
    - When N=0, `meanOut` and `rstdOut` are empty tensors.
    - When N>0 and C=0 or HxW=0, `meanOut` and `rstdOut` are non-empty. By convention, `meanOut` outputs all 0 and `rstdOut` outputs all NaN (convention values, not computation results).
  - Required parameters must still provide tensor objects.

- Deterministic computation:
  - aclnnGroupNorm defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_group_norm.h"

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
    // Boilerplate: initialize resources. On failure, release the resources created by this function to avoid leaks.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); (void)aclFinalize();
              return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
              (void)aclrtResetDevice(deviceId); (void)aclFinalize(); return ret);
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

    // Call aclrtMemcpy to copy host-side data to device-side memory. On failure, release the allocated device memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); (void)aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create aclTensor. On failure, release the allocated device memory.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); (void)aclrtFree(*deviceAddr);
              *deviceAddr = nullptr; return ACL_ERROR_FAILURE);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId based on your actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    // Handle check as needed.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct inputs and outputs. Customize the construction based on the API.
    std::vector<int64_t> selfShape = {2, 3, 4};
    std::vector<int64_t> gammaShape = {3};
    std::vector<int64_t> betaShape = {3};
    std::vector<int64_t> outShape = {2, 3, 4};
    std::vector<int64_t> meanOutShape = {2, 1};
    std::vector<int64_t> rstdOutShape = {2, 1};
    void* selfDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* betaDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    void* meanOutDeviceAddr = nullptr;
    void* rstdOutDeviceAddr = nullptr;
    void* workspaceAddr = nullptr;
    aclTensor* self = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* beta = nullptr;
    aclTensor* out = nullptr;
    aclTensor* meanOut = nullptr;
    aclTensor* rstdOut = nullptr;
    // Declare the variables used in subsequent steps in advance to ensure the failure path goto CLEAN_UP does not cross initialization.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    int64_t size = 0;
    std::vector<float> outResultData;
    std::vector<float> meanResultData;
    std::vector<float> rstdResultData;
    std::vector<float> selfHostData = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,  9.0,  10.0, 11.0, 12.0,
                                       13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
    std::vector<float> gammaHostData = {2.0, 2, 2};
    std::vector<float> betaHostData = {2.0, 2, 2};
    std::vector<float> outHostData = {1.0,  2.0,  3.0,  4.0,  5.0,  6.0,  7.0,  8.0,  9.0,  10.0, 11.0, 12.0,
                                      13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0};
    std::vector<float> meanOutHostData = {2.0, 2};
    std::vector<float> rstdOutHostData = {2.0, 2};
    int64_t N = 2;
    int64_t C = 3;
    int64_t HxW = 4;
    int64_t group = 1;
    double eps = 1e-5;
    // Create the self aclTensor.
    ret = CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor self failed. ERROR: %d\n", ret); goto CLEAN_UP);
    // Create the gamma aclTensor.
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor gamma failed. ERROR: %d\n", ret); goto CLEAN_UP);
    // Create the beta aclTensor.
    ret = CreateAclTensor(betaHostData, betaShape, &betaDeviceAddr, aclDataType::ACL_FLOAT, &beta);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor beta failed. ERROR: %d\n", ret); goto CLEAN_UP);
    // Create the out aclTensor.
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor out failed. ERROR: %d\n", ret); goto CLEAN_UP);
    // Create the meanOut aclTensor.
    ret = CreateAclTensor(meanOutHostData, meanOutShape, &meanOutDeviceAddr, aclDataType::ACL_FLOAT, &meanOut);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor meanOut failed. ERROR: %d\n", ret); goto CLEAN_UP);
    // Create the rstdOut aclTensor.
    ret = CreateAclTensor(rstdOutHostData, rstdOutShape, &rstdOutDeviceAddr, aclDataType::ACL_FLOAT, &rstdOut);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensor rstdOut failed. ERROR: %d\n", ret); goto CLEAN_UP);

    // 3. Call the CANN operator library API. Replace with the specific API.
    // Call the first-phase API of aclnnGroupNorm.
    ret = aclnnGroupNormGetWorkspaceSize(self, gamma, beta, N, C, HxW, group, eps, out, meanOut, rstdOut,
                                         &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupNormGetWorkspaceSize failed. ERROR: %d\n", ret); goto CLEAN_UP);
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto CLEAN_UP);
    }
    // Call the second-phase API of aclnnGroupNorm.
    ret = aclnnGroupNorm(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGroupNorm failed. ERROR: %d\n", ret); goto CLEAN_UP);
    // 4. (Boilerplate) Synchronously wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto CLEAN_UP);
    // 5. Obtain the output values and copy the results from device-side memory to host side. Modify based on the specific API definition.
    size = GetShapeSize(outShape);
    outResultData.assign(size, 0);
    ret = aclrtMemcpy(outResultData.data(), outResultData.size() * sizeof(outResultData[0]), outDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto CLEAN_UP);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("outResultData[%ld] is: %f\n", i, outResultData[i]);
    }

    size = GetShapeSize(meanOutShape);
    meanResultData.assign(size, 0);
    ret = aclrtMemcpy(meanResultData.data(), meanResultData.size() * sizeof(meanResultData[0]), meanOutDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto CLEAN_UP);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("meanResultData[%ld] is: %f\n", i, meanResultData[i]);
    }

    size = GetShapeSize(rstdOutShape);
    rstdResultData.assign(size, 0);
    ret = aclrtMemcpy(rstdResultData.data(), rstdResultData.size() * sizeof(rstdResultData[0]), rstdOutDeviceAddr,
                      size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); goto CLEAN_UP);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("rstdResultData[%ld] is: %f\n", i, rstdResultData[i]);
    }

CLEAN_UP:
    // 6. Release resources on both success and failure paths. Release only the created (non-null) resources to avoid leaks on the failure path.
    if (self != nullptr) {
        aclDestroyTensor(self);
    }
    if (gamma != nullptr) {
        aclDestroyTensor(gamma);
    }
    if (beta != nullptr) {
        aclDestroyTensor(beta);
    }
    if (out != nullptr) {
        aclDestroyTensor(out);
    }
    if (meanOut != nullptr) {
        aclDestroyTensor(meanOut);
    }
    if (rstdOut != nullptr) {
        aclDestroyTensor(rstdOut);
    }

    // 7. Release device resources. Modify based on the specific API definition.
    if (selfDeviceAddr != nullptr) {
        aclrtFree(selfDeviceAddr);
    }
    if (gammaDeviceAddr != nullptr) {
        aclrtFree(gammaDeviceAddr);
    }
    if (betaDeviceAddr != nullptr) {
        aclrtFree(betaDeviceAddr);
    }
    if (outDeviceAddr != nullptr) {
        aclrtFree(outDeviceAddr);
    }
    if (meanOutDeviceAddr != nullptr) {
        aclrtFree(meanOutDeviceAddr);
    }
    if (rstdOutDeviceAddr != nullptr) {
        aclrtFree(rstdOutDeviceAddr);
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
