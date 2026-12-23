# aclnnConvDepthwise2d

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:49:44.162Z pushedAt=2026-11-25T07:56:35.260Z nl=2 -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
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

- Description: DepthwiseConv2D is a 2D depthwise convolution operation. In this operation, each input channel is convolved with a separate kernel (called a depthwise kernel).

- Formula:

  Assuming the shape of input self is $(N, C_{\text{in}}, H, W)$ and the shape of output out is $(N, C_{\text{out}}, H_{\text{out}}, W_{\text{out}})$, the output of each kernel is represented as follows:

  $$
  \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) + \text{weight}(C_{\text{out}_j}, C_{\text{in}_j}) \star \text{self}(N_i, C_{\text{in}_j})
  $$

  Where $\star$ represents the convolution operation, $N$ represents the batch size, $C$ represents the number of channels, and $W$ and $H$ represent the width and height, respectively.

## Prototype

Each operator is divided into a <a href="../../../docs/en/context/two_phase_api.md">two-phase API</a>. First call the aclnnConvDepthwise2dGetWorkspaceSize API to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then call the aclnnConvDepthwise2d API to execute the computation.

```cpp
aclnnStatus aclnnConvDepthwise2dGetWorkspaceSize(
    const aclTensor       *self,
    const aclTensor       *weight,
    const aclIntArray     *kernelSize,
    const aclTensor       *bias,
    const aclIntArray     *stride,
    const aclIntArray     *padding,
    const aclIntArray     *dilation,
    aclTensor             *out,
    int8_t                 cubeMathType,
    uint64_t              *workspaceSize,
    aclOpExecutor         **executor)
```

```cpp
aclnnStatus aclnnConvDepthwise2d(
    void            *workspace,
    const uint64_t   workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnConvDepthwise2dGetWorkspaceSize

- **Parameters**

  <table>
  <tr>
  <th style="width:220px">Parameter</th>
  <th style="width:120px">Input/Output</th>
  <th style="width:280px">Description</th>
  <th style="width:350px">Instruction</th>
  <th style="width:200px">Data Type</th>
  <th style="width:120px">Data Format</th>
  <th style="width:130px">Dimension (shape)</th>
  <th style="width:145px">Non-contiguous Tensor</th>
  </tr>
  <tr>
  <td>self (aclTensor*)</td>
  <td>Input</td>
  <td>self in the formula, which represents the convolution input.</td>
  <td><ul><li>Supports null tensor.</li><li>The data type of self and weight must satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md">deduction relationship</a>).</li><li>The shape is (N,C<sub>in</sub>,H<sub>in</sub>,W<sub>in</sub>).</li><li>N≥0, C≥1, H≥0, W≥0.</li></ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8</td>
  <td>NCHW</td>
  <td>4</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>weight (aclTensor*)</td>
  <td>Input</td>
  <td>weight in the formula, which represents the convolution weight.</td>
  <td><ul><li>Supports null tensor.</li><li>The data type of weight and self must satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md">deduction relationship</a>).</li><li>The shape is (C<sub>out</sub>,C<sub>in</sub>/groups,K<sub>H</sub>,K<sub>W</sub>).</li><li>The value of the first dimension of weight should be an integer multiple of the number of channels of self, and the second dimension can only be 1.</li><li>All dimensions ≥1, and the H and W spatial scales of self after the padding operation should not be smaller than the H and W spatial scales of weight after dilation expansion.</li></ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8</td>
  <td>NCHW</td>
  <td>4</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>kernelSize (aclIntArray*)</td>
  <td>Input</td>
  <td>Convolution kernel size.</td>
  <td><ul><li>A tuple of (INT64, INT64).</li><li>The values are the H and W dimensions of weight.</li></ul></td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>bias (aclTensor*)</td>
  <td>Input</td>
  <td>bias in the formula, which represents the convolution bias.</td>
  <td><ul><li>For the case without bias, nullptr can be passed in.</li><li>The shape is (C<sub>out</sub>).</li><li>One-dimensional, and its value is equal to the first dimension of weight.</li></ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16</td>
  <td>ND</td>
  <td>1</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>stride (aclIntArray*)</td>
  <td>Input</td>
  <td>Convolution scan stride.</td>
  <td><ul><li>The array length must be equal to the dimension of self minus 2.</li><li>strideH and strideW ∈ [1,63].</li></ul></td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>padding (aclIntArray*)</td>
  <td>Input</td>
  <td>Padding applied to self.</td>
  <td><ul><li>The array length must be equal to the dimension of self minus 2.</li><li>paddingH and paddingW ∈ [0,255].</li></ul></td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>dilation (aclIntArray*)</td>
  <td>Input</td>
  <td>Spacing between elements in the convolution kernel.</td>
  <td><ul><li>The array length must be equal to the dimension of self minus 2.</li><li>dilationH and dilationW ∈ [1,255].</li></ul></td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>out (aclTensor*)</td>
  <td>Output</td>
  <td>out in the formula, which represents the convolution output.</td>
  <td><ul><li>Supports null tensor.</li><li>The shape is (N,C<sub>out</sub>,H<sub>out</sub>,W<sub>out</sub>).</li><li>The number of channels is equal to the first dimension of weight, H≥0, W≥0, and other dimensions ≥1.</li></ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8</td>
  <td>NCHW</td>
  <td>4</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>cubeMathType (int8_t)</td>
  <td>Input</td>
  <td>Determines which computation logic the Cube unit should use for the operation.</td>
  <td><ul><li> 0 (KEEP_DTYPE): Keep the input data type for computation.</li></ul><ul><li> 1 (ALLOW_FP32_DOWN_PRECISION): Allow FLOAT to be computed at reduced precision to improve performance.</li></ul><ul><li> 2 (USE_FP16): Use FLOAT16 precision for computation.</li></ul><ul><li> 3 (USE_HF32): Use HFLOAT32 (mixed precision) for computation.</li></ul></td>
  <td>INT8</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>workspaceSize (uint64_t*)</td>
  <td>Output</td>
  <td>Returns the workspace size to be allocated on the Device side.</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>executor (aclOpExecutor**)</td>
  <td>Output</td>
  <td>Returns the op executor, which contains the operator computation flow.</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  </table>

- **Return Value**

  `aclnnStatus`: return status code. For details, see <a href="../../../docs/en/context/aclnn_return_code.md">aclnn return code</a>.

  The first-phase API performs input parameter validation and returns an error in the following scenarios:
  <table style="undefined;table-layout: fixed; width: 1430px"><colgroup>
    <col style="width:250px">
    <col style="width:130px">
    <col style="width:1050px">
    </colgroup>
   <thead>
  <tr>
  <td>Return Value</td>
  <td>Error Code</td>
  <td>Description</td>
  </tr> </thead>
  <tr>
  <td align="left">ACLNN_ERR_PARAM_NULLPTR</td>
  <td align="left">161001</td>
  <td align="left">The passed pointer-type input parameter is a null pointer.</td>
  </tr>
  <tr>
  <td rowspan="7" align="left">ACLNN_ERR_PARAM_INVALID</td>
  <td rowspan="7" align="left">161002</td>
  <td align="left">The data type and data format of self, weight, bias, and out are out of the supported range.</td>
  </tr>
  <tr><td align="left">The data types of self, weight, and out are inconsistent.</td></tr>
  <tr><td align="left">The input shapes of stride, padding, and dilation are incorrect.</td></tr>
  <tr><td align="left">The cubeMathType is not within the supported range (only 0 to 3 are supported).</td></tr>
  <tr><td align="left">The number of channels of weight and self does not satisfy the requirement.</td></tr>
  <tr><td align="left">The shape of out does not satisfy the infer_shape result.</td></tr>
  <tr><td align="left">self, weight, bias, or out is an unsupported null tensor input or output.</td></tr>
  <tr>
  <td align="left">ACLNN_ERR_INNER_NULLPTR</td>
  <td align="left">561103</td>
  <td align="left">Internal API validation error, usually caused by input data or attribute specifications being out of the supported range.</td>
  </tr>
  <tr>
  <td align="left">ACLNN_ERR_RUNTIME_ERROR</td>
  <td align="left">361001</td>
  <td align="left">The API call to the npu runtime interface is abnormal, for example, soc_version is not supported.</td>
  </tr>
  </table>

## aclnnConvDepthwise2d

- **Parameters**

  <table>
  <tr>
  <th style="width:120px">Parameter</th>
  <th style="width:80px">Input/Output</th>
  <th>Description</th>
  </tr>
  <tr>
  <td>workspace</td>
  <td>Input</td>
  <td>Workspace memory address allocated on the Device side.</td>
  </tr>
  <tr>
  <td>workspaceSize</td>
  <td>Input</td>
  <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnConvDepthwise2dGetWorkspaceSize.</td>
  </tr>
  <tr>
  <td>executor</td>
  <td>Input</td>
  <td>Op executor, which contains the operator computation flow.</td>
  </tr>
  <tr>
  <td>stream</td>
  <td>Input</td>
  <td>Stream that specifies the task to be executed.</td>
  </tr>
  </table>

- **Return Value**

  `aclnnStatus`: return status code. For details, see <a href="../../../docs/en/context/aclnn_return_code.md">aclnn return code</a>.

## Constraints

- Deterministic computation
  - aclnnConvDepthwise2d defaults to a deterministic implementation.

<table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
  <col style="width:150px">
  <col style="width:500px">
  <col style="width:500px">
  </colgroup>
  <thead>
  <tr>
    <th>Constraint Type</th>
    <!-- npu="A3,910b" id7 -->
    <th><term>Atlas A2 products</term>, <term>Atlas A3 products</term></th>
    <!-- end id7 -->
    <!-- npu="950,960" id8 -->
    <th><term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term></th>
    <!-- end id8 -->
  </tr>
  </thead>
  <tbody>
  <tr>
    <th scope="row">self, weight</th>
    <td>
      <ul>
        <li>The data type of self and weight does not support HIFLOAT8.</li>
        <li>The number of channels of self should be less than or equal to 65535.</li>
      </ul>
    </td>
    <td> - </td>
  </tr>
  <tr>
    <th scope="row">bias</th>
    <td>
      The data type of bias does not support HIFLOAT8 or FLOAT8_E4M3FN. Its data type is consistent with self and weight.
    </td>
    <td>
      When the data type of self is HIFLOAT8, the data type of bias is ultimately converted to FLOAT for computation.
    </td>
  </tr>
  <tr>
    <th scope="row">cubeMathType</th>
    <td>
      <ul>
        <li>When it is 1 (ALLOW_FP32_DOWN_PRECISION), FLOAT input is allowed to be converted to HFLOAT32 for computation.</li>
        <li>When it is 2 (USE_FP16), this option is not supported when the input is BFLOAT16.</li>
        <li>When it is 3 (USE_HF32), FLOAT input is converted to HFLOAT32 for computation.</li>
      </ul>
    </td>
    <td>
      <ul>
        <li>When it is 1 (ALLOW_FP32_DOWN_PRECISION), FLOAT input is allowed to be converted to HFLOAT32 for computation.</li>
        <li>When it is 2 (USE_FP16), this option is not supported when the input is BFLOAT16.</li>
        <li>When it is 3 (USE_HF32), FLOAT input is converted to HFLOAT32 for computation.</li>
      </ul>
    </td>
  </tr>
  <tr>
    <th scope="row">kernelSize constraint</th>
    <td colspan="2">
      The value of kernelSize is the size of the H and W dimensions of weight.
    </td>
  </tr>
  <tr>
    <th scope="row">Other constraints</th>
    <td>
      The size of each dimension of each tensor in self, weight, and bias should not be greater than 1000000.
    </td>
    <td>
      <ul>
        <li>The size of each dimension of each tensor in self, weight, bias, and out should not be greater than 1000000, and the W-axis dimensions of self, weight, and out can be up to 10000000.</li>
        <li>The product of the H and W dimension sizes of out should not be greater than 4294967295 (the upper limit of uint32).</li>
      </ul>
    </td>
  </tr>
  </tbody>
</table>

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
  do {                                    \
    if (!(cond)) {                        \
      Finalize(deviceId, stream);         \
      return_expr;                        \
    }                                     \
  } while (0)

#define LOG_PRINT(message, ...)      \
  do {                               \
    printf(message, ##__VA_ARGS__);  \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shape_size = 1;
  for (auto i: shape) {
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

  // Call the aclCreateTensor API to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_NCHW,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

void Finalize(int32_t deviceId, aclrtStream& stream)
{
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
}

int aclnnConvDepthwise2dTest(int32_t deviceId, aclrtStream& stream)
{
  auto ret = Init(deviceId, &stream);
  // check: handle as needed.
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Custom construction is required based on the API.
  std::vector<int64_t> shapeSelf = {2, 2, 2, 2};
  std::vector<int64_t> shapeWeight = {2, 1, 1, 1};
  std::vector<int64_t> shapeBias = {2};
  std::vector<int64_t> shapeResult = {2, 2, 2, 2};

  void* deviceDataSelf = nullptr;
  void* deviceDataWeight = nullptr;
  void* deviceDataBias = nullptr;
  void* deviceDataResult = nullptr;

  aclTensor* self = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* bias = nullptr;
  aclTensor* result = nullptr;
  aclIntArray* kernelSize = nullptr;
  aclIntArray* stride = nullptr;
  aclIntArray* padding = nullptr;
  aclIntArray* dilation = nullptr;

  std::vector<float> selfData(GetShapeSize(shapeSelf), 1);
  std::vector<float> weightData(GetShapeSize(shapeWeight), 1);
  std::vector<float> biasData(GetShapeSize(shapeBias), 1);
  std::vector<float> outData(GetShapeSize(shapeResult), 1);
  std::vector<int64_t> kernelSizeData = {1, 1};
  std::vector<int64_t> strideData = {1, 1};
  std::vector<int64_t> paddingData = {0, 0};
  std::vector<int64_t> dilationData = {1, 1};

  // Create the self aclTensor.
  ret = CreateAclTensor(selfData, shapeSelf, &deviceDataSelf, aclDataType::ACL_FLOAT, &self);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> selfTensorPtr(self, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataSelfPtr(deviceDataSelf, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the weight aclTensor.
  ret = CreateAclTensor(weightData, shapeWeight, &deviceDataWeight, aclDataType::ACL_FLOAT, &weight);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weight, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataWeightPtr(deviceDataWeight, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the bias aclTensor.
  ret = CreateAclTensor(biasData, shapeBias, &deviceDataBias, aclDataType::ACL_FLOAT, &bias);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> biasTensorPtr(bias, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataBiasPtr(deviceDataBias, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the out aclTensor.
  ret = CreateAclTensor(outData, shapeResult, &deviceDataResult, aclDataType::ACL_FLOAT, &result);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outputTensorPtr(result, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataResultPtr(deviceDataResult, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  kernelSize = aclCreateIntArray(kernelSizeData.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> kernelSizePtr(kernelSize, aclDestroyIntArray);
  CHECK_FREE_RET(kernelSize != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  stride = aclCreateIntArray(strideData.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> stridePtr(stride, aclDestroyIntArray);
  CHECK_FREE_RET(stride != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  padding = aclCreateIntArray(paddingData.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> paddingPtr(padding, aclDestroyIntArray);
  CHECK_FREE_RET(padding != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  dilation = aclCreateIntArray(dilationData.data(), 2);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> dilationPtr(dilation, aclDestroyIntArray);
  CHECK_FREE_RET(dilation != nullptr, return ACL_ERROR_INTERNAL_ERROR);

  // 3. Call the CANN operator library API. Modify it to the specific API.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnConvDepthwise2d.
  ret = aclnnConvDepthwise2dGetWorkspaceSize(self, weight, kernelSize, bias, stride, padding, dilation, result, 1,
                                             &workspaceSize, &executor);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvDepthwise2dGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr, aclrtFree);
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    workspaceAddrPtr.reset(workspaceAddr);
  }
  // Call the second-phase API of aclnnConvDepthwise2d.
  ret = aclnnConvDepthwise2d(workspaceAddr, workspaceSize, executor, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvDepthwise2d failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task execution to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result from the device-side memory to the host side. Modify it based on the API definition of the specific API.
  auto size = GetShapeSize(shapeResult);
  std::vector<float> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceDataResult,
                    size * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %f\n", i, resultData[i]);
  }

  return ACL_SUCCESS;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. Refer to the acl API manual.
  // Fill in deviceId according to the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = aclnnConvDepthwise2dTest(deviceId, stream);
  if (ret != ACL_SUCCESS) {
    LOG_PRINT("aclnnConvDepthwise2dTest failed. ERROR: %d\n", ret);
    return ret;
  }

  Finalize(deviceId, stream);
  return 0;
}
```
