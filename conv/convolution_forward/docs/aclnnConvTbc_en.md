# aclnnConvTbc

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:51:11.637Z pushedAt=2026-11-25T07:56:35.268Z nl=2 -->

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

- Description: Implements one-dimensional convolution with input and output dimensions of **H** (time or spatial dimension), **N** (batch), and **C** (channel).
- Formula:
  Assume that the input (self) shape is ($H_{\text{in}},N,C_{\text{in}}$) and the output (output) shape is ($H_{\text{out}},N,C_{\text{out}}$). The output is expressed as:

  $$
  output_{H_i,N_j,C_{\text{out}_k}} = bias(C_{\text{out}_k}) + \sum_{m = 0}^{K - 1} \sum_{c = 0}^{C_{\text{in}} - 1} weight(m, c, C_{\text{out}_k}) \cdot self(H_i + m - pad, N_j, c)
  $$

  Where $N$ represents the batch size, $C_{\text{in}}$ and $C_{\text{out}}$ represent the numbers of input and output channels respectively, $H_{\text{in}}$ and $H_{\text{out}}$ represent the input and output lengths in the time or spatial dimension respectively, and $H_{\text{out}} = H_{\text{in}} + 2 \times pad - K + 1$; $K$ represents the kernel length in the time or spatial dimension, and $pad$ represents the number of padding elements on both sides of the H dimension; $\text{weight}(m,c,C_{\text{out}k})$ represents the convolution weight between the $c$-th input channel at the $m$-th kernel position and the $C_{\text{out}k}$-th output channel, $\text{bias}(C_{\text{out}k})$ represents the bias of the $C_{\text{out}k}$-th output channel, and $H_i$, $N_j$, and $C_{\text{out}k}$ represent the output index in the time or spatial dimension, the batch index, and the output-channel index respectively. When $H_i + m - pad$ is out of the range $[0, H_{\text{in}})$, $\text{self}(H_i + m - pad, N_j, c)$ is treated as 0 (that is, zero padding).

## Prototype

Each operator is divided into a <a href="../../../docs/en/context/two_phase_api.md">two-phase API</a>. You must first call the aclnnConvTbcGetWorkspaceSize API to obtain the workspace size required for computation and the executor that includes the operator computation process, and then call the aclnnConvTbc API to execute the computation.

```cpp
aclnnStatus aclnnConvTbcGetWorkspaceSize(
    const aclTensor       *self,
    const aclTensor       *weight,
    const aclTensor       *bias,
    const int64_t          pad,
    aclTensor             *output,
    int8_t                 cubeMathType,
    uint64_t              *workspaceSize,
    aclOpExecutor         **executor)
```

```cpp
aclnnStatus aclnnConvTbc(
    void            *workspace,
    const uint64_t   workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream     stream)
```

## aclnnConvTbcGetWorkspaceSize

- **Parameters**

  <table>
  <tr>
  <th style="width:220px">Parameter</th>
  <th style="width:120px">Input/Output</th>
  <th style="width:300px">Description</th>
  <th style="width:400px">Instruction</th>
  <th style="width:212px">Data Type</th>
  <th style="width:100px">Data Format</th>
  <th style="width:100px">Dimension (shape)</th>
  <th style="width:145px">Non-contiguous Tensor</th>
  </tr>
  <tr>
  <td>self (aclTensor*)</td>
  <td>Input</td>
  <td>self in the formula, indicating the convolution input.</td>
  <td><ul>
  <li>Supports empty tensor.</li>
  <li>The data type and the data type of weight must satisfy the data type deduction rule (see <a href="../../../docs/en/context/deduction_relationship.md">deduction relationship</a>).</li>
  <li>The shape is (H<sub>in</sub>,N,C<sub>in</sub>).</li>
  <li>H≥0, N≥0, C<sub>in</sub>≥0.</li>
  </ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8</td>
  <td>ND, NCL</td>
  <td>3</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>weight (aclTensor*)</td>
  <td>Input</td>
  <td>weight in the formula, indicating the convolution weight.</td>
  <td><ul>
  <li>Supports empty tensor.</li>
  <li>The data type and the data type of self must satisfy the data type deduction rule (see <a href="../../../docs/en/context/deduction_relationship.md">deduction relationship</a>).</li>
  <li>The shape is (K,C<sub>in</sub>,C<sub>out</sub>).</li>
  <li>K≥1, C<sub>in</sub>≥0, C<sub>out</sub>≥0.</li>
  </ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8</td>
  <td>ND, NCL</td>
  <td>3</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>bias (aclTensor*)</td>
  <td>Input</td>
  <td>bias in the formula, indicating the convolution bias.</td>
  <td><ul>
  <li>The data type is consistent with self and weight.</li>
  <li>One-dimensional, with a length equal to the number of output channels C<sub>out</sub> (that is, the third dimension of weight). A null pointer is not allowed.</li>
  </ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16</td>
  <td>ND</td>
  <td>1</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>pad (int64_t)</td>
  <td>Input</td>
  <td>Indicates the number of padding elements on the left and right of the H dimension.</td>
  <td>The size should be within the range of [0,255].</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>output (aclTensor*)</td>
  <td>Output</td>
  <td>Indicates the convolution output.</td>
  <td><ul>
  <li>Supports empty tensor.</li>
  <li>The data type is consistent with self.</li>
  <li>The shape is (H<sub>out</sub>,N,C<sub>out</sub>).</li>
  <li>The number of channels is equal to the number of output channels C<sub>out</sub> (that is, the third dimension of weight), and other dimensions are ≥0.</li>
  </ul></td>
  <td>FLOAT, FLOAT16, BFLOAT16, HIFLOAT8</td>
  <td>ND, NCL</td>
  <td>3</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>cubeMathType (int8_t)</td>
  <td>Input</td>
  <td>Used to determine which computation logic the Cube unit should use for the operation.</td>
  <td>
  <ul><li> 0 (KEEP_DTYPE): Keep the input data type for computation.</li></ul>
  <ul><li> 1 (ALLOW_FP32_DOWN_PRECISION): Allow FLOAT to reduce precision for computation to improve performance.</li></ul>
  <ul><li> 2 (USE_FP16): Use FLOAT16 precision for computation.</li></ul>
  <ul><li> 3 (USE_HF32): Use HFLOAT32 (mixed precision) for computation.</li></ul>
  </td>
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
  <td>Returns the op executor, which includes the operator computation process.</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see <a href="../../../docs/en/context/aclnn_return_code.md">aclnn return code</a>.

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
  </tr></thead>
  <tr>
  <td align="left">ACLNN_ERR_PARAM_NULLPTR</td>
  <td align="left">161001</td>
  <td align="left">The passed pointer-type input parameter is a null pointer.</td>
  </tr>
  <tr>
  <td rowspan="10" align="left">ACLNN_ERR_PARAM_INVALID</td>
  <td rowspan="10" align="left">161002</td>
  <td align="left">The data type and format of self, weight, bias, and output are not within the supported range.</td>
  </tr>
  <tr><td align="left">The data types of self, weight, and output are inconsistent.</td></tr>
  <tr><td align="left">The cubeMathType is not within the supported range (only 0 to 3 are supported).</td></tr>
  <tr><td align="left">The shape of output does not satisfy the infershape result.</td></tr>
  <tr><td align="left">The shape of output contains a value less than 0.</td></tr>
  <tr><td align="left">The dim of self is not 3.</td></tr>
  <tr><td align="left">The dim of weight is not 3.</td></tr>
  <tr><td align="left">The dim of bias is not 1.</td></tr>
  <tr><td align="left">The third dimension value of self (C<sub>in</sub>) is not equal to the second dimension value of weight (C<sub>in</sub>).</td></tr>
  <tr><td align="left">The length of bias is not equal to the number of output channels of weight C<sub>out</sub> (that is, the third dimension of weight).</td></tr>
  <tr>
  <td align="left">ACLNN_ERR_INNER_NULLPTR</td>
  <td align="left">561103</td>
  <td align="left">Internal API validation error, usually caused by the input data or attribute specifications not being within the supported range.</td>
  </tr>
  <tr>
  <td align="left">ACLNN_ERR_RUNTIME_ERROR</td>
  <td align="left">361001</td>
  <td align="left">The API call to the npu runtime API is abnormal, for example, SocVersion is not supported.</td>
  </tr>
  </table>

## aclnnConvTbc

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
  <td>The workspace memory address allocated on the Device side.</td>
  </tr>
  <tr>
  <td>workspaceSize</td>
  <td>Input</td>
  <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnConvTbcGetWorkspaceSize.</td>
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
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see <a href="../../../docs/en/context/aclnn_return_code.md">aclnn return code</a>.

## Constraints

- Deterministic computation
  - aclnnConvTbc defaults to a deterministic implementation.

<table style="undefined;table-layout: fixed; width: 1150px"><colgroup>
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
     <td>        <ul>
          <li>The data types of self and weight do not support HIFLOAT8. H, N, and C dimensions greater than or equal to 0 are supported for self.</li>
          <li>weight supports C<sub>in</sub> and C<sub>out</sub> dimensions greater than or equal to 0, and the K dimension (kernel size) must be greater than 0.</li>
        </ul>
     </td>
     <td>        <ul>
           <li>self supports H, N, and C dimensions greater than or equal to 0 (the H dimension can be 0 only when the derived H dimension of output is also 0).</li>
           <li>weight supports C<sub>in</sub> and C<sub>out</sub> dimensions greater than or equal to 0 (C<sub>out</sub> can be 0 only when the C<sub>out</sub> dimension of bias and the C dimension of output are also 0). The supported C<sub>in</sub> dimension size is the same as that of self, and the K dimension size must be within the range of [1,255].</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">bias</th>
     <td>
          The data format is not strictly validated. Formats such as ND and NCL can be passed in, but the shape and dimension size must still satisfy the constraints.
     </td>
     <td>
          When the data type of self is HIFLOAT8, the data type of bias is finally converted to FLOAT for computation.
     </td>
   </tr>
   <tr>
     <th scope="row">output</th>
     <td>        output supports H, N, and C dimensions greater than or equal to 0 (a dimension can be 0 only when the corresponding H, N, or C dimension of self is 0).
     </td>
      <td>        <ul>
           <li>Supports H and N dimensions greater than or equal to 0 and a C dimension greater than or equal to 0 (the C dimension can be 0 only when the C<sub>out</sub> dimension of weight is 0).</li>
           <li>The H dimension can be 0 only when the H dimension of self is 0.</li>
         </ul>
      </td>
   </tr>
   <tr>
     <th scope="row">cubeMathType</th>
     <td>
        <ul>
          <li>When it is 0 (KEEP_DTYPE), FLOAT input is not supported.</li>
          <li>When it is 1 (ALLOW_FP32_DOWN_PRECISION), FLOAT input allows conversion to HFLOAT32 for computation.</li>
          <li>When it is 2 (USE_FP16), BFLOAT16 input does not support this option.</li>
          <li>When it is 3 (USE_HF32), FLOAT input is converted to HFLOAT32 for computation.</li>
        </ul>
     </td>
     <td>
        <ul>
          <li>When it is 1 (ALLOW_FP32_DOWN_PRECISION), FLOAT input allows conversion to HFLOAT32 for computation.</li>
          <li>When it is 2 (USE_FP16), BFLOAT16 input does not support this option.</li>
          <li>When it is 3 (USE_HF32), FLOAT input is converted to HFLOAT32 for computation.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">Other constraints</th>
     <td>
        -
     </td>
     <td>
        <ul>
          <li>In non-empty tensor scenarios, the size of each dimension of each tensor in the shape of self, weight, bias, and output should be within [1,1000000], where the H dimensions of self and output support up to 10000000.</li>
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
                    aclDataType dataType, aclTensor** tensor, aclFormat dataFormat) {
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
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, dataFormat,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

void Finalize(int32_t deviceId, aclrtStream& stream)
{
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
}

int aclnnConvTbcTest(int32_t deviceId, aclrtStream& stream)
{
  auto ret = Init(deviceId, &stream);
  // check: handle according to your own needs.
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Custom construction is required according to the API.
  std::vector<int64_t> shapeInput = {2, 2, 3};
  std::vector<int64_t> shapeWeight = {3, 3, 4};
  std::vector<int64_t> shapeBias = {4};
  std::vector<int64_t> shapeResult = {2, 2, 4};

  void* deviceDataA = nullptr;
  void* deviceDataB = nullptr;
  void* deviceDataC = nullptr;
  void* deviceDataResult = nullptr;

  aclTensor* input = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* bias = nullptr;
  aclTensor* result = nullptr;
  std::vector<float> inputData(GetShapeSize(shapeInput), 1);
  std::vector<float> weightData(GetShapeSize(shapeWeight), 1);
  std::vector<float> biasData(GetShapeSize(shapeBias), 1);
  std::vector<float> outputData(GetShapeSize(shapeResult), 1);

  // Create the input aclTensor.
  ret = CreateAclTensor(inputData, shapeInput, &deviceDataA, aclDataType::ACL_FLOAT, &input, aclFormat::ACL_FORMAT_NCL);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> inputTensorPtr(input, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataAPtr(deviceDataA, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the weight aclTensor.
  ret = CreateAclTensor(weightData, shapeWeight, &deviceDataB, aclDataType::ACL_FLOAT, &weight, aclFormat::ACL_FORMAT_NCL);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weight, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataBPtr(deviceDataB, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the bias aclTensor.
  ret = CreateAclTensor(biasData, shapeBias, &deviceDataC, aclDataType::ACL_FLOAT, &bias, aclFormat::ACL_FORMAT_ND);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> biasTensorPtr(bias, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataCPtr(deviceDataC, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the result aclTensor.
  ret = CreateAclTensor(outputData, shapeResult, &deviceDataResult, aclDataType::ACL_FLOAT, &result, aclFormat::ACL_FORMAT_NCL);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outputTensorPtr(result, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataResultPtr(deviceDataResult, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // 3. Call the CANN operator library API. Modify it to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnConvTbc.
  ret = aclnnConvTbcGetWorkspaceSize(input, weight, bias, 1, result, 1, &workspaceSize, &executor);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbcGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory according to the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr, aclrtFree);
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    workspaceAddrPtr.reset(workspaceAddr);
  }
  // Call the second-phase API of aclnnConvTbc.
  ret = aclnnConvTbc(workspaceAddr, workspaceSize, executor, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbc failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task execution to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result on the device-side memory to the host side. Modify it according to the API definition of the specific API.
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
  // Fill in deviceId according to your actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = aclnnConvTbcTest(deviceId, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnConvTbcTest failed. ERROR: %d\n", ret); return ret);

  Finalize(deviceId, stream);
  return 0;
}
```
