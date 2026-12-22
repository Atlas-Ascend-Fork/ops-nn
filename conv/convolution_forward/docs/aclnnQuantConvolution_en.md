# aclnnQuantConvolution

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:52:44.293Z pushedAt=2026-11-25T07:56:35.290Z nl=2 -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Support
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Support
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

- Description: Performs 2D and 3D convolution computation with per-channel quantization. The convolution process is the same as that of the aclnnConvolution API.

- Formula:
  Assume the input shape is $(N, C_{\text{in}}, D, H, W)$, the weight shape is $(C_{\text{out}}, C_{\text{in}}, K_d, K_h, K_w)$, the scale shape is $(C_{\text{out}})$, the bias shape is $C_{\text{out}}$, and the output shape is $(N, C_{\text{out}}, D_{\text{out}}, H_{\text{out}}, W_{\text{out}})$, where $N$ indicates the batch size, $C$ is the number of channels, $D$, $H$, and $W$ are the depth, height and width of a sample, respectively, and $K_d$, $K_h$, and $K_w$ are the depth, height and width of the convolution kernel, respectively. The output is then expressed as:

  $$
  \text{output}(N_i, C_{\text{out}_j}, D_{\text{out}}, H_{\text{out}}, W_{\text{out}}) = \left[\sum_{k = 0}^{C_{\text{in}} - 1} \text{weight}(C_{\text{out}_j}, k) \star \text{input}(N_i, k)\right] \times \text{scale}(C_{\text{out}_j}) + \text{bias}(C_{\text{out}_j})
  $$

  where $\star$ indicates convolution calculation, which depends on the dimension of the convolution input and the convolution type (dilated convolution (`dilations` > 1), grouped convolution (`groups` > 1)). $N$ indicates the batch size, $C$ indicates the number of channels, and $D$, $H$, and $W$ indicate the depth, height, and width respectively. The formulas for the corresponding output dimensions are as follows:

  $$
  D_{\text{out}}=[(D + 2 \times padding[0] - dilation[0] \times (K_d - 1) - 1 ) / stride[0]] + 1 \\
  H_{\text{out}}=[(H + 2 \times padding[1] - dilation[1] \times (K_h - 1) - 1 ) / stride[1]] + 1 \\
  W_{\text{out}}=[(W + 2 \times padding[2] - dilation[2] \times (K_w - 1) - 1 ) / stride[2]] + 1
  $$

## Prototype

Each operator is divided into a <a href="../../../docs/en/context/two_phase_api.md">two-phase API</a>. You must first call the aclnnQuantConvolutionGetWorkspaceSize API to obtain the workspace size required for the calculation and the executor that includes the operator computation process, and then call the aclnnQuantConvolution API to execute the calculation.

```cpp
aclnnStatus aclnnQuantConvolutionGetWorkspaceSize(
    const aclTensor       *input,
    const aclTensor       *weight,
    const aclTensor       *bias,
    const aclTensor       *scale,
    const aclTensor       *offset,
    const aclIntArray     *stride,
    const aclIntArray     *padding,
    const aclIntArray     *dilation,
    bool                   transposed,
    const aclIntArray     *outputPadding,
    int64_t                groups,
    int32_t                offsetx,
    const char            *roundMode,
    aclTensor             *output,
    uint64_t              *workspaceSize,
    aclOpExecutor         **executor)
```

```cpp
aclnnStatus aclnnQuantConvolution(
    void            *workspace,
    const uint64_t   workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnQuantConvolutionGetWorkspaceSize

- **Parameters**

  <table>
  <tr>
  <th style="width:220px">Parameter</th>
  <th style="width:120px">Input/Output</th>
  <th style="width:300px">Description</th>
  <th style="width:400px">Instruction</th>
  <th style="width:212px">Data Type</th>
  <th style="width:120px">Data Format</th>
  <th style="width:145px">Dimension (shape)</th>
  <th style="width:145px">Non-contiguous Tensor</th>
  </tr>
  <tr>
  <td>input (aclTensor*)</td>
  <td>Input</td>
  <td>input in the formula, indicating the convolution input.</td>
  <td><ul><li>Null tensor is not supported.</li><li>The data type and the data type of weight must satisfy the data type deduction rule (see <a href="../../../docs/en/context/deduction_relationship.md">deduction relationship</a>).</li><li>The dimensions of input, weight, and output must be the same.</li><li>N≥0, C≥1, D≥0, H≥0, W≥0.</li></ul></td>
  <td>INT8, FLOAT8_E4M3FN, HIFLOAT8</td>
  <td>NCHW, NCDHW</td>
  <td>4-5</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>weight (aclTensor*)</td>
  <td>Input</td>
  <td>weight in the formula, indicating the convolution weight.</td>
  <td><ul><li>Null tensor is not supported.</li><li>The data type and the data type of input must satisfy the data type deduction rule (see <a href="../../../docs/en/context/deduction_relationship.md">deduction relationship</a>).</li><li>The product of the C dimension of its shape and groups must be consistent with the C dimension of input.</li><li>The C<sub>out</sub> dimension (the first dimension) of its shape must be divisible by groups.</li><li>All dimensions ≥1.</li></ul></td>
  <td>INT8, FLOAT8_E4M3FN, HIFLOAT8</td>
  <td>NCHW, NCDHW</td>
  <td>4-5</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>bias (aclTensor*)</td>
  <td>Input</td>
  <td>bias in the formula, indicating the convolution bias.</td>
  <td>One-dimensional and equal to the first dimension of weight.</td>
  <td>BFLOAT16, FLOAT16, FLOAT, INT32</td>
  <td>ND</td>
  <td>1</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>scale (aclTensor*)</td>
  <td>Input</td>
  <td>scale in the formula, indicating the quantization parameter.</td>
  <td>One-dimensional and equal to the first dimension of weight.</td>
  <td>FLOAT, INT64, UINT64</td>
  <td>ND</td>
  <td>1</td>
  <td style="text-align:center">√</td>
  </tr>
  <tr>
  <td>offset (aclTensor*)</td>
  <td>Input</td>
  <td>Reserved quantization parameter.</td>
  <td>Currently not supported. Pass a null pointer nullptr.</td>
  <td>-</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>stride (aclIntArray*)</td>
  <td>Input</td>
  <td>Convolution scanning stride.</td>
  <td><ul><li>Array length = 2 in the 2D scenario, and array length = 3 in the 3D scenario.</li><li>strideH and strideW should be within the range [1,63].</li><li>strideD should be within the range [1,1000000] in the conv3d scenario.</li></ul></td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>padding (aclIntArray*)</td>
  <td>Input</td>
  <td>Padding of input.</td>
  <td><ul><li>The value should be ≥0.</li><li>paddingH and paddingW should be within the range [0,255].</li><li>paddingD should be within the range [0,1000000] in the conv3d scenario.</li></ul></td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>dilation (aclIntArray*)</td>
  <td>Input</td>
  <td>Spacing between elements in the convolution kernel.</td>
  <td><ul><li>Array length = 2 in the 2D scenario, and array length = 3 in the 3D scenario.</li><li>The value should be >0.</li><li>dilationH and dilationW should be within the range [1,255].</li><li>dilationD should be within the range [1,1000000] in the conv3d scenario.</li></ul></td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>transposed (bool)</td>
  <td>Input</td>
  <td>Reserved parameter. Indicates whether it is a transposed quantized convolution.</td>
  <td>Currently not supported. Pass false.</td>
  <td>BOOL</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>outputPadding (aclIntArray*)</td>
  <td>Input</td>
  <td>Reserved parameter. Indicates the padding of all output edges in the case of transposed convolution.</td>
  <td>In the case of non-transposed convolution, this attribute configuration is ignored. Currently not supported. Pass a null pointer nullptr.</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>groups (int64_t)</td>
  <td>Input</td>
  <td>Indicates the number of block connections from input channels to output channels.</td>
  <td>The value is ≥1, and groups * the C dimension of weight = the C dimension of input.</td>
  <td>INT64</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>offsetx (int32_t)</td>
  <td>Input</td>
  <td>Indicates the quantization factor.</td>
  <td>[-128,127] or 0.</td>
  <td>INT32</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>roundMode (char*)</td>
  <td>Input</td>
  <td>Indicates the rounding mode.</td>
  <td>rint, round, or nullptr.</td>
  <td>CHAR*</td>
  <td>-</td>
  <td>-</td>
  <td style="text-align:center">-</td>
  </tr>
  <tr>
  <td>output (aclTensor*)</td>
  <td>Output</td>
  <td>output in the formula, indicating the convolution output.</td>
  <td><ul><li>Null tensor output is not supported.</li><li>Its shape satisfies the convolution deduction rule.</li><li>The number of channels is equal to the first dimension of weight, and other dimensions are ≥0.</li></ul></td>
  <td>BFLOAT16, FLOAT16, FLOAT, FLOAT8_E4M3FN, HIFLOAT8</td>
  <td>NCHW, NCDHW</td>
  <td>4-5</td>
  <td style="text-align:center">√</td>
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
  <td align="left">The data type and data format of input, weight, bias, scale, offset, and output are not within the supported range.</td>
  </tr>
  <tr><td align="left">The input shape of stride, padding, and dilation is incorrect.</td></tr>
  <tr><td align="left">The case where the groups input is incorrect.</td></tr>
  <tr><td align="left">The input shape of scale and bias is incorrect.</td></tr>
  <tr><td align="left">The shape of output does not meet the infershape result.</td></tr>
  <tr><td align="left">Any tensor with a zero dimension does not meet the requirements.</td></tr>
  <tr><td align="left">The spatial scale of input after the padding operation is less than the spatial scale of weight (after dilation expansion, if dilation > 1).</td></tr>
  <tr><td align="left">The number of channels of weight and input does not meet the requirements.</td></tr>
  <tr><td align="left">The case where stride and dilation are less than 0 does not meet the requirements.</td></tr>
  <tr><td align="left">The current processor does not support convolution.</td></tr>
  <tr>
  <td align="left">ACLNN_ERR_INNER_NULLPTR</td>
  <td align="left">561103</td>
  <td align="left">Internal API validation error, usually caused by input data or attribute specifications not within the supported range.</td>
  </tr>
  <tr>
  <td align="left">ACLNN_ERR_RUNTIME_ERROR</td>
  <td align="left">361001</td>
  <td align="left">The API call to the npu runtime API is abnormal, such as SocVersion not supported.</td>
  </tr>
  </table>

## aclnnQuantConvolution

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
  <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnQuantConvolutionGetWorkspaceSize.</td>
  </tr>
  <tr>
  <td>executor</td>
  <td>Input</td>
  <td>Op executor, which includes the operator computation process.</td>
  </tr>
  <tr>
  <td>stream</td>
  <td>Input</td>
  <td>Stream that specifies the task to execute.</td>
  </tr>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see <a href="../../../docs/en/context/aclnn_return_code.md">aclnn return code</a>.

## Constraints

- Deterministic computation
  - aclnnQuantConvolution defaults to a deterministic implementation.

<table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
    <col style="width:150px">
    <col style="width:425px">
    <col style="width:425px">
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
     <th scope="row">input, weight</th>
     <td>
        The data type of input and weight only supports INT8, and the data format only supports NCDHW.
     </td>
     <td>
        The data type of input and weight only supports INT8, FLOAT8_E4M3FN, and HIFLOAT8. In the 2D convolution scenario the data format only supports NCHW, and in the 3D convolution scenario the data format only supports NCDHW.
     </td>
   </tr>
   <tr>
     <th scope="row">bias</th>
     <td>
          The data type of bias only supports FLOAT and BFLOAT16, and BFLOAT16 is converted to FLOAT for the calculation.
     </td>
     <td>
         <ul>
          <li>When the data type of input and weight is INT8 and the data type of scale is INT64 or UINT64, nullptr can be passed in for the case without bias, and the data type only supports INT32.</li>
          <li>When the data type of input and weight is INT8 and the data type of scale is FLOAT, bias must exist and nullptr cannot be passed in, the data type only supports FLOAT, FLOAT16, and BFLOAT16 (FLOAT16 and BFLOAT16 are converted to FLOAT for the calculation), and this scenario supports only 3D convolution.</li>
          <li>When the data type of input and weight is HIFLOAT8 or FLOAT8_E4M3FN, nullptr can be passed in for the case without bias, and the data type only supports FLOAT.</li>
         </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">scale</th>
     <td>
          The data type of scale only supports FLOAT.
     </td>
     <td>
        <ul>
          <li>When the data type of input and weight is INT8 and the data type of bias is INT32, the data type of scale only supports INT64 and UINT64.</li>
          <li>When the data type of input and weight is INT8 and the data type of bias is FLOAT, FLOAT16, or BFLOAT16, the data type of scale only supports FLOAT, and this scenario supports only 3D convolution.</li>
          <li>When the data type of input and weight is HIFLOAT8 or FLOAT8_E4M3FN, the data type of scale only supports INT64 and UINT64.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">padding</th>
     <td>
          The array length of padding must be equal to 3.
     </td>
     <td>
          In the 2D convolution scenario the array length is 2 or 4. When the array length is 2, symmetric padding is indicated, which means padding before and after H and before and after W, and the output formula needs to use the two padding values accordingly; when the array length is 4, asymmetric padding is indicated, which means padding before H, after H, before W, and after W, and the output formula needs to use the four padding values accordingly.
          In the 3D convolution scenario the array length is 3 or 6. When the array length is 3, symmetric padding is indicated, which means padding before and after D, before and after H, and before and after W, and the output formula needs to use the three padding values accordingly; when the array length is 6, asymmetric padding is indicated, which means padding before D, after D, before H, after H, before W, and after W, and the output formula needs to use the six padding values accordingly.
     </td>
   </tr>
   <tr>
     <th scope="row">groups</th>
     <td>
          The value of groups must be 1.
     </td>
     <td>
          When the data type of input and weight is INT8 and the data type of scale is FLOAT, the value of groups must be 1. In other scenarios, groups can be greater than or equal to 1.
     </td>
   </tr>
   <tr>
     <th scope="row">offsetx</th>
     <td>
          offsetx is not supported yet. Pass 0.
     </td>
     <td>
          When the data type of input is HIFLOAT8 or FLOAT8_E4M3FN, offsetx only supports being configured as 0; in other scenarios, the value range is [-128,127].
     </td>
   </tr>
   <tr>
     <th scope="row">roundMode</th>
     <td>
          roundMode is not supported yet. Pass a null pointer nullptr.
     </td>
     <td>
          When the data type of output is FLOAT8_E4M3FN, it must be rint; when it is HIFLOAT8, it must be round. In other scenarios, passing nullptr is recommended.
     </td>
   </tr>
   <tr>
     <th scope="row">output</th>
     <td>
          The data type of output only supports BFLOAT16 and FLOAT16, and the data format only supports NCDHW.
     </td>
     <td>
        <ul>
          <li>The data format of output only supports NCHW in the 2D convolution scenario and NCDHW in the 3D convolution scenario.</li>
          <li>When the data type of input and weight is INT8, the data type of bias is INT32, and the data type of scale is INT64 or UINT64, the data type of output only supports FLOAT16.</li>
          <li>When the data type of input and weight is INT8, the data type of bias is FLOAT, FLOAT16, or BFLOAT16, and the data type of scale is FLOAT, the data type of output supports FLOAT16 and BFLOAT16.</li>
          <li>When the data type of input and weight is HIFLOAT8, the data type of bias is FLOAT, and the data type of scale is INT64 or UINT64, the data type of output supports FLOAT, FLOAT16, BFLOAT16, and HIFLOAT8.</li>
          <li>When the data type of input and weight is FLOAT8_E4M3FN, the data type of bias is FLOAT, and the data type of scale is INT64 or UINT64, the data type of output supports FLOAT, FLOAT16, BFLOAT16, and FLOAT8_E4M3FN.</li>
        </ul>
     </td>
   </tr>
   <tr>
     <th scope="row">Other constraints</th>
     <td>
        <ul>
          <li>The operator only supports being called in the inference scenario.</li>
          <li>Only forward three-dimensional convolution is supported.</li>
          <li>The size of each dimension of each tensor in input, weight, bias, and scale should be less than 1000000.</li>
        </ul>
     </td>
     <td>
        <ul>
          <li>Forward 2D and 3D convolution are supported.</li>
          <li>The size of each dimension of each tensor in the shape of input, weight, bias, scale, and output should be within [1,1000000], where the D-axis dimensions of input, weight, and output support up to 10000000.</li>
          <li>In the 2D convolution scenario, the product of the H and W dimensions of output, and in the 3D convolution scenario, the product of the D, H, and W dimensions of output, should not be greater than 4294967295 (the upper limit of uint32).</li>
        </ul>
     </td>
   </tr>
   </tbody>
  </table>

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

For different product models, use different main functions.

```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_quant_convolution.h"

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
  // Call aclrtMalloc to allocate device-side memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // Call aclrtMemcpy to copy host-side data to the device-side memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Calculate the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call the aclCreateTensor API to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_NCDHW,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

template <typename T>
int CreateAclTensorND(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                      aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device-side memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

  // Call aclrtMemcpy to copy host-side data to the device-side memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Calculate the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call the aclCreateTensor API to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

void Finalize(int32_t deviceId, aclrtStream& stream)
{
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
}

int aclnnQuantConvolutionTest(int32_t deviceId, aclrtStream& stream, std::vector<aclDataType> dtypesInfo)
{
  auto ret = Init(deviceId, &stream);
  // check: handle according to your own needs.
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Custom construction is needed according to the API.
  std::vector<int64_t> shapeInput = {2, 2, 32, 32, 32};
  std::vector<int64_t> shapeWeight = {2, 2, 3, 3, 3};
  std::vector<int64_t> shapeScale = {2};
  std::vector<int64_t> shapeBias = {2};
  std::vector<int64_t> shapeResult = {2, 2, 32, 32, 32};
  std::vector<int64_t> convStrides;
  std::vector<int64_t> convPads;
  std::vector<int64_t> convDilations;

  void* deviceDataA = nullptr;
  void* deviceDataB = nullptr;
  void* deviceDataScale = nullptr;
  void* deviceDataBias = nullptr;
  void* deviceDataResult = nullptr;

  aclTensor* input = nullptr;
  aclTensor* weight = nullptr;
  aclTensor* scale= nullptr;
  aclTensor* bias= nullptr;
  aclTensor* result = nullptr;
  std::vector<int8_t> inputData(GetShapeSize(shapeInput), 1);
  std::vector<int8_t> weightData(GetShapeSize(shapeWeight), 1);
  std::vector<float> biasData(GetShapeSize(shapeBias), 1);
  std::vector<float> scaleData(GetShapeSize(shapeScale), 1);
  std::vector<uint16_t> outputData(GetShapeSize(shapeResult), 1);
  convStrides = {1, 1, 1};
  convPads = {1, 1, 1};
  convDilations = {1, 1, 1};
  aclDataType inputDtype = dtypesInfo[0];
  aclDataType weightDtype = dtypesInfo[1];
  aclDataType biasDtype = dtypesInfo[2];
  aclDataType scaleDtype = dtypesInfo[3];
  aclDataType outputDtype = dtypesInfo[4];
  // Create the input aclTensor.
  ret = CreateAclTensor(inputData, shapeInput, &deviceDataA, inputDtype, &input);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> inputTensorPtr(input, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataAPtr(deviceDataA, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the weight aclTensor.
  ret = CreateAclTensor(weightData, shapeWeight, &deviceDataB, weightDtype, &weight);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> weightTensorPtr(weight, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataBPtr(deviceDataB, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create scale.
  ret = CreateAclTensorND(scaleData, shapeScale, &deviceDataScale, scaleDtype, &scale);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> scaleTensorPtr(scale, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataScalePtr(deviceDataScale, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

    // Create bias.
  ret = CreateAclTensorND(biasData, shapeBias, &deviceDataBias, biasDtype, &bias);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> biasTensorPtr(bias, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataBiasPtr(deviceDataBias, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  // Create the out aclTensor.
  ret = CreateAclTensor(outputData, shapeResult, &deviceDataResult, outputDtype, &result);
  std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor *)> outputTensorPtr(result, aclDestroyTensor);
  std::unique_ptr<void, aclError (*)(void *)> deviceDataResultPtr(deviceDataResult, aclrtFree);
  CHECK_FREE_RET(ret == ACL_SUCCESS, return ret);

  aclIntArray *strides = aclCreateIntArray(convStrides.data(), 3);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> stridesPtr(strides, aclDestroyIntArray);
  CHECK_FREE_RET(strides != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  aclIntArray *pads = aclCreateIntArray(convPads.data(), 3);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> padsPtr(pads, aclDestroyIntArray);
  CHECK_FREE_RET(pads != nullptr, return ACL_ERROR_INTERNAL_ERROR);
  aclIntArray *dilations = aclCreateIntArray(convDilations.data(), 3);
  std::unique_ptr<aclIntArray, aclnnStatus (*)(const aclIntArray *)> dilationsPtr(dilations, aclDestroyIntArray);
  CHECK_FREE_RET(dilations != nullptr, return ACL_ERROR_INTERNAL_ERROR);

  // 3. Call the CANN operator library API. Modify it to the specific API.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnQuantConvolution.
  ret = aclnnQuantConvolutionGetWorkspaceSize(input, weight, bias, scale, nullptr, strides, pads, dilations,
                                              false, nullptr, 1, 0, nullptr, result, &workspaceSize, &executor);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantConvolutionGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory according to the workspaceSize calculated by the first-phase API.
  void* workspaceAddr = nullptr;
  std::unique_ptr<void, aclError (*)(void *)> workspaceAddrPtr(nullptr, aclrtFree);
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    workspaceAddrPtr.reset(workspaceAddr);
  }
  // Call the second-phase API of aclnnQuantConvolution.
  ret = aclnnQuantConvolution(workspaceAddr, workspaceSize, executor, stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantConvolution failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for the task execution to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result on the device-side memory to the host side. Modify it according to the API definition of the specific API.
  auto size = GetShapeSize(shapeResult);
  std::vector<uint16_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceDataResult,
                    size * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
  }

  return ACL_SUCCESS;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. Refer to the acl API manual.
  // Fill in deviceId according to your actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  std::vector<aclDataType> dtypesInfo = {aclDataType::ACL_INT8, aclDataType::ACL_INT8, aclDataType::ACL_FLOAT,
    aclDataType::ACL_FLOAT, aclDataType::ACL_BF16};
  auto ret = aclnnQuantConvolutionTest(deviceId, stream, dtypesInfo);
  CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantConvolutionTest failed. ERROR: %d\n", ret); return ret);

  Finalize(deviceId, stream);
  return 0;
}
```
