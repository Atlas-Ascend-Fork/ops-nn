# aclnnRmsNormDynamicMxQuant

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:33:40.988Z pushedAt=2026-11-25T07:56:35.613Z nl=2 -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not supported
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

- Description: The RmsNorm operator is a common normalization operation in large models. Compared with the LayerNorm operator, it removes the part of subtracting the mean. The DynamicMxQuant operator performs dynamic MX quantization by grouping on the trailing axis according to blocksize. The RmsNormDynamicMxQuant operator fuses the RmsNorm normalization output with the DynamicMxQuant operator to reduce data movement in and out. On the input trailing axis, for each blocksize of 32 values, it computes the quantization scale mxscale corresponding to this group, then divides each value in this group by mxscale, and converts to the corresponding dstType based on roundMode to obtain the quantization result y. When dstType is FLOAT8_E4M3FN or FLOAT8_E5M2, the value of scaleAlg specifies different algorithms for computing mxscale.
- Formula:

  $
  y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(\mathbf{x})}\cdot gamma+beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $
  Use case 1: When scaleAlg is 0:

   - Group the RmsNorm output y along the trailing axis into groups of k = 32 numbers. Each group of k numbers $\{V_i\}_{i=1}^{k}$ is dynamically quantized to $\{mxscale,\{P_i\}_{i=1}^{k}\}$
    $$
    shared\_exp = floor(log_2(max_i(|V_i|))) - emax
    $$

    $$
    mxscale = 2^{shared\_exp}
    $$

    $$
    P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
    $$
    - emax: Exponent bits of the maximum normal number for the corresponding data type.

        |   DataType    | emax |
        | :-----------: | :--: |
        |  FLOAT4_E2M1  |  2   |
        |  FLOAT4_E1M2  |  0   |
        | FLOAT8_E4M3FN |  8   |
        |  FLOAT8_E5M2  |  15  |

  Scenario 2: When scaleAlg is 1, only FP8 types are involved:
    - Divide the long vector into blocks, each of length k. Compute a block scaling factor $S_{fp32}^b$ for each block independently, and then map all elements in the block to the target low-precision type FP8 using the same $S_{fp32}^b$.
    - Find the maximum absolute value of the elements in the block:

      $$
      Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
      $$

    - Map FP32 to the range representable by the target data type FP8:

      $$
      S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
      $$

    - Convert to the scale value representable in FP8 format: $S_{ue8m0}^b$
    - Extract the unbiased exponent $E_{int}^b$ and mantissa $M_{fixp}^b$ from the block floating-point scale factor $S_{fp32}^b$.
    - To prevent overflow during quantization, round up the exponent:

      $
      E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, and } E_{int}^b < 254 \text{ and } M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a subnormal number, and } M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{otherwise} \end{cases}
      $

    - Calculate the block scale factor: $S_{ue8m0}^b=2^{E_{int}^b}$
    - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
    - Apply the final step to quantization: $d^i = DType(d_{fp32}^i \cdot R_{fp32}^n)$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnRmsNormDynamicMxQuantGetWorkspaceSize` API to obtain the workspace size required for computation and the executor that contains the operator computation flow, and then call the `aclnnRmsNormDynamicMxQuant` API to execute the computation.

```Cpp
aclnnStatus aclnnRmsNormDynamicMxQuantGetWorkspaceSize(
  const aclTensor   *x,
  const aclTensor   *gamma,
  const aclTensor   *beta,
  double             epsilon,
  int64_t            scaleAlg,
  char              *roundMode,
  int64_t            dstType,
  bool               outputRstd,
  aclTensor         *yOut,
  aclTensor         *mxscaleOut,
  aclTensor         *rstdOut,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnRmsNormDynamicMxQuant(
    void            *workspace,
    uint64_t         workspaceSize,
    aclOpExecutor   *executor,
    aclrtStream      stream)
```

## aclnnRmsNormDynamicMxQuantGetWorkspaceSize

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
      <td>x (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the source data tensor during the normalization process. Corresponds to x in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>For specific constraints, see Constraints.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the weight tensor during the normalization process. Corresponds to gamma in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>The shape must be one-dimensional and must match the last dimension of x.</li><li>The data type defaults to the same as input x. If not the same, it is explicitly set to FLOAT32.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the bias term during the normalization process. Corresponds to beta in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>Optional parameter, supports passing a null pointer.</li><li>If provided, the shape and data type must remain consistent with gamma.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>Indicates the value added to the denominator to ensure numerical stability. Corresponds to epsilon in the formula.</td>
      <td><ul><li>It is recommended to pass in a small positive number, such as 1e-6.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>Indicates the computation method of mxscaleOut. Corresponds to scaleAlg in the formula.</td>
      <td><ul><li>Supports values 0 and 1. A value of 0 indicates use case 1, and a value of 1 indicates use case 2.</li><li>When dstType is FLOAT4_E2M1/FLOAT4_E1M2, only the value 0 is supported.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode (char*)</td>
      <td>Input</td>
      <td>Indicates the data conversion mode. Corresponds to round_mode in the formula.</td>
      <td><ul><li>Passing a null pointer is not supported. You must explicitly pass in a supported string.</li><li>When dstType is 40/41, {"rint", "floor", "round"} is supported.</li><li>When dstType is 36/35, only {"rint"} is supported.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>Indicates the type of yOut after the specified data conversion. Corresponds to DType in the formula.</td>
      <td><ul><li>The input range is {35, 36, 40, 41}, corresponding to {35:FLOAT8_E5M2, 36:FLOAT8_E4M3FN, 40:FLOAT4_E2M1, 41:FLOAT4_E1M2}.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputRstd (bool)</td>
      <td>Input</td>
      <td>Indicates whether to output a valid rstdOut.</td>
      <td><ul><li>Supports True and False.</li><li>When outputRstd is False, rstdOut is an invalid output.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the result after normalization and quantization. Corresponds to Pi and di in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>The shape must be the same as input x.</li><li>The data type must remain consistent with dstType.</li></ul></td>
      <td>FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mxscaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the quantization scale corresponding to each group. Corresponds to mxscale and Sb in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>Every 32 elements along the trailing axis of x correspond to one quantization scale. The scale count is rounded up and then padded to an even number, with the padded positions filled with 0.</li><li>The shape is x.shape[:-1] + (ceil(ceil(x.shape[-1] / 32) / 2), 2).</li><li>For the specific computation process, see Constraints.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rstdOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the reciprocal of the normalization denominator. Corresponds to the reciprocal of Rms(x) in the formula.</td>
      <td><ul><li>Supports null tensor.</li><li>When outputRstd is True, the number of dimensions remains consistent with input x. All dimensions except the last dimension remain consistent with the corresponding dimensions of x, and the last dimension is 1. Example of the relationship between the shape of rstdOut and the shape of x: if the shape of x is (2,3,4,8), the shape of rstdOut is (2,3,4,1).</li><li>When outputRstd is False, the final output of this parameter is invalid.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-7</td>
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
      <td>Returns the op executor, which contains the operator computation flow.</td>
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

  The first-phase API checks the required pointers. For x with an empty dimension outside the trailing axis, it returns success directly after the pointer check passes, without triggering subsequent shape, dtype, and attribute validation. For use cases that are not returned early, subsequent checks continue, and an error is reported in the following cases:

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
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>The passed-in x, gamma, roundMode, yOut, or mxscaleOut is a null pointer.</td>
    </tr>
    <tr>
      <td>When outputRstd is True, the passed-in rstdOut is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_INNER_NULLPTR</td>
      <td rowspan="8">561103</td>
      <td>The number of dimensions or data type of the input or output parameter is out of range, or the data types of dstType and yOut do not match.</td>
    </tr>
    <tr>
      <td>The shapes of input x and output yOut are not exactly the same.</td>
    </tr>
    <tr>
      <td>The shapes of gamma and beta (if present) are not exactly the same, or the number of dimensions of either is not 1, or the axis length is not equal to the trailing axis size of x, or the types are not the same.</td>
    </tr>
    <tr>
      <td>The dimension of gamma and the dimension of x that requires norm are not the same, or the dimension of rstdOut and the dimension of x that does not require norm are not the same, or the axis length of rstdOut corresponding to the normalization dimension of x is not 1.</td>
    </tr>
    <tr>
      <td>scaleAlg is not 0 or 1, or roundMode does not belong to {"rint", "floor", "round"}.</td>
    </tr>
    <tr>
      <td>When dstType is FP8, roundMode is not "rint".</td>
    </tr>
    <tr>
      <td>When dstType is fp4, scaleAlg is not 0, or the trailing axis of input x is not divisible by 2.</td>
    </tr>
    <tr>
      <td>The number of dimensions of mxscaleOut is not equal to the number of dimensions of input x plus 1, or the axis length does not comply with Constraints.</td>
    </tr>
  </tbody></table>

## aclnnRmsNormDynamicMxQuant

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1042px"><colgroup>
  <col style="width: 141px">
  <col style="width: 110px">
  <col style="width: 791px">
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
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnRmsNormDynamicMxQuantGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the Stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- The rank of x is 1-7. gamma and optional beta are one-dimensional, with a length equal to the trailing axis length of x.
- When the trailing axis of x is empty, yOut and mxscaleOut are empty, and the enabled rstdOut is NaN. When an empty dimension exists outside the trailing axis, there is no valid output data.

- **Boundary Value Scenario Description**
  - When the input is Inf: 1) output yOut is 0; 2) output mxscaleOut is 255, and the fill value of even pads is 0; 3) output rstdOut is 0.
  - When the input is NaN: 1) output yOut is 0; 2) output mxscaleOut is 255, and the fill value of even pads is 0; 3) output rstdOut is NaN.

- **Data Format Description**

  It is recommended to use the ND format for all input and output tensors. Other data formats are converted to the ND format by the framework by default for processing.

- **Supported Data Types by Product Model**

  <!-- npu="950" id7 -->
  - <term>Ascend 950PR&950DT products</term>:

    | `x` data type | `gamma` Data Type | `beta` Data Type | `yOut` Data Type | `mxscaleOut` Data Type | `rstdOut` Data Type |
    | ----------- | -------------- | ------------- | -------------- | ------------------- | ---------------- |
    | FLOAT16     | FLOAT16        | FLOAT16       | FLOAT4_E2M1    | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16        | FLOAT16       | FLOAT4_E1M2    | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16        | FLOAT16       | FLOAT8_E4M3FN  | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16        | FLOAT16       | FLOAT8_E5M2    | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16       | BFLOAT16      | FLOAT4_E2M1    | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16       | BFLOAT16      | FLOAT4_E1M2    | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16       | BFLOAT16      | FLOAT8_E4M3FN  | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16       | BFLOAT16      | FLOAT8_E5M2    | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT32        | FLOAT32       | FLOAT4_E2M1    | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT32        | FLOAT32       | FLOAT4_E1M2    | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT32        | FLOAT32       | FLOAT8_E4M3FN  | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT32        | FLOAT32       | FLOAT8_E5M2    | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | FLOAT32        | FLOAT32       | FLOAT4_E2M1    | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | FLOAT32        | FLOAT32       | FLOAT4_E1M2    | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | FLOAT32        | FLOAT32       | FLOAT8_E4M3FN  | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | FLOAT32        | FLOAT32       | FLOAT8_E5M2    | FLOAT8_E8M0         | FLOAT32          |
  <!-- end id7 -->

- The shape constraints of mxscaleOut are as follows:
  - rank(mxscaleOut) = rank(x) + 1.
  - mxscaleOut.shape[-2] = ceil(ceil(x.shape[-1] / 32) / 2).
  - mxscaleOut.shape[-1] = 2.
  - Other dimensions are consistent with input x.

- The shape constraints of x are as follows:
  - If the data type of output yOut is FLOAT4_E2M1 or FLOAT4_E1M2, the value of the last dimension of x must be an even number.

- Deterministic computation:
  - aclnnRmsNormDynamicMxQuant defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

When using a self-built operator package, save the following code as `test_aclnn_rms_norm_dynamic_mx_quant.cpp`. After configuring the CANN environment, set `VENDOR_OPP_PATH` to the installation directory of the custom operator package, load the environment configuration of the package, and compile and run:

```bash
export VENDOR_OPP_PATH="${ASCEND_HOME_PATH}/vendors/custom_nn"
source "${VENDOR_OPP_PATH}/bin/set_env.bash"
g++ -std=c++11 test_aclnn_rms_norm_dynamic_mx_quant.cpp \
    -I"${VENDOR_OPP_PATH}/op_api/include" -I"${ASCEND_HOME_PATH}/include" \
    -I"${ASCEND_HOME_PATH}/include/aclnnop" \
    -L"${VENDOR_OPP_PATH}/op_api/lib" -L"${ASCEND_HOME_PATH}/lib64" \
    -lcust_opapi -lascendcl -lnnopbase -o test_aclnn_rms_norm_dynamic_mx_quant
./test_aclnn_rms_norm_dynamic_mx_quant
```

```cpp
#include <iostream>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_rms_norm_dynamic_mx_quant.h"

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

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate: resource initialization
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
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device-side memory
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host-side data to device-side memory
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call aclCreateTensor to create aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed\n"); return 1);
  return 0;
}

bool CheckOutputs(const std::vector<uint8_t>& y, const std::vector<uint8_t>& mxscale,
                  const std::vector<float>& rstd, uint8_t expectedY, double expectedRstd)
{
    // For these constant FP16 inputs, the affine result rounds to 1 or 1.5.
    // OCP uses exponent floor(log2(max(abs(affine)))) - 8 = -8.
    // E8M0 encodes -8 as 119; E4M3FN encodes 256/384 as 0x78/0x7c.
    constexpr uint8_t expectedScale = 119;
    constexpr double rstdRelativeTolerance = 1.0 / 8192.0;
    for (size_t i = 0; i < y.size(); ++i) {
        if (y[i] != expectedY) {
            LOG_PRINT("y[%zu]: got 0x%02x, expected 0x%02x\n", i, y[i], expectedY);
            return false;
        }
    }
    for (size_t i = 0; i < mxscale.size(); ++i) {
        if (mxscale[i] != expectedScale) {
            LOG_PRINT("mxscale[%zu]: got %u, expected %u\n", i, mxscale[i], expectedScale);
            return false;
        }
    }
    for (size_t i = 0; i < rstd.size(); ++i) {
        if (!std::isfinite(rstd[i]) ||
            std::abs(rstd[i] - expectedRstd) > rstdRelativeTolerance * std::abs(expectedRstd)) {
            LOG_PRINT("rstd[%zu]: got %.9g, expected %.9g\n", i, rstd[i], expectedRstd);
            return false;
        }
    }
    LOG_PRINT("Checked y=%zu, mxscale=%zu, rstd=%zu elements\n", y.size(), mxscale.size(), rstd.size());
    return true;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
  // Fill in deviceId based on your actual device
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  // 2. Construct input and output. Custom construction is required based on the API.
  std::vector<int64_t> xShape = {2, 64};
  std::vector<int64_t> gammaShape = {64};
  std::vector<int64_t> mxscaleShape = {2, 1, 2};  // CeilDiv(CeilDiv(64, 32), 2) = 1
  std::vector<int64_t> rstdShape = {2, 1};

  void* xDeviceAddr = nullptr;
  void* gammaDeviceAddr = nullptr;

  void* yDeviceAddr = nullptr;
  void* mxscaleDeviceAddr = nullptr;
  void* rstdDeviceAddr = nullptr;

  aclTensor* x = nullptr;
  aclTensor* gamma = nullptr;
  aclTensor* y = nullptr;
  aclTensor* mxscale = nullptr;
  aclTensor* rstd = nullptr;

  void* workspaceAddr = nullptr;

  int cleanupStatus = 0;
  auto checkCleanup = [&](const char* name, int status) {
      if (status != ACL_SUCCESS) {
          LOG_PRINT("%s failed. ERROR: %d\n", name, status);
          if (cleanupStatus == 0) {
              cleanupStatus = status;
          }
      }
  };
  auto destroyTensor = [&](aclTensor*& tensor) {
      if (tensor != nullptr) {
          checkCleanup("aclDestroyTensor", aclDestroyTensor(tensor));
          tensor = nullptr;
      }
  };
  auto freeDeviceAddr = [&](void*& deviceAddr) {
      if (deviceAddr != nullptr) {
          checkCleanup("aclrtFree", aclrtFree(deviceAddr));
          deviceAddr = nullptr;
      }
  };
  auto releaseResources = [&]() {
      // Finish any submitted work before freeing tensors or device memory.
      checkCleanup("aclrtSynchronizeStream", aclrtSynchronizeStream(stream));
      freeDeviceAddr(workspaceAddr);
      destroyTensor(x);
      destroyTensor(gamma);
      destroyTensor(y);
      destroyTensor(mxscale);
      destroyTensor(rstd);
      freeDeviceAddr(xDeviceAddr);
      freeDeviceAddr(gammaDeviceAddr);
      freeDeviceAddr(yDeviceAddr);
      freeDeviceAddr(mxscaleDeviceAddr);
      freeDeviceAddr(rstdDeviceAddr);
      checkCleanup("aclrtDestroyStream", aclrtDestroyStream(stream));
      checkCleanup("aclrtResetDevice", aclrtResetDevice(deviceId));
      checkCleanup("aclFinalize", aclFinalize());
      return cleanupStatus;
  };

  int64_t xShapeSize = GetShapeSize(xShape);
  int64_t gammaShapeSize = GetShapeSize(gammaShape);
  int64_t mxscaleShapeSize = GetShapeSize(mxscaleShape);
  int64_t rstdShapeSize = GetShapeSize(rstdShape);

  std::vector<uint16_t> xHostData(xShapeSize, 0x3800);
  std::vector<uint16_t> gammaHostData(gammaShapeSize, 0x3e00);

  std::vector<uint8_t> yHostData(xShapeSize, 0);
  std::vector<uint8_t> mxscaleHostData(mxscaleShapeSize, 0);
  std::vector<float> rstdHostData(rstdShapeSize, 0);

  double epsilon = 1e-6;
  char roundMode[] = "rint";
  bool outputRstd = true;  // Set to true to output a valid rstdOut

  // Create x aclTensor
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
  CHECK_RET(ret == ACL_SUCCESS, releaseResources(); return ret);
  // Create gamma aclTensor
  ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
  CHECK_RET(ret == ACL_SUCCESS, releaseResources(); return ret);

  // Create y aclTensor (FLOAT8_E4M3FN)
  ret = CreateAclTensor(yHostData, xShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y);
  CHECK_RET(ret == ACL_SUCCESS, releaseResources(); return ret);
  // Create mxscale aclTensor (FLOAT8_E8M0)
  ret = CreateAclTensor(mxscaleHostData, mxscaleShape, &mxscaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale);
  CHECK_RET(ret == ACL_SUCCESS, releaseResources(); return ret);
  // Create rstd aclTensor
  ret = CreateAclTensor(rstdHostData, rstdShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);
  CHECK_RET(ret == ACL_SUCCESS, releaseResources(); return ret);

  // 3. Call the CANN operator library API
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  // Call the first-phase API of aclnnRmsNormDynamicMxQuant
  ret = aclnnRmsNormDynamicMxQuantGetWorkspaceSize(
      x, gamma, nullptr, epsilon, 0, roundMode, 36, outputRstd, y, mxscale, rstd, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS,
      LOG_PRINT("aclnnRmsNormDynamicMxQuantGetWorkspaceSize failed. ERROR: %d\n", ret); releaseResources(); return ret);
  // Allocate device memory based on the workspaceSize computed by the first-phase API
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); releaseResources(); return ret);
  }
  // Call the second-phase API of aclnnRmsNormDynamicMxQuant
  ret = aclnnRmsNormDynamicMxQuant(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS,
      LOG_PRINT("aclnnRmsNormDynamicMxQuant failed. ERROR: %d\n", ret); releaseResources(); return ret);
  // 4. (Boilerplate) Synchronously wait for the task to finish
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); releaseResources(); return ret);

  // 5. Obtain and check the output
  std::vector<uint8_t> yRet(xShapeSize, 0);
  std::vector<uint8_t> mxscaleRet(mxscaleShapeSize, 0);
  std::vector<float> rstdRet(rstdShapeSize, 0);
  ret = aclrtMemcpy(yRet.data(), yRet.size(), yDeviceAddr, yRet.size(), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y failed. ERROR: %d\n", ret); releaseResources(); return ret);
  ret = aclrtMemcpy(mxscaleRet.data(), mxscaleRet.size(), mxscaleDeviceAddr, mxscaleRet.size(),
                    ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mxscale failed. ERROR: %d\n", ret); releaseResources(); return ret);
  ret = aclrtMemcpy(rstdRet.data(), rstdRet.size() * sizeof(float), rstdDeviceAddr,
                    rstdRet.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy rstd failed. ERROR: %d\n", ret); releaseResources(); return ret);
  // x=0.5, gamma=1.5: FP16 affine=1.5, E4M3FN y=384 (0x7c).
  if (!CheckOutputs(yRet, mxscaleRet, rstdRet, 0x7c, 1.0 / std::sqrt(0.25 + epsilon))) {
    releaseResources();
    return 1;
  }
  ret = releaseResources();
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  LOG_PRINT("RmsNormDynamicMxQuant example PASSED\n");
  return 0;
}
```
