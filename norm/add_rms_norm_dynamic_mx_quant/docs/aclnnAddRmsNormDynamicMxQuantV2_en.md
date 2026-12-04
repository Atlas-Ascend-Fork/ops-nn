# aclnnAddRmsNormDynamicMxQuantV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:25:29.516Z pushedAt=2026-11-25T07:56:35.550Z nl=2 -->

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

- API function: Consistent with `aclnnAddRmsNormDynamicMxQuant`, with a new optional input x3Optional added to support three-way residual addition. When x3Optional is a null pointer, the V2 API behavior is exactly the same as `aclnnAddRmsNormDynamicMxQuant`. This API fuses the Add operator, RmsNorm normalization (which removes the mean subtraction compared with the LayerNorm operator), and DynamicMxQuant dynamic MX quantization into a single computation to reduce data movement: first perform addition on the inputs, then perform RmsNorm normalization, and finally perform dynamic MX quantization on the input tail axis in groups of blocksize=32, outputting the quantization result yOut, the addition result xOut, the quantization scale mxscaleOut, and the reciprocal of root mean square rstdOut. The computation algorithm of mxscaleOut is specified by scaleAlg (when dstType is FP8, both OCP and cuBLAS implementations are supported; when FP4, only OCP is supported). See the specific computation process in the formula below.
- Formula:

  If x3Optional is null:
  $
  x=x_{1}+x_{2}
  $

  When x3Optional is not empty (additions are performed in the order within brackets, matching residual addition semantics):
  $
  x=(x_{3}+x_{1})+x_{2}
  $

  $$
  y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(\mathbf{x})}\cdot gamma+beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  When scaleAlg is 0:

  - Group the RmsNorm output y along the trailing axis into groups of k = 32 numbers. Each group of k numbers $\{V_i\}_{i=1}^{k}$ is dynamically quantized to $\{mxscale,\{P_i\}_{i=1}^{k}\}$

    $$
    shared\_exp = floor(log_2(max_i(|V_i|))) - emax
    $$

    $$
    mxscale = 2^{shared\_exp}
    $$

    $$
    P_i = cast\_to\_dst\_type(V_i/mxscale, roundMode), \quad i = 1, 2, \ldots, k
    $$

  - emax: Exponent bits of the maximum normal number for the corresponding data type.

    |   DataType    | emax |
    | :-----------: | :--: |
    |  FLOAT4_E2M1  |  2   |
    |  FLOAT4_E1M2  |  0   |
    | FLOAT8_E4M3FN |  8   |
    |  FLOAT8_E5M2  |  15  |

  When scaleAlg is 1, only FP8 data types are involved:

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
    E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{ if} S_{fp32}^b \text{ is a normal number, and} E_{int}^b < 254 \text{ and} M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{ if} S_{fp32}^b \text{ is a subnormal number, and} M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{ otherwise} \end{cases}
    $

  - Calculate the block scale factor: $S_{ue8m0}^b=2^{E_{int}^b}$
  - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
  - Apply the final step to quantization: $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize` API to obtain the workspace size required for computation and the executor that includes the operator computation process, and then call the `aclnnAddRmsNormDynamicMxQuantV2` API to execute the computation.

```cpp
aclnnStatus aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *gamma,
  const aclTensor *beta,
  const aclTensor *x3Optional,
  double           epsilon,
  int64_t          scaleAlg,
  char            *roundMode,
  int64_t          dstType,
  bool            outputRstd,
  aclTensor       *yOut,
  aclTensor       *xOut,
  aclTensor       *mxscaleOut,
  aclTensor       *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnAddRmsNormDynamicMxQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize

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
      <td>x1 (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the source data tensor in the standardization process. Corresponds to x1 in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>For specific constraints, see Constraints.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2 (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the source data tensor in the standardization process. Corresponds to x2 in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>Shape and data type must be consistent with x1.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the weight tensor in the standardization process. Corresponds to gamma in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>Shape must be one-dimensional and must match the last dimension of x1.</li><li>Data type defaults to be consistent with input x1; if inconsistent, it is explicitly set to FLOAT32.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the bias term in the standardization process. Corresponds to beta in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>Optional parameter, supports passing null pointer.</li><li>If provided, shape and data type must be consistent with gamma.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x3Optional (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the optional input in the addition computation, the residual path. Corresponds to x3Optional in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>Optional parameter, supports passing null pointer.</li><li>When passing null pointer, the V2 API behavior is exactly the same as aclnnAddRmsNormDynamicMxQuant.</li><li>When not null, the formula becomes x = (x3Optional + x1) + x2, and shape and data type must be consistent with x1.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>Indicates the value added to the denominator to ensure numerical stability. Corresponds to epsilon in the formula.</td>
      <td><ul><li>It is recommended to pass a small positive number, such as 1e-6.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>Indicates the computation method of mxscaleOut, corresponding to scaleAlg in the formula.</td>
      <td><ul><li>Supports values 0 and 1. Value 0 indicates the Open Compute Project (OCP) implementation, and value 1 indicates the cuBLAS implementation.</li><li>When dstType is FLOAT4_E2M1/FLOAT4_E1M2, only value 0 is supported.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode (char*)</td>
      <td>Input</td>
      <td>Indicates the data conversion mode, corresponding to roundMode in the formula.</td>
      <td><ul><li>Does not support passing null pointer; a supported string must be explicitly passed.</li><li>When dstType is 35/36, only {"rint"} is supported.</li><li>When dstType is 40/41, {"rint", "floor", "round"} are supported.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>Indicates the type of yOut after the specified data conversion, corresponding to DType in the formula.</td>
      <td><ul><li>Input range is {35, 36, 40, 41}, corresponding to FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, and FLOAT4_E1M2 respectively.</li></ul></td>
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
      <td>Indicates the result after normalization and quantization, corresponding to Pi and di in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>Shape must be consistent with input x1.</li><li>Data type must be consistent with dstType.</li></ul></td>
      <td>FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>xOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the sum of x3Optional+x1+x2 (when x3Optional is null, the sum of x1+x2), corresponding to x in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>Shape and data type must be consistent with input x1.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>mxscaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the quantization scale corresponding to each group, corresponding to mxscale and Sb in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>On the tail axis, the shape is the corresponding value of x divided by blocksize=32 rounded up, with even padding applied, and the padding value is 0.</li><li>The remaining dimensions are consistent with the leading dimensions of input x1. The leading dimensions refer to the dimensions of x1 minus the dimensions of gamma, indicating the dimensions that do not require norm.</li><li>See Constraints for the specific computation process.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rstdOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the reciprocal of root mean square of the input addition result (including epsilon). Corresponds to the reciprocal of Rms(x) in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>When outputRstd is True, the number of dimensions is consistent with input x1. All dimensions except the last dimension are consistent with the corresponding dimensions of x1, and the last dimension is 1. Example of the relationship between rstdOut shape and x1 shape: if x1 shape is (2,3,4,8), then rstdOut shape is (2,3,4,1).</li><li>When outputRstd is False, nullptr is allowed; when a non-null pointer is passed, its content cannot be read as a valid computation result.</li></ul></td>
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
      <td>Returns the op executor, which includes the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: Returns the status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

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
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>The passed x1, x2, gamma, yOut, xOut, mxscaleOut, or roundMode is a null pointer.</td>
    </tr>
    <tr>
      <td>When outputRstd is True, the passed rstdOut is a null pointer.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>When x3Optional is not a null pointer and the length of each dimension of x1 except the last dimension is non-zero, the shape or data type of x3Optional is inconsistent with x1.</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_INNER_NULLPTR</td>
      <td rowspan="8">561103</td>
      <td>The number of dimensions or data type of the input or output parameter is out of range, or the data types of dstType and yOut do not match.</td>
    </tr>
    <tr>
      <td>The shapes of inputs x1 and x2 and outputs yOut and xOut are not exactly the same shape.</td>
    </tr>
    <tr>
      <td>The shapes of gamma and beta (if present) are not exactly the same shape, or the number of dimensions of either is not 1, or the axis length is not equal to the tail axis size of x1, or the types are not the same.</td>
    </tr>
    <tr>
      <td>The dimensions of gamma and the dimensions of x1 that require norm are not the same, or the dimensions of rstdOut and the dimensions of x1 that do not require norm are not the same, or the axis length of rstdOut corresponding to the normalization dimension of x1 is not 1.</td>
    </tr>
    <tr>
      <td>scaleAlg is not 0 or 1, or roundMode does not belong to {"rint", "floor", "round"}.</td>
    </tr>
    <tr>
      <td>When dstType is FP8, roundMode is not "rint".</td>
    </tr>
    <tr>
      <td>When dstType is fp4, scaleAlg is not 0, or the tail axis of input x1 is not divisible by 2.</td>
    </tr>
    <tr>
      <td>The number of dimensions of mxscaleOut is not equal to the number of dimensions of input x1 + 1, or the axis length does not comply with Constraints.</td>
    </tr>
  </tbody></table>

## aclnnAddRmsNormDynamicMxQuantV2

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
      <td>Workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which includes the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the Stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: Returns the status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- The shape of the input tensor must be a specific shape determined at call time, and the length of each dimension must be a non-negative integer.

- **Empty Tensor Description**
  - Except the last dimension, when the length of any dimension of x1 is 0, all valid outputs are empty tensors, the API returns success, and workspaceSize is 0.
  - When only the last dimension length of x1 is 0, yOut, xOut, and mxscaleOut are empty tensors; if outputRstd is True, the last dimension length of rstdOut is 1, the remaining dimensions are consistent with x1, and the elements are filled with NaN. For example, when x1 is `(2,0)`, rstdOut is `(2,1)`. When outputRstd is False, no valid rstdOut is produced.

- **Boundary Value Scenario Description**
  - When the input is Inf: 1. Output yOut is 0; 2. Output xOut is Inf; 3. Output mxscaleOut is 255, and the even padding value is 0; 4. When outputRstd is True, output rstdOut is 0.
  - When the input is NaN: 1. Output yOut is 0; 2. Output xOut is NaN; 3. Output mxscaleOut is 255, and the even padding value is 0; 4. When outputRstd is True, output rstdOut is NaN.
  - The preceding boundary value rules apply to x3Optional, x1, and x2.

- **Data Format Description**

  It is recommended to use the ND format for all input and output tensors. Other data formats are converted to the ND format by the framework by default for processing.

- **Supported Data Types by Product Model**

  <!-- npu="950" id7 -->
  - <term>Ascend 950PR&950DT products</term>:

    | `x1` data type | `x2` data type | `gamma` Data Type | `beta` Data Type | `x3Optional` Data Type | `yOut` Data Type | `xOut` Data Type | `mxscaleOut` Data Type | `rstdOut` Data Type |
    | ----------- | ----------- | -------------- | ------------- | ----------- | -------------- | ------------- | ------------------- | ---------------- |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16       | FLOAT16     | FLOAT4_E2M1    | FLOAT16       | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16       | FLOAT16     | FLOAT4_E1M2    | FLOAT16       | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16       | FLOAT16     | FLOAT8_E4M3FN  | FLOAT16       | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16     | FLOAT16        | FLOAT16       | FLOAT16     | FLOAT8_E5M2    | FLOAT16       | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16      | BFLOAT16    | FLOAT4_E2M1    | BFLOAT16      | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16      | BFLOAT16    | FLOAT4_E1M2    | BFLOAT16      | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16      | BFLOAT16    | FLOAT8_E4M3FN  | BFLOAT16      | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16    | BFLOAT16       | BFLOAT16      | BFLOAT16    | FLOAT8_E5M2    | BFLOAT16      | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16     | FLOAT32        | FLOAT32       | FLOAT16     | FLOAT4_E2M1    | FLOAT16       | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16     | FLOAT32        | FLOAT32       | FLOAT16     | FLOAT4_E1M2    | FLOAT16       | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16     | FLOAT32        | FLOAT32       | FLOAT16     | FLOAT8_E4M3FN  | FLOAT16       | FLOAT8_E8M0         | FLOAT32          |
    | FLOAT16     | FLOAT16     | FLOAT32        | FLOAT32       | FLOAT16     | FLOAT8_E5M2    | FLOAT16       | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16    | FLOAT32        | FLOAT32       | BFLOAT16    | FLOAT4_E2M1    | BFLOAT16      | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16    | FLOAT32        | FLOAT32       | BFLOAT16    | FLOAT4_E1M2    | BFLOAT16      | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16    | FLOAT32        | FLOAT32       | BFLOAT16    | FLOAT8_E4M3FN  | BFLOAT16      | FLOAT8_E8M0         | FLOAT32          |
    | BFLOAT16    | BFLOAT16    | FLOAT32        | FLOAT32       | BFLOAT16    | FLOAT8_E5M2    | BFLOAT16      | FLOAT8_E8M0         | FLOAT32          |

    Description: The data type of x3Optional is kept consistent with x1; if a null pointer is passed in for x3Optional, the x3Optional column in the preceding table does not take effect.

  <!-- end id7 -->

- The shape constraints of mxscaleOut are as follows:
  - rank(mxscaleOut) = rank(x1) + 1.
  - mxscaleOut.shape[-2] = ceil(ceil(x1.shape[-1] / 32) / 2), which indicates that the number of blocks after grouping the last axis of x1 by blocksize=32 is rounded up to an even number and then divided by 2.
  - mxscaleOut.shape[-1] = 2.
  - The other dimensions are the same as those of input x1.

- The shape constraints of x1 are as follows:
  - If the data type of output yOut is FLOAT4_E2M1 or FLOAT4_E1M2, the value of the last axis of x1 must be an even number.

- Constraints on x3Optional are as follows:
  - x3Optional is an optional input and supports passing in a null pointer. When a null pointer is passed in, the V2 API is equivalent to `aclnnAddRmsNormDynamicMxQuant`.
  - If x3Optional is not null, the shape and data type of x3Optional must be exactly the same as those of x1.
  - x3Optional supports non-contiguous tensors.

- Deterministic computation:
  - aclnnAddRmsNormDynamicMxQuantV2 defaults to a deterministic implementation.

## Examples

<!-- npu="950" id8 -->
For the general compilation process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md). The following steps apply to the `custom_nn` operator package built from the source code of this repository: save the code below as `example.cpp` and execute it in its directory. Replace `CANN_INSTALL_DIR` with the actual CANN installation directory, and point `CUSTOM_OP_DIR` to the custom operator package directory of this version; the header files and libraries must come from the same installation. g++ and <term>Ascend 950PR&950DT products</term> are required, and the example uses device 0.
<!-- end id8 -->

```bash
CANN_INSTALL_DIR=/path/to/Ascend/cann
CUSTOM_OP_DIR="${CANN_INSTALL_DIR}/vendors/custom_nn"
source "${CANN_INSTALL_DIR}/set_env.sh"
source "${CUSTOM_OP_DIR}/bin/set_env.bash"
g++ -std=c++11 -O2 example.cpp -o example \
    -I"${CANN_INSTALL_DIR}/include" -I"${CUSTOM_OP_DIR}/op_api/include" \
    -L"${CUSTOM_OP_DIR}/op_api/lib" -L"${CANN_INSTALL_DIR}/lib64" \
    -Wl,-rpath,"${CUSTOM_OP_DIR}/op_api/lib" -Wl,-rpath,"${CANN_INSTALL_DIR}/lib64" \
    -lcust_opapi -lnnopbase -lascendcl
./example
```

```cpp
#include <algorithm>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm_dynamic_mx_quant.h"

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
    // Boilerplate, resource initialization.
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

    // Call aclCreateTensor to create aclTensor.
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId according to the actual device.
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    // Handle check according to your needs.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    // 2. Construct inputs and outputs. Custom construction is required according to the API.
    std::vector<int64_t> xShape = {2, 64};
    std::vector<int64_t> gammaShape = {64};
    std::vector<int64_t> mxscaleShape = {2, 1, 2};

    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* x3OptionalDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;

    void* yDeviceAddr = nullptr;
    void* mxscaleDeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;

    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* x3Optional = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* y = nullptr;
    aclTensor* mxscale = nullptr;
    aclTensor* x = nullptr;

    int64_t xShapeSize = GetShapeSize(xShape);
    int64_t gammaShapeSize = GetShapeSize(gammaShape);
    int64_t mxscaleShapeSize = GetShapeSize(mxscaleShape);

    std::vector<short> x1HostData(xShapeSize, 0x3800);
    std::vector<short> x2HostData(xShapeSize, 0x3800);
    std::vector<short> x3OptionalHostData(xShapeSize, 0x3c00);
    std::vector<short> gammaHostData(gammaShapeSize, 0x3e00);

    std::vector<int8_t> yHostData(xShapeSize, 0);
    std::vector<int8_t> mxscaleHostData(mxscaleShapeSize, 0);
    std::vector<short> xHostData(xShapeSize, 0);

    float epsilon = 1e-6;

    // Create x1 aclTensor.
    ret = CreateAclTensor(x1HostData, xShape, &x1DeviceAddr, aclDataType::ACL_FLOAT16, &x1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create x2 aclTensor.
    ret = CreateAclTensor(x2HostData, xShape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create x3Optional aclTensor (optional input; pass non-null here to demonstrate the V2 x3Optional path).
    ret = CreateAclTensor(x3OptionalHostData, xShape, &x3OptionalDeviceAddr, aclDataType::ACL_FLOAT16, &x3Optional);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create gamma aclTensor.
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create y aclTensor (FLOAT8_E4M3FN).
    ret = CreateAclTensor(yHostData, xShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create mxscale aclTensor (FLOAT8_E8M0).
    ret = CreateAclTensor(mxscaleHostData, mxscaleShape, &mxscaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create x aclTensor.
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the CANN operator library API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    // Call the first-phase API of aclnnAddRmsNormDynamicMxQuantV2.
    // Pass nullptr for beta to indicate no bias; pass a non-null pointer for x3Optional to enable the V2 x = (x3Optional+x1)+x2 path.
    // Pass "rint" for roundMode (FP8 output only supports "rint"); pass nullptr for rstdOut (can be omitted when outputRstd=false).
    ret = aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize(
        x1, x2, gamma, nullptr, x3Optional, epsilon, 0, const_cast<char*>("rint"), 36, false, y, x, mxscale, nullptr, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    // Allocate device memory according to the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    // Call the second-phase API of aclnnAddRmsNormDynamicMxQuantV2.
    ret = aclnnAddRmsNormDynamicMxQuantV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAddRmsNormDynamicMxQuantV2 failed. ERROR: %d\n", ret); return ret);
    // 4. (Boilerplate) Synchronously wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output values and copy the results from device-side memory to the host side.
    auto size = GetShapeSize(xShape);
    std::vector<int8_t> yRet(size, 0);
    ret = aclrtMemcpy(
        yRet.data(), yRet.size() * sizeof(yRet[0]), yDeviceAddr, size * sizeof(int8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, yRet[i]);
    }

    // Validate all valid outputs for the fixed input of this example. outputRstd=false, so the invalid rstd is not read.
    // x=2.0, gamma=1.5, the normalization result converted to FP16 is 1.5; OCP scale=2^-8.
    // The E4M3FN encoding of y=384 is 0x7c, and the E8M0 encoding of scale is -8+127=0x77.
    const bool yMatches = std::all_of(yRet.begin(), yRet.end(), [](int8_t value) { return value == 0x7c; });
    std::vector<short> xRet(xShapeSize, 0);
    ret = aclrtMemcpy(xRet.data(), xRet.size() * sizeof(xRet[0]), xDeviceAddr,
                      xRet.size() * sizeof(xRet[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    const bool xMatches = ret == ACL_SUCCESS &&
        std::all_of(xRet.begin(), xRet.end(), [](short value) { return value == 0x4000; });
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("copy x from device to host failed. ERROR: %d\n", ret);
    }
    std::vector<int8_t> mxscaleRet(mxscaleShapeSize, 0);
    ret = aclrtMemcpy(mxscaleRet.data(), mxscaleRet.size() * sizeof(mxscaleRet[0]), mxscaleDeviceAddr,
                      mxscaleRet.size() * sizeof(mxscaleRet[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    const bool scaleMatches = ret == ACL_SUCCESS &&
        std::all_of(mxscaleRet.begin(), mxscaleRet.end(), [](int8_t value) { return value == 0x77; });
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("copy mxscale from device to host failed. ERROR: %d\n", ret);
    }
    const bool resultsMatch = yMatches && xMatches && scaleMatches;
    LOG_PRINT("Check yOut: %s, elements=%zu\n", yMatches ? "PASS" : "FAIL", yRet.size());
    LOG_PRINT("Check xOut: %s, elements=%zu\n", xMatches ? "PASS" : "FAIL", xRet.size());
    LOG_PRINT("Check mxscaleOut: %s, elements=%zu\n", scaleMatches ? "PASS" : "FAIL", mxscaleRet.size());
    LOG_PRINT("All valid outputs: %s\n", resultsMatch ? "PASS" : "FAIL");

    // 6. Release aclTensor.
    aclDestroyTensor(x1);
    aclDestroyTensor(x2);
    aclDestroyTensor(x3Optional);
    aclDestroyTensor(gamma);
    aclDestroyTensor(y);
    aclDestroyTensor(mxscale);
    aclDestroyTensor(x);

    // 7. Release device resources.
    aclrtFree(x1DeviceAddr);
    aclrtFree(x2DeviceAddr);
    aclrtFree(x3OptionalDeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(mxscaleDeviceAddr);
    aclrtFree(xDeviceAddr);

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return resultsMatch ? 0 : 1;
}
```
