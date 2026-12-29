# aclnnLayerNorm&aclnnLayerNormWithImplMode

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:31:57.229Z pushedAt=2026-11-25T07:56:35.597Z nl=2 -->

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
- <term>Atlas 200I/500 A2 inference products</term>: Supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Supported
<!-- end id6 -->

## Function

- Description: Performs normalization calculation with a mean of 0 and a standard deviation of 1 on the specified layer. Compared with aclnnLayerNorm, aclnnLayerNormWithImplMode allows you to select different normalization implementation strategies by configuring the implMode parameter, adapting to different use cases and performance requirements.

- Formula:

  $$
  out = \frac{x - \mathrm{E}[x]}{ \sqrt{\mathrm{Var}[x] + eps}} * weightOptional + biasOptional
  $$

  $$
  meanOutOptional = \mathrm{E}[x]
  $$

  $$
  rstdOutOptional = \frac{1}{ \sqrt{\mathrm{Var}[x] + eps}}
  $$

  Where E[x] represents the mean of the input, and Var[x] represents the variance of the input.

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call "aclnnLayerNormGetWorkspaceSize" or "aclnnLayerNormWithImplModeGetWorkspaceSize" to obtain the workspace size required for the calculation and the executor that includes the operator calculation process. Then call "aclnnLayerNorm" or "aclnnLayerNormWithImplMode" to execute the calculation.

```Cpp
aclnnStatus aclnnLayerNormGetWorkspaceSize(
  const aclTensor   *input,
  const aclIntArray *normalizedShape,
  const aclTensor   *weightOptional,
  const aclTensor   *biasOptional,
  double             eps,
  aclTensor         *out,
  aclTensor         *meanOutOptional,
  aclTensor         *rstdOutOptional,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```Cpp
aclnnStatus aclnnLayerNorm(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

```Cpp
aclnnStatus aclnnLayerNormWithImplModeGetWorkspaceSize(
  const aclTensor    *input,
  const aclIntArray  *normalizedShape,
  const aclTensor    *weightOptional,
  const aclTensor    *biasOptional,
  double              eps,
  aclTensor          *out,
  aclTensor          *meanOutOptional,
  aclTensor          *rstdOutOptional,
  int32_t             implMode,
  uint64_t           *workspaceSize,
  aclOpExecutor     **executor)
```

```Cpp
aclnnStatus aclnnLayerNormWithImplMode(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnLayerNormGetWorkspaceSize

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
      <th>input/output</th>
      <th>description</th>
      <th>Instruction</th>
      <th>data type</th>
      <th>data format</th>
      <th>dimension (shape)</th>
      <th>non-contiguous tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>input (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the input for the normalization calculation, corresponding to `x` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The shape is [A1,...,Ai,R1,...,Rj], where A1 to Ai indicate the dimensions that do not need normalization, and R1 to Rj indicate the dimensions that need normalization.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>normalizedShape (aclIntArray*)</td>
      <td>Input</td>
      <td>Indicates the dimensions that need normalization calculation.</td>
      <td>The value is [R1,...,Rj]. Its length is less than or equal to the shape length of the input `input`. It does not support being empty.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>weightOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Optional input parameter, indicating the weight for the normalization calculation. Corresponds to `weightOptional` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>When `weightOptional` is non-empty:<ul><li>The data type is the same as the input `input` or is FLOAT32. When `biasOptional` is present, the data type of `weightOptional` is the same as that of `biasOptional`.</li><li>The shape is equal to `normalizedShape`, which is [R1,...,Rj].</li></ul></li><li>When `weightOptional` is empty, the API internally constructs a tensor with shape [R1,...,Rj] and all data being 1.<ul><li>When `biasOptional` is present, the data type of `weightOptional` is the same as that of `biasOptional`.</li><li>When `biasOptional` is not present, the data type of `weightOptional` is the same as that of the input `input`.</li></ul></li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>biasOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Optional input parameter, indicating the offset for the normalization calculation. Corresponds to `biasOptional` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>When `biasOptional` is non-empty:<ul><li>The data type is the same as the input `input` or is FLOAT32. When `weightOptional` is present, the data type of `biasOptional` is the same as that of `weightOptional`.</li><li>The shape is equal to `normalizedShape`, which is [R1,...,Rj].</li></ul></li><li>When `biasOptional` is empty, the API internally constructs a tensor with shape [R1,...,Rj] and all data being 0.<ul><li>When `weightOptional` is present, the data type of `biasOptional` is the same as that of `weightOptional`.</li><li>When `weightOptional` is not present, the data type of `biasOptional` is the same as that of the input `input`.</li></ul></li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>eps (double)</td>
      <td>Input</td>
      <td>Indicates the value added to the denominator to ensure numerical stability. Corresponds to `eps` in the formula.</td>
      <td>It is converted to FLOAT32 and then participates in the calculation. If the extremely small positive value becomes 0 after conversion, the normalization result may be NaN when the variance is 0, and the reciprocal of standard deviation may be Inf.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the result of the normalization calculation. Corresponds to `out` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The shape needs to be equal to the shape of `input`, which is [A1,...,Ai,R1,...,Rj].</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>meanOutOptional (aclTensor*)</td>
      <td>Output</td>
      <td>Optional output, indicating the normalized mean. Corresponding to `meanOutOptional` in the formula.</td>
      <td><ul><li>Pass in `nullptr` to omit this output.</li><li>When a tensor is passed in, the shape is [A1,...,Ai,1,...,1], which contains j ones at the end. When the expected shape contains 0, an empty tensor of the corresponding shape is supported.</li><li>When `rstdOutOptional` is passed simultaneously, the two have the same shape.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rstdOutOptional (aclTensor*)</td>
      <td>Output</td>
      <td>Optional output, indicating the reciprocal of standard deviation after normalization. Corresponding to `rstdOutOptional` in the formula.</td>
      <td><ul><li>Pass in `nullptr` to omit this output.</li><li>When a tensor is passed in, the shape is [A1,...,Ai,1,...,1], which contains j ones at the end. When the expected shape contains 0, an empty tensor of the corresponding shape is supported.</li><li>When `meanOutOptional` is passed simultaneously, the two have the same shape.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size requested on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator calculation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="910,310p,310b" id7 -->
  - <term>Atlas training products</term>, <term>Atlas inference products</term>, <term>Atlas 200I/500 A2 inference products</term>: The data type of `input`, `weightOptional`, `biasOptional`, `out`, `meanOutOptional`, and `rstdOutOptional` does not support BFLOAT16.
  <!-- end id7 -->

- **Return Value**

  aclnnStatus: return status code. See [aclnn return code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>Error Code</th>
      <th>Error code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in input, normalizedShape, out, workspaceSize, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="8">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="8">161002</td>
      <td>The dimension of input, normalizedShape, weightOptional (when non-empty), biasOptional (when non-empty), out, meanOutOptional (when non-empty), or rstdOutOptional (when non-empty) exceeds 8.</td>
    </tr>
    <tr>
      <td>
        <ul>
          <li>input, out, or a non-null optional tensor (weightOptional, biasOptional, meanOutOptional, or rstdOutOptional) has an unsupported data type.</li>
          <li>The data type of a non-null weightOptional or biasOptional is neither FLOAT32 nor the data type of input.</li>
          <li>weightOptional and biasOptional are both non-null and have different data types.</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td>The dimension of normalizedShape is less than 1.</td>
    </tr>
    <tr>
      <td>weightOptional is non-empty and its shape is not equal to normalizedShape.</td>
    </tr>
    <tr>
      <td>biasOptional is non-empty and its shape is not equal to normalizedShape.</td>
    </tr>
    <tr>
      <td>The dimension of input is less than the dimension of normalizedShape.</td>
    </tr>
    <tr>
      <td>The corresponding dimension of input and normalizedShape is not equal when right-aligned.</td>
    </tr>
    <tr>
      <td>The shape of input and out is inconsistent.</td>
    </tr>
  </tbody></table>

## aclnnLayerNorm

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
      <td>Memory address of the workspace requested on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Size of the workspace requested on the Device, obtained by the first-phase API aclnnLayerNormGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor, which includes the operator calculation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream specifying the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## aclnnLayerNormWithImplModeGetWorkspaceSize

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
      <td>Indicates the input for the normalization calculation, corresponding to `x` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The shape is [A1,...,Ai,R1,...,Rj], where A1 to Ai indicate dimensions that do not need normalization, and R1 to Rj indicate dimensions that need normalization.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>normalizedShape (aclIntArray*)</td>
      <td>Input</td>
      <td>Indicates the dimensions that need normalization.</td>
      <td>The value is [R1,...,Rj], with a length less than or equal to the shape length of `input`. It does not support being empty.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>weightOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Optional input parameter, indicating the weight for the normalization calculation. Corresponds to `weightOptional` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>When `weightOptional` is non-empty:<ul><li>The data type is consistent with `input` or is FLOAT32, and when `biasOptional` is present, the data type of `weightOptional` is the same as that of `biasOptional`.</li><li>The shape is equal to `normalizedShape`, which is [R1,...,Rj].</li></ul></li><li>When `weightOptional` is empty, the API internally constructs a tensor with shape [R1,...,Rj] and all data equal to 1.<ul><li>When `biasOptional` is present, the data type of `weightOptional` is the same as that of `biasOptional`.</li><li>When `biasOptional` is not present, the data type of `weightOptional` is the same as that of `input`.</li></ul></li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>biasOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Optional input parameter, indicating the offset for the normalization calculation. Corresponds to `biasOptional` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>When `biasOptional` is non-empty:<ul><li>The data type is consistent with `input` or is FLOAT32, and when `weightOptional` is present, the data type of `biasOptional` is the same as that of `weightOptional`.</li><li>The shape is equal to `normalizedShape`, which is [R1,...,Rj].</li></ul></li><li>When `biasOptional` is empty, the API internally constructs a tensor with shape [R1,...,Rj] and all data equal to 0.<ul><li>When `weightOptional` is present, the data type of `biasOptional` is the same as that of `weightOptional`.</li><li>When `weightOptional` is not present, the data type of `biasOptional` is the same as that of `input`.</li></ul></li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>eps (double)</td>
      <td>Input</td>
      <td>Indicates the value added to the denominator to ensure numerical stability. Corresponds to `eps` in the formula.</td>
      <td>Converted to FLOAT32 before participating in the calculation. If the extremely small positive value becomes 0 after conversion, the normalization result may be NaN when the variance is 0, and the reciprocal of standard deviation may be Inf.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the result of the normalization calculation. Corresponds to `out` in the formula.</td>
      <td><ul><li>Supports empty tensors.</li><li>The shape must be equal to the shape of `input`, which is [A1,...,Ai,R1,...,Rj].</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>meanOutOptional (aclTensor*)</td>
      <td>Output</td>
      <td>Optional output, indicating the mean after normalization. Corresponds to `meanOutOptional` in the formula.</td>
      <td><ul><li>Pass in `nullptr` to omit this output.</li><li>When a tensor is passed in, the shape is [A1,...,Ai,1,...,1], with j ones at the end. When the expected shape contains 0, an empty tensor of the corresponding shape is supported.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rstdOutOptional (aclTensor*)</td>
      <td>Output</td>
      <td>Optional output, indicating the reciprocal of the standard deviation after normalization. Corresponds to `rstdOutOptional` in the formula.</td>
      <td><ul><li>Pass in `nullptr` to omit this output.</li><li>When a tensor is passed in, the shape is [A1,...,Ai,1,...,1], with j ones at the end. When the expected shape contains 0, an empty tensor of the corresponding shape is supported.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>implMode (int32_t)</td>
      <td>Input</td>
      <td>Indicates the computation mode used to specify the kernel selection.</td>
      <td>Supports configuration as 0, 1, or 2, with a default of 0. 0 indicates high-precision mode, 1 indicates high-performance mode, and 2 indicates the FLOAT16 computation mode. Use high-performance mode with caution because it causes precision loss. The FLOAT16 computation mode is supported only when all inputs are FLOAT16 simultaneously, and it has the lowest computation precision.</td>
      <td>INT32</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which includes the operator calculation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="910,310p,310b" id8 -->
  - <term>Atlas training products</term>, <term>Atlas inference products</term>, <term>Atlas 200I/500 A2 inference products</term>: The data type of `input`, `weightOptional`, `biasOptional`, `out`, `meanOutOptional`, and `rstdOutOptional` does not support BFLOAT16.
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
      <td>The passed-in input, normalizedShape, out, workspaceSize, or executor is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="10">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="10">161002</td>
      <td>The shape of input, normalizedShape, weightOptional (when non-empty), biasOptional (when non-empty), out, meanOutOptional (when non-empty), or rstdOutOptional (when non-empty) exceeds 8 dimensions.</td>
    </tr>
    <tr>
      <td>
        <ul>
          <li>input, out, or a non-null optional tensor (weightOptional, biasOptional, meanOutOptional, or rstdOutOptional) has an unsupported data type.</li>
          <li>The data type of a non-null weightOptional or biasOptional is neither FLOAT32 nor the data type of input.</li>
          <li>weightOptional and biasOptional are both non-null and have different data types.</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td>The dimension of normalizedShape is less than 1.</td>
    </tr>
    <tr>
      <td>weightOptional is non-empty and its shape is not equal to normalizedShape.</td>
    </tr>
    <tr>
      <td>biasOptional is non-empty and its shape is not equal to normalizedShape.</td>
    </tr>
    <tr>
      <td>The dimension of input is less than the dimension of normalizedShape.</td>
    </tr>
    <tr>
      <td>The shape of input and normalizedShape are not equal in the corresponding dimensions when right-aligned.</td>
    </tr>
    <tr>
      <td>The value of implMode is not within the range of 0, 1, and 2.</td>
    </tr>
    <tr>
      <td>The value of implMode is 2 and the data type of the input is not all FLOAT16.</td>
    </tr>
    <tr>
      <td>The shapes of input and out are inconsistent.</td>
    </tr>
  </tbody></table>

## aclnnLayerNormWithImplMode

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
      <td>Memory address of the workspace requested on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Size of the workspace requested on the Device side, obtained by the first-phase API aclnnLayerNormWithImplModeGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor that includes the operator calculation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- The shape of input, normalizedShape, weightOptional (when non-null), biasOptional (when non-null), out, meanOutOptional (when non-null), or rstdOutOptional (when non-null) does not exceed 8 dimensions.
- Deterministic computation:
  - aclnnLayerNorm defaults to a deterministic implementation.
  - aclnnLayerNormWithImplMode defaults to a deterministic implementation.

## Examples

The following is sample code for reference only. For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

- aclnnLayerNorm example:

  ```Cpp
  #include <iostream>
  #include <vector>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_layer_norm.h"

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
      // Boilerplate: resource initialization.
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
  int CreateAclTensorMem(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr)
  {
      auto size = GetShapeSize(shape) * sizeof(T);
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
      return 0;
  }

  template <typename T>
  void aclCreateTensorP(const std::vector<T>& shape, void** deviceAddr, aclDataType dataType, aclTensor** tensor)
  {
      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }
      *tensor = aclCreateTensor(
          shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
          *deviceAddr);
  }

  template <typename T>
  void aclCreateIntArrayP(const std::vector<T>& hostData, aclIntArray** intArray)
  {
      *intArray = aclCreateIntArray(hostData.data(), hostData.size());
  }

  int main()
  {
      // 1. (Boilerplate) Initialize the device/stream. Refer to the acl API manual.
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = Init(deviceId, &stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

      // 2. Construct the input and output. Customize the construction according to the API.
      std::vector<int64_t> xShape = {1, 2, 32};
      std::vector<int64_t> normShape = {32};
      std::vector<int64_t> meanShape = {1, 2, 1};
      void* xDeviceAddr = nullptr;
      void* weightDeviceAddr = nullptr;
      void* biasDeviceAddr = nullptr;
      void* outDeviceAddr = nullptr;
      void* meanDeviceAddr = nullptr;
      void* rstdDeviceAddr = nullptr;
      aclTensor* x = nullptr;
      aclIntArray* norm = nullptr;
      aclTensor* weight = nullptr;
      aclTensor* bias = nullptr;
      aclTensor* out = nullptr;
      aclTensor* mean = nullptr;
      aclTensor* rstd = nullptr;
      std::vector<float> xHostData(64, 2.0);
      std::vector<int64_t> normData = {32};
      std::vector<float> weightHostData(32, 1.0);
      std::vector<float> biasHostData(32, 0.0);
      std::vector<float> outHostData(64, 0.0);
      std::vector<float> meanHostData(2, 0.0);
      std::vector<float> rstdHostData(2, 0.0);
      double eps = 1e-5;

      ret = CreateAclTensorMem(xHostData, xShape, &xDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensorMem(weightHostData, normShape, &weightDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensorMem(biasHostData, normShape, &biasDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensorMem(outHostData, xShape, &outDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensorMem(meanHostData, meanShape, &meanDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      ret = CreateAclTensorMem(rstdHostData, meanShape, &rstdDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      aclCreateTensorP(xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
      aclCreateIntArrayP(normData, &norm);
      aclCreateTensorP(normShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
      aclCreateTensorP(normShape, &biasDeviceAddr, aclDataType::ACL_FLOAT, &bias);
      aclCreateTensorP(xShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
      aclCreateTensorP(meanShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &mean);
      aclCreateTensorP(meanShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);

      // 3. Call the CANN operator library API. Modify it to the specific API name.
      uint64_t workspaceSize = 0;
      aclOpExecutor* executor;
      // Call the first-phase API of aclnnLayerNorm.
      ret = aclnnLayerNormGetWorkspaceSize(x, norm, weight, bias, eps, out, mean, rstd, &workspaceSize, &executor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLayerNormGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
      void* workspaceAddr = nullptr;
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
      }
      // Call the second-phase API of aclnnLayerNorm.
      ret = aclnnLayerNorm(workspaceAddr, workspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLayerNorm failed. ERROR: %d\n", ret); return ret);

      // 4. (Boilerplate) Synchronously wait for the task to complete.
      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

      // 5. Obtain the output value and copy the result from the device side memory to the host side. Modify it according to the specific API definition.
      auto size = GetShapeSize(xShape);
      std::vector<float> resultData(size, 0);
      ret = aclrtMemcpy(
          resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(resultData[0]),
          ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy first result from device to host failed. ERROR: %d\n", ret);
                return ret);
      for (int64_t i = 0; i < size; i++) {
          LOG_PRINT("out result[%ld] is: %f\n", i, resultData[i]);
      }

      auto size1 = GetShapeSize(meanShape);
      std::vector<float> resultData1(size1, 0);
      ret = aclrtMemcpy(
          resultData1.data(), resultData1.size() * sizeof(resultData1[0]), meanDeviceAddr, size1 * sizeof(resultData1[0]),
          ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy second result from device to host failed. ERROR: %d\n", ret);
                return ret);
      for (int64_t i = 0; i < size1; i++) {
          LOG_PRINT("mean result[%ld] is: %f\n", i, resultData1[i]);
      }

      auto size2 = GetShapeSize(meanShape);
      std::vector<float> resultData2(size2, 0);
      ret = aclrtMemcpy(
          resultData2.data(), resultData2.size() * sizeof(resultData2[0]), rstdDeviceAddr, size2 * sizeof(resultData2[0]),
          ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy last result from device to host failed. ERROR: %d\n", ret);
                return ret);
      for (int64_t i = 0; i < size2; i++) {
          LOG_PRINT("rstd result[%ld] is: %f\n", i, resultData2[i]);
      }

      // 6. Release aclTensor and aclIntArray. Modify it according to the specific API definition.
      aclDestroyTensor(x);
      aclDestroyIntArray(norm);
      aclDestroyTensor(weight);
      aclDestroyTensor(bias);
      aclDestroyTensor(out);
      aclDestroyTensor(mean);
      aclDestroyTensor(rstd);

      // 7. Release device resources.
      aclrtFree(xDeviceAddr);
      aclrtFree(weightDeviceAddr);
      aclrtFree(biasDeviceAddr);
      aclrtFree(outDeviceAddr);
      aclrtFree(meanDeviceAddr);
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

- aclnnLayerNormWithImplMode example:

  ```Cpp
  #include <iostream>
  #include <vector>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_layer_norm.h"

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
      // Boilerplate: resource initialization.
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
  int CreateAclTensorMem(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr)
  {
      auto size = GetShapeSize(shape) * sizeof(T);
      // Call aclrtMalloc to request device side memory.
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      // Call aclrtMemcpy to copy the host side data to the device side memory.
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
      return 0;
  }

  template <typename T>
  void aclCreateTensorP(const std::vector<T>& shape, void** deviceAddr, aclDataType dataType, aclTensor** tensor)
  {
      // Calculate the strides of the contiguous tensor.
      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }

      // Call aclCreateTensor to create aclTensor.
      *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                                shape.data(), shape.size(), *deviceAddr);
  }

  template <typename T>
  void aclCreateIntArrayP(const std::vector<T>& hostData, aclIntArray** intArray)
  {
      // Call the API to create aclIntArray.
      *intArray = aclCreateIntArray(hostData.data(), hostData.size());
  }

  int main()
  {
      // 1. (Boilerplate) Initialize the device/stream. Refer to the acl API manual.
      // Fill in deviceId according to the actual device.
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = Init(deviceId, &stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

      // 2. Construct the input and output. Customize the construction according to the API.
      std::vector<int64_t> xShape = {1, 2, 32};
      std::vector<int64_t> normShape = {32};
      std::vector<int64_t> meanShape = {1, 2, 1};
      void* xDeviceAddr = nullptr;
      void* weightDeviceAddr = nullptr;
      void* biasDeviceAddr = nullptr;
      void* outDeviceAddr = nullptr;
      void* meanDeviceAddr = nullptr;
      void* rstdDeviceAddr = nullptr;
      aclTensor* x = nullptr;
      aclIntArray* norm = nullptr;
      aclTensor* weight = nullptr;
      aclTensor* bias = nullptr;
      aclTensor* out = nullptr;
      aclTensor* mean = nullptr;
      aclTensor* rstd = nullptr;
      std::vector<float> xHostData(64, 2.0);
      std::vector<int64_t> normData = {32};
      std::vector<float> weightHostData(32, 1.0);
      std::vector<float> biasHostData(32, 0.0);
      std::vector<float> outHostData(64, 0.0);
      std::vector<float> meanHostData(2, 0.0);
      std::vector<float> rstdHostData(2, 0.0);
      double eps = 1e-5;
      int32_t implMode = 0;

      // Create the x aclTensor.
      ret = CreateAclTensorMem(xHostData, xShape, &xDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // Create the weight aclTensor.
      ret = CreateAclTensorMem(weightHostData, normShape, &weightDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // Create the bias aclTensor.
      ret = CreateAclTensorMem(biasHostData, normShape, &biasDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // Create the out aclTensor.
      ret = CreateAclTensorMem(outHostData, xShape, &outDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // Create the mean aclTensor.
      ret = CreateAclTensorMem(meanHostData, meanShape, &meanDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // Create the rstd aclTensor.
      ret = CreateAclTensorMem(rstdHostData, meanShape, &rstdDeviceAddr);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      aclCreateTensorP(xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &x);
      aclCreateIntArrayP(normData, &norm);
      aclCreateTensorP(normShape, &weightDeviceAddr, aclDataType::ACL_FLOAT, &weight);
      aclCreateTensorP(normShape, &biasDeviceAddr, aclDataType::ACL_FLOAT, &bias);
      aclCreateTensorP(xShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out);
      aclCreateTensorP(meanShape, &meanDeviceAddr, aclDataType::ACL_FLOAT, &mean);
      aclCreateTensorP(meanShape, &rstdDeviceAddr, aclDataType::ACL_FLOAT, &rstd);

      // 3. Call the CANN operator library API. Modify it to the specific API name.
      uint64_t workspaceSize = 0;
      aclOpExecutor* executor;
      // Call the first-phase API of aclnnLayerNormWithImplMode.
      ret = aclnnLayerNormWithImplModeGetWorkspaceSize(x, norm, weight, bias, eps, out, mean, rstd, implMode,
                                                       &workspaceSize, &executor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLayerNormWithImplModeGetWorkspaceSize failed. ERROR: %d\n", ret);
                return ret);
      // Request device memory according to the workspaceSize calculated by the first-phase API.
      void* workspaceAddr = nullptr;
      if (workspaceSize > 0) {
          ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
      }
      // Call the second-phase API of aclnnLayerNormWithImplMode.
      ret = aclnnLayerNormWithImplMode(workspaceAddr, workspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnLayerNormWithImplMode failed. ERROR: %d\n", ret); return ret);

      // 4. (Boilerplate) Synchronously wait for the task to complete.
      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

      // 5. Obtain the output value and copy the result from the device side memory to the host side. Modify it according to the specific API.
      auto size = GetShapeSize(xShape);
      std::vector<float> resultData(size, 0);
      ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                        size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy first result from device to host failed. ERROR: %d\n", ret);
                return ret);
      for (int64_t i = 0; i < size; i++) {
          LOG_PRINT("out result[%ld] is: %f\n", i, resultData[i]);
      }

      auto size1 = GetShapeSize(meanShape);
      std::vector<float> resultData1(size1, 0);
      ret = aclrtMemcpy(resultData1.data(), resultData1.size() * sizeof(resultData1[0]), meanDeviceAddr,
                        size1 * sizeof(resultData1[0]), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy second result from device to host failed. ERROR: %d\n", ret);
                return ret);
      for (int64_t i = 0; i < size1; i++) {
          LOG_PRINT("mean result[%ld] is: %f\n", i, resultData1[i]);
      }

      auto size2 = GetShapeSize(meanShape);
      std::vector<float> resultData2(size2, 0);
      ret = aclrtMemcpy(resultData2.data(), resultData2.size() * sizeof(resultData2[0]), rstdDeviceAddr,
                        size2 * sizeof(resultData2[0]), ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy last result from device to host failed. ERROR: %d\n", ret);
                return ret);
      for (int64_t i = 0; i < size2; i++) {
          LOG_PRINT("rstd result[%ld] is: %f\n", i, resultData2[i]);
      }

      // 6. Release aclTensor and aclIntArray. Modify it according to the specific API definition.
      aclDestroyTensor(x);
      aclDestroyIntArray(norm);
      aclDestroyTensor(weight);
      aclDestroyTensor(bias);
      aclDestroyTensor(out);
      aclDestroyTensor(mean);
      aclDestroyTensor(rstd);

      // 7. Release device resources.
      aclrtFree(xDeviceAddr);
      aclrtFree(weightDeviceAddr);
      aclrtFree(biasDeviceAddr);
      aclrtFree(outDeviceAddr);
      aclrtFree(meanDeviceAddr);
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
