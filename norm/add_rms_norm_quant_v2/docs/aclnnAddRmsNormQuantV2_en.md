# aclnnAddRmsNormQuantV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:32:34.515Z pushedAt=2026-11-25T07:56:35.606Z nl=2 -->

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
- <term>Atlas inference products</term>: Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: The RmsNorm operator is a normalization operation commonly used in large models. Compared with the LayerNorm operator, it removes the mean subtraction part. The AddRmsNormQuant operator fuses the Add operator before RmsNorm with the Quantize operator after RmsNorm, reducing data movement operations. Compared with AddRmsNormQuant, the AddRmsNormQuantV2 operator adds the bias term `betaOptional` parameter and the RmsNorm normalization result output `rmsNormOut`.

- Formula:

  $$
  x_i={x1}_i+{x2}_i
  $$

  $$
  y_i=\frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * g_i + beta_i, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+eps}
  $$

  $$
  rmsNormOut_i=\frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * g_i
  $$

  - When divMode is true:

    $$
    y1Out=round((y/scales1)+zero\_points1)
    $$

    $$
    y2Out=round((y/scales2)+zero\_points2)
    $$

  - When divMode is false:

    $$
    y1Out=round((y*scales1)+zero\_points1)
    $$

    $$
    y2Out=round((y*scales2)+zero\_points2)
    $$

  > **Note**: `rmsNormOut` is the RmsNorm normalization result (excluding beta). For valid combinations of `betaOptional`, `xOut`, and `rmsNormOut`, see [Constraints](#constraints).

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnAddRmsNormQuantV2GetWorkspaceSize" API to obtain the workspace size required for the calculation and the executor that includes the operator calculation process. Then call the "aclnnAddRmsNormQuantV2" API to execute the calculation.

```Cpp
aclnnStatus aclnnAddRmsNormQuantV2GetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *gamma,
  const aclTensor *scales1,
  const aclTensor *scales2Optional,
  const aclTensor *zeroPoints1Optional,
  const aclTensor *zeroPoints2Optional,
  const aclTensor *betaOptional,
  int64_t          axis,
  double           epsilon,
  bool             divMode,
  aclTensor       *y1Out,
  aclTensor       *y2Out,
  aclTensor       *xOut,
  aclTensor       *rmsNormOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAddRmsNormQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAddRmsNormQuantV2GetWorkspaceSize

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
      <td>Indicates the source data tensor during the standardization process. Corresponds to `x1` in the formula.</td>
      <td>Supports an empty Tensor.</td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2 (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the source data tensor during the standardization process. Corresponds to `x2` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>The shape and data type remain consistent with `x1`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the weight tensor during the standardization process. Corresponds to `g` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>The shape remains consistent with the dimension of `x1` that requires norm (layer normalization). For other supported shapes and applicable use cases, see <a href="#constraints">Constraints</a>.</li><li>The data type remains consistent with `x1`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scales1 (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the scales tensor used to obtain y1Out during the quantization process. Corresponds to `scales1` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>The shape remains consistent with `gamma`, or is [1]. For specific applicable use cases, see <a href="#constraints">Constraints</a>.</li><li>When the value of the `divMode` parameter is True, the value of this parameter cannot be 0.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scales2Optional (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the scales tensor used to obtain y2Out during the quantization process. Corresponds to `scales2` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>Optional parameter. Supports passing a null pointer. The shape remains consistent with `scales1`. For the data type relationship and the combination constraint with `zeroPoints2Optional`, see <a href="#constraints">Constraints</a>.</li><li>When the value of the `divMode` parameter is True, the value of this parameter cannot be 0.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>zeroPoints1Optional (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the offset tensor used to obtain y1Out during the quantization process. Corresponds to `zero_points1` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>Optional parameter. Supports passing a null pointer. The shape remains consistent with `scales1`.</li></ul></td>
      <td>INT8, INT32, FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>zeroPoints2Optional (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the offset tensor used to obtain y2Out during the quantization process. Corresponds to `zero_points2` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>Optional parameter. Supports passing a null pointer. The shape remains consistent with `scales1`. For the data type relationship and the combination constraint with `scales2Optional`, see <a href="#constraints">Constraints</a>.</li></ul></td>
      <td>INT32, FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>betaOptional (const aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the bias term during the standardization process. Corresponds to `beta` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>Optional parameter. Supports passing a null pointer.</li><li>The shape and data type need to remain consistent with `gamma`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>axis (int64_t)</td>
      <td>Input</td>
      <td>Indicates the elementwise axis that requires quantization. Other axes perform broadcast. The specified axis cannot exceed the number of dimensions of the input `x1`. Currently only -1 is supported. Passing other values has no effect.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>The input eps in the formula, used to prevent division-by-zero errors. The data type is double. The value must be a finite positive number. It is recommended to pass a small positive number.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>divMode (bool)</td>
      <td>Input</td>
      <td>The parameter in the formula that determines whether the quantization formula uses division. The data type is bool.</td>
      <td>Supports True and False.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the quantization output Tensor. Corresponds to `y1Out` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>The shape is consistent with the input `x1`/`x2`.</li></ul></td>
      <td>INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the quantization output Tensor. Corresponds to `y2Out` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>The shape and data type remain consistent with `y1Out`.</li></ul></td>
      <td>INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>xOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the sum of x1 and x2. Corresponds to `x` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>For whether passing a null pointer is allowed and the combination constraint with other parameters, see <a href="#constraints">Constraints</a>.</li><li>When non-null, the shape and data type remain consistent with `x1`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rmsNormOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the result after RmsNorm (excluding beta). Corresponds to `rmsNormOut` in the formula.</td>
      <td><ul><li>Supports an empty Tensor.</li><li>Optional output. Supports passing a null pointer. When a null pointer is passed, rmsNormOut is not output. For the combination constraint with other parameters, see <a href="#constraints">Constraints</a>.</li><li>When non-null, the shape and data type remain consistent with `x1`.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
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
      <td>Returns the op executor, which includes the operator calculation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="310p" id7 -->
  - <term>Atlas inference products</term>:
    - Data type (for specific combinations, see [Constraints](#constraints)):
      - Input parameters `x1`, `x2`, and `gamma`, and output parameters `xOut` and `rmsNormOut` only support FLOAT16.
      - The input parameter `scales1` supports FLOAT16 and FLOAT32. `scales2Optional` only supports FLOAT32.
      - The optional parameter `zeroPoints1Optional` supports INT8 and INT32. `zeroPoints2Optional` only supports INT32.
      - Optional parameter `betaOptional` only supports FLOAT16.
      - The output parameters `y1Out` and `y2Out` only support INT8.
    - The input parameter `divMode` only supports True in the native V2 path. When `xOut` is non-null, `rmsNormOut` is null, and other parameters meet the V1 fallback path constraints, the API supports passing in False. It falls back to the V1 path and executes in multiplication mode.
  <!-- end id7 -->

  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
    - Data type (for specific combinations, see [Constraints](#constraints)):
      - The input parameters `x1`, `x2`, and `gamma` and output parameters `xOut` and `rmsNormOut` only support FLOAT16 and BFLOAT16.
      - The input parameter `scales1` supports FLOAT16, FLOAT32, and BFLOAT16. `scales2Optional` supports FLOAT32 and BFLOAT16.
      - The optional parameter `zeroPoints1Optional` supports INT8, INT32, and BFLOAT16. `zeroPoints2Optional` supports INT32 and BFLOAT16.
      - The optional parameter `betaOptional` only supports FLOAT16 and BFLOAT16.
      - The output parameters `y1Out` and `y2Out` only support INT8.
    - The input parameter `divMode` only supports True in the native V2 path. When `xOut` is non-null, `rmsNormOut` is null, and other parameters meet the V1 fallback path constraints, the API supports passing in False. It falls back to the V1 path and executes in multiplication mode.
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
      <td>If the passed parameter is a required input, output, or required attribute, and is a null pointer.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>
      The data type of the input or output is not within the supported range, the rank or dimension length exceeds the API limit, the shape of `y1Out`, `y2Out`, `xOut`, or `rmsNormOut` does not match that of `x1`, the shape of `gamma` does not match the dimensions of `x1` that require norm, or the parameter combination is not supported by the current product.
      On <term>Ascend 950PR&950DT products</term>, epsilon is not finite and positive after conversion to float32.
      </td>
    </tr>
  </tbody></table>

## aclnnAddRmsNormQuantV2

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
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnAddRmsNormQuantV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator calculation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The Stream that specifies the task to execute.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- This API receives specific Tensor shapes with rank 1-8. The `-1` and `[-2]` of dynamic shape/rank belong to the GE graph definition and must be concretized before calling this API. rank=0 scalars are not supported.
- When `scales2Optional` and `zeroPoints2Optional` are both null pointers, the second-pass quantization is not enabled. `y2Out` must still satisfy the non-null, shape, and dtype constraints in the parameter table, but no valid quantization result is written. It should not be read as a valid output. In graph mode, the corresponding `y2` is a placeholder output with shape `[1]`.
- Inputs marked as supporting non-contiguous in the parameter table are made contiguous by this API. Enabled outputs are written back to the view provided by the caller. For the layout convention of the GE graph path, see [Operator Description](../README.md).

<!-- npu="950" id15 -->
- For <term>Ascend 950PR&950DT products</term>, the RMS reduction covers the complete normalization tail axis corresponding to `gamma`. `axis=-1` does not restrict the reduction of a multi-dimensional `gamma` to the last dimension. Element value constraints (such as a non-zero scale in division quantization) are guaranteed by the caller. The API does not scan the Tensor element by element and return a dedicated parameter error code.
<!-- end id15 -->
- The size of each dimension in the shape of parameters `x1`, `x2`, `gamma`, `scales1`, `scales2Optional`, `zeroPoints1Optional`, `zeroPoints2Optional`, `betaOptional`, `y1Out`, `y2Out`, `xOut`, and `rmsNormOut` must not exceed the maximum INT32 value of 2147483647.

<!-- npu="950" id13 -->
- <term>Ascend 950PR&950DT products</term>: At least one of `xOut` and `rmsNormOut` must be non-null; `ACLNN_ERR_PARAM_NULLPTR` is returned if both are null. `xOut` may be null when `rmsNormOut` is non-null, and both outputs may be requested. Whether `rmsNormOut` is computed depends only on whether that output is requested.
- <term>Ascend 950PR&950DT products</term>: First-path per-tensor quantization is supported when `scales1` and the non-null `zeroPoints1Optional` both have shape `[1]`, `scales2Optional` and `zeroPoints2Optional` are null, and `divMode=True`. The same scale and zero point apply to every element of the complete normalized suffix. The dtype combination constraints still apply.
- <term>Ascend 950PR&950DT products</term>: support passing in a null pointer for `scales2Optional` while `zeroPoints2Optional` is non-null. In this case, `scales2` of the second quantization is processed as 1; that is, regardless of whether `divMode` is True or False, $y2Out=round(y+zero\_points2)$ always holds, and the shape of `y2Out` remains consistent with that of `x1`.
<!-- end id13 -->

<!-- npu="A3,910b,310p" id14 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>, and <term>Atlas inference products</term>: passing in only `zeroPoints2Optional` without `scales2Optional` is not supported; when `zeroPoints2Optional` is non-null, `scales2Optional` must also be non-null.
<!-- end id14 -->

<!-- npu="310p" id9 -->
- <term>Atlas inference products</term>: In the combination where the following quantization parameters have the same shape as `gamma`, the number of elements of `gamma` (that is, the product of the sizes of the dimensions of `x1` that require norm) must not be less than 32. The input does not support containing inf and NaN.
<!-- end id9 -->

<!-- npu="A3,910b" id17 -->
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: The following parameter combinations are supported, where N indicates the size of the last dimension of `x1`:
  - Single-element quantization parameter: the shape of `gamma` is [N] or [1, N]. `scales1` and `zeroPoints1Optional` are all mandatory with shape [1]. `scales2Optional` and `zeroPoints2Optional` are both null pointers. `divMode` is True. The output and bias must satisfy one of the following combinations:
    - `betaOptional` is mandatory and its shape is consistent with `gamma`. `xOut` is mandatory. `rmsNormOut` is a null pointer.
    - `betaOptional` and `xOut` are both null pointers. `rmsNormOut` is mandatory.

    In the above two combinations, `y1Out` and `y2Out` are all mandatory. `y2Out` has no valid quantization result.
  - Quantization parameter with the same shape as `gamma`: the shape of `gamma` is consistent with the dimension of `x1` that requires norm. The shape of `scales1` is consistent with `gamma`. `scales2Optional`, `zeroPoints1Optional`, and `zeroPoints2Optional` are optional. When non-null, their shape is consistent with `scales1`. `betaOptional` is optional. When non-null, its shape is consistent with `gamma`. `divMode` supports True and False. `y1Out`, `y2Out`, and `xOut` are all mandatory. `rmsNormOut` is a null pointer. When `scales2Optional` is non-null, `y2Out` is a valid quantization result. Otherwise, `y2Out` has no valid quantization result.
<!-- end id17 -->

<!-- npu="310p" id18 -->
- <term>Atlas inference products</term>: The combination where the quantization parameter has the same shape as `gamma` is supported: the shape of `gamma` is consistent with the dimension of `x1` that requires norm. The shape of `scales1` is consistent with `gamma`. `scales2Optional`, `zeroPoints1Optional`, and `zeroPoints2Optional` are optional. When non-null, their shape is consistent with `scales1`. `betaOptional` is optional. When non-null, its shape is consistent with `gamma`. `divMode` supports True and False. `y1Out`, `y2Out`, and `xOut` are all mandatory. `rmsNormOut` is a null pointer. When `scales2Optional` is non-null, `y2Out` is a valid quantization result. Otherwise, `y2Out` has no valid quantization result.
<!-- end id18 -->

<!-- npu="950" id16 -->
- On <term>Ascend 950PR&950DT products</term>, `betaOptional` and `rmsNormOut` are independent of each other:
  - When `rmsNormOut` is output, `betaOptional` can be present or absent.
  - When `rmsNormOut` is not output (a null pointer is passed in), `betaOptional` can still be present or absent.
  - The computation result of `rmsNormOut` is $\frac{1}{\operatorname{Rms}(\mathbf{x})} * x_i * g_i$, excluding the beta computation.
<!-- end id16 -->

- Data format description:

  It is recommended to use the ND format for all input and output tensors. Other data formats are converted to the ND format by the framework by default for processing.

- The supported data type combinations for each product model are as follows. The data types listed in the table are all the types passed when calling the API. Types separated by "," in the same cell can be selected arbitrarily, but each parameter must satisfy the combination in the same row. For parameters that allow passing a null pointer, the data type is checked only when non-null.

  <!-- npu="A3,910b" id10 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:

    | x1 data type | x2 data type | Gamma Data Type | scales1 Data Type | scales2Optional Data Type | zeroPoints1Optional Data Type | zeroPoints2Optional Data Type | betaOptional Data Type | y1Out Data Type | y2Out Data Type | xOut Data Type | rmsNormOut Data Type |
    | - | - | - | - | - | - | - | - | - | - | - | - |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | FLOAT16 | INT8 | INT8 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | INT8 | INT8 | BFLOAT16 | BFLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | BFLOAT16 | INT8 | INT8 | BFLOAT16 | BFLOAT16 |
  <!-- end id10 -->

  <!-- npu="310p" id11 -->
  - <term>Atlas inference products</term>:

    | x1 data type | x2 data type | Gamma Data Type | scales1 Data Type | scales2Optional Data Type | zeroPoints1Optional Data Type | zeroPoints2Optional Data Type | betaOptional Data Type | y1Out Data Type | y2Out Data Type | xOut Data Type | rmsNormOut Data Type |
    | - | - | - | - | - | - | - | - | - | - | - | - |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | FLOAT16 | INT8 | INT8 | FLOAT16 | FLOAT16 |
  <!-- end id11 -->

  <!-- npu="950" id12 -->
  - <term>Ascend 950PR&950DT products</term>:

    | x1 data type | x2 data type | Gamma Data Type | scales1 Data Type | scales2Optional Data Type | zeroPoints1Optional Data Type | zeroPoints2Optional Data Type | betaOptional Data Type | y1Out Data Type | y2Out Data Type | xOut Data Type | rmsNormOut Data Type |
    | - | - | - | - | - | - | - | - | - | - | - | - |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | FLOAT16 | INT8 | INT8 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | BFLOAT16 | INT8 | INT8 | BFLOAT16 | BFLOAT16 |
    | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | INT8 | INT8 | FLOAT32 | FLOAT32 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | INT8 | INT8 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | INT8 | INT8 | BFLOAT16 | BFLOAT16 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT16 | INT8 | INT8 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | BFLOAT16 | INT8 | INT8 | BFLOAT16 | BFLOAT16 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | FLOAT16 | HIFLOAT8 | HIFLOAT8 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | BFLOAT16 | HIFLOAT8 | HIFLOAT8 | BFLOAT16 | BFLOAT16 |
    | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | HIFLOAT8 | HIFLOAT8 | FLOAT32 | FLOAT32 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | HIFLOAT8 | HIFLOAT8 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | HIFLOAT8 | HIFLOAT8 | BFLOAT16 | BFLOAT16 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT16 | HIFLOAT8 | HIFLOAT8 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | BFLOAT16 | HIFLOAT8 | HIFLOAT8 | BFLOAT16 | BFLOAT16 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | FLOAT16 | FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | BFLOAT16 | FLOAT8_E5M2 | FLOAT8_E5M2 | BFLOAT16 | BFLOAT16 |
    | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT32 | FLOAT32 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT8_E5M2 | FLOAT8_E5M2 | BFLOAT16 | BFLOAT16 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT16 | FLOAT8_E5M2 | FLOAT8_E5M2 | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | BFLOAT16 | FLOAT8_E5M2 | FLOAT8_E5M2 | BFLOAT16 | BFLOAT16 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | FLOAT16 | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | INT8, INT32 | INT32 | BFLOAT16 | FLOAT8_E4M3FN | FLOAT8_E4M3FN | BFLOAT16 | BFLOAT16 |
    | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT32 | FLOAT32 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT8_E4M3FN | FLOAT8_E4M3FN | BFLOAT16 | BFLOAT16 |
    | FLOAT16 | FLOAT16 | FLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | FLOAT16 | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT16 | FLOAT16 |
    | BFLOAT16 | BFLOAT16 | BFLOAT16 | FLOAT16, FLOAT32 | FLOAT32 | FLOAT32 | FLOAT32 | BFLOAT16 | FLOAT8_E4M3FN | FLOAT8_E4M3FN | BFLOAT16 | BFLOAT16 |

    The data types of `x1`, `x2`, `gamma`, non-null `betaOptional`, non-null `xOut`, and non-null `rmsNormOut` must be consistent. The data types of `y1Out` and `y2Out` must be consistent. The data type combination of the two-pass quantization parameters is based on the combination in the same row of the table. `zeroPoints2Optional` does not support INT8.
  <!-- end id12 -->

- Deterministic computation:
  - aclnnAddRmsNormQuantV2 defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm_quant_v2.h"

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

class AclResources {
public:
    AclResources(int32_t deviceId, aclrtStream stream) : deviceId_(deviceId), stream_(stream) {}
    AclResources(const AclResources&) = delete;
    AclResources& operator=(const AclResources&) = delete;

    ~AclResources()
    {
        // An error after enqueueing work must not free memory still in use.
        auto ret = aclrtSynchronizeStream(stream_);
        if (ret != ACL_SUCCESS) {
            // Abort the remaining work; if that also fails, leave all resources to process exit.
            auto abortRet = aclrtStreamAbort(stream_);
            if (abortRet != ACL_SUCCESS) {
                LOG_PRINT("aclrtSynchronizeStream and aclrtStreamAbort failed. ERROR: %d, %d\n", ret, abortRet);
                return;
            }
        }
        if (executor_ != nullptr) {
            aclDestroyAclOpExecutor(executor_);
        }
        for (auto it = tensors_.rbegin(); it != tensors_.rend(); ++it) {
            aclDestroyTensor(*it);
        }
        for (auto it = allocations_.rbegin(); it != allocations_.rend(); ++it) {
            aclrtFree(*it);
        }
        aclrtDestroyStream(stream_);
        aclrtResetDevice(deviceId_);
        aclFinalize();
    }

    void OwnMemory(void* address) { allocations_.push_back(address); }
    void OwnTensor(aclTensor* tensor) { tensors_.push_back(tensor); }
    void OwnExecutor(aclOpExecutor* executor) { executor_ = executor; }
    void ReleaseExecutor() { executor_ = nullptr; }

private:
    int32_t deviceId_;
    aclrtStream stream_;
    aclOpExecutor* executor_ = nullptr;
    std::vector<void*> allocations_;
    std::vector<aclTensor*> tensors_;
};

template <typename T>
int CreateAclTensor(AclResources& resources, const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    resources.OwnMemory(*deviceAddr);

    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Calculate the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the aclCreateTensor API to create aclTensor.
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_FAILURE);
    resources.OwnTensor(*tensor);
    return 0;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
    // Fill in deviceId according to your actual device.
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    // Handle check according to your needs.
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    AclResources resources(deviceId, stream);
    // 2. Construct inputs and outputs. Custom construction is needed based on the API.
    std::vector<int64_t> xShape = {64, 32};
    std::vector<int64_t> gammaShape = {32};
    std::vector<int64_t> yShape = {64, 32};
    long long xShapeSize = GetShapeSize(xShape);
    long long gammaShapeSize = GetShapeSize(gammaShape);
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* betaDeviceAddr = nullptr;
    void* scales1DeviceAddr = nullptr;
    void* zeroPoints1DeviceAddr = nullptr;
    void* y1DeviceAddr = nullptr;
    void* y2DeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;
    void* rmsNormOutDeviceAddr = nullptr;
    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* beta = nullptr;
    aclTensor* scales1 = nullptr;
    aclTensor* zeroPoints1 = nullptr;
    aclTensor* y1 = nullptr;
    aclTensor* y2 = nullptr;
    aclTensor* x = nullptr;
    aclTensor* rmsNormOut = nullptr;
    std::vector<int16_t> x1HostData(xShapeSize, 0);
    std::vector<int16_t> x2HostData(xShapeSize, 0);
    std::vector<int16_t> gammaHostData(gammaShapeSize, 0);
    std::vector<int16_t> betaHostData(gammaShapeSize, 0);
    std::vector<float> scales1HostData(gammaShapeSize, 1);
    std::vector<int32_t> zeroPoints1HostData(gammaShapeSize, 100);
    std::vector<int8_t> y1HostData(xShapeSize, 0);
    std::vector<int8_t> y2HostData(xShapeSize, 0);
    std::vector<int16_t> xHostData(xShapeSize, 0);
    std::vector<int16_t> rmsNormOutHostData(xShapeSize, 0);
    float epsilon = 1e-6;
    int64_t axis = -1;
    bool divMode = true;
    // Create the x1 aclTensor.
    ret = CreateAclTensor(resources, x1HostData, xShape, &x1DeviceAddr, aclDataType::ACL_FLOAT16, &x1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the x2 aclTensor.
    ret = CreateAclTensor(resources, x2HostData, xShape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the gamma aclTensor.
    ret = CreateAclTensor(resources, gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the beta aclTensor.
    ret = CreateAclTensor(resources, betaHostData, gammaShape, &betaDeviceAddr, aclDataType::ACL_FLOAT16, &beta);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the scales1 aclTensor.
    ret = CreateAclTensor(resources, scales1HostData, gammaShape, &scales1DeviceAddr, aclDataType::ACL_FLOAT, &scales1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the zeroPoints1 aclTensor.
    ret = CreateAclTensor(resources, zeroPoints1HostData, gammaShape, &zeroPoints1DeviceAddr,
                                     aclDataType::ACL_INT32, &zeroPoints1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the y1 aclTensor.
    ret = CreateAclTensor(resources, y1HostData, yShape, &y1DeviceAddr, aclDataType::ACL_INT8, &y1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the y2 aclTensor.
    ret = CreateAclTensor(resources, y2HostData, yShape, &y2DeviceAddr, aclDataType::ACL_INT8, &y2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the x aclTensor.
    ret = CreateAclTensor(resources, xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the rmsNormOut aclTensor.
    ret = CreateAclTensor(resources, rmsNormOutHostData, xShape, &rmsNormOutDeviceAddr, aclDataType::ACL_FLOAT16,
                          &rmsNormOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // 3. Call the CANN operator library API. Modify it to the specific API.
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    // Call the first-phase API of aclnnAddRmsNormQuantV2.
    ret = aclnnAddRmsNormQuantV2GetWorkspaceSize(x1, x2, gamma, scales1, nullptr, zeroPoints1, nullptr, beta, axis,
                                                 epsilon, divMode, y1, y2, x, rmsNormOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddRmsNormQuantV2GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    resources.OwnExecutor(executor);
    // Allocate device memory according to the workspaceSize calculated by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        resources.OwnMemory(workspaceAddr);
    }
    // Call the second-phase API of aclnnAddRmsNormQuantV2.
    // The second stage consumes a non-repeatable executor, including on failure.
    resources.ReleaseExecutor();
    ret = aclnnAddRmsNormQuantV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddRmsNormQuantV2 failed. ERROR: %d\n", ret); return ret);
    // 4. (Boilerplate) Synchronously wait for the task to finish.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    // 5. Obtain the output value and copy the result on device-side memory to the host side. Modify it based on the specific API definition.
    auto size = GetShapeSize(yShape);
    std::vector<int8_t> resultData(size, 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), y1DeviceAddr, size * sizeof(int8_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
    }

    // All success and failure paths release owned resources on scope exit.
    return 0;
}
```
