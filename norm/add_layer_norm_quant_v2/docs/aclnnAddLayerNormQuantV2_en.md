# aclnnAddLayerNormQuantV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:26:06.986Z pushedAt=2026-11-25T07:56:35.561Z nl=2 -->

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

- Description: The LayerNorm operator is a common normalization operation in large models. The AddLayerNormQuantV2 operator fuses the Add operator before LayerNorm and the LayerNorm normalization output into one or two downstream quantization operators. This reduces data movement in and out. The downstream quantization operator of LayerNorm can be Quantize, AscendQuantV2, or DynamicQuant. The specific quantization operator type is determined by the attr input parameters divMode and quantMode. When there are two downstream quantization operators, the operator type, input/output dtype combination, and optional input combination of the two quantization operators must be completely consistent. Compared with [aclnnAddLayerNormQuant](../../add_layer_norm_quant/docs/aclnnAddLayerNormQuant.md), this API adds the LayerNorm output. Select the appropriate API based on the actual case.

- Formula:

  $$
  x = x1 + x2 + biasOptional
  $$

  $$
  y = {{x-E(x)}\over\sqrt {Var(x)+epsilon}} * gamma + beta
  $$

  - When the quantMode input is "static", the outputs outScales1Out and outScales2Out have no practical meaning. Depending on the divMode input, the fused quantization operator may be Quantize or AscendQuantV2.

    - When divMode is set to true, the fused quantization operator is Quantize, with the following formula:

      $$
      y1Out = round(y / scales1Optional + zeroPoints1Optional)
      $$

      $$
      y2Out = round(y / scales2Optional + zeroPoints2Optional), \quad \text{ if and only if scales2Optional exists}
      $$

    - When divMode is set to false, the fused quantization operator is AscendQuantV2, and the formula is as follows:

      $$
      y1Out = round(y * scales1Optional + zeroPoints1Optional)
      $$

      $$
      y2Out = round(y * scales2Optional + zeroPoints2Optional), \quad \text{ if and only if scales2Optional exists}
      $$

  - When quantMode is set to "dynamic", the inputs zeroPoints1Optional and zeroPoints2Optional have no practical significance. The fused quantization operator is DynamicQuant, and divMode is ineffective in this case:

    - If neither scales1Optional nor scales2Optional is provided, the outputs y2Out and scale2Out have no practical significance and can be ignored. The formula is as follows:

      $$
      outScales1Out = row\_max(abs(y))/127
      $$

      $$
      y1Out = round(y / outScales1Out)
      $$

    - If only scales1Optional is input, the outputs y2Out and scale2Out are meaningless and can be ignored. The corresponding formula is as follows:

      $$
      tmp1 = y * scales1Optional
      $$

      $$
      outScales1Out = row\_max(abs(tmp1))/127
      $$

      $$
      y1Out = round(tmp1 / outScales1Out)
      $$

    - If both scales1Optional and scales2Optional are present, y2Out and scale2Out are valid. The corresponding formula is as follows:

      $$
      tmp1 = y * scales1Optional, \quad tmp2 = y * scales2Optional
      $$

      $$
      outScales1Out = row\_max(abs(tmp1))/127, \quad outScales2Out = row\_max(abs(tmp2))/127
      $$

      $$
      y1Out = round(tmp1 / outScales1Out),\quad y2Out = round(tmp2 / outScales2Out)
      $$

      where row\_max denotes the maximum value of each row.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). The `aclnnAddLayerNormQuantV2GetWorkspaceSize` API must be called first to obtain the workspace size required for computation and the executor that includes the operator computation process. Then the `aclnnAddLayerNormQuantV2` API is called to execute the computation.

```Cpp
aclnnStatus aclnnAddLayerNormQuantV2GetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *gamma,
  const aclTensor *beta,
  const aclTensor *biasOptional,
  const aclTensor *scales1Optional,
  const aclTensor *scales2Optional,
  const aclTensor *zeroPoints1Optional,
  const aclTensor *zeroPoints2Optional,
  const char      *quantMode,
  double           epsilon,
  bool             additionalOutput,
  bool             divMode,
  aclTensor       *y1Out,
  aclTensor       *y2Out,
  aclTensor       *xOut,
  aclTensor       *layernormRes,
  aclTensor       *outScales1Out,
  aclTensor       *outScales2Out,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAddLayerNormQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAddLayerNormQuantV2GetWorkspaceSize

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
      <td>x1 (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the input of the addition computation in AddLayerNorm. The computation x1 + x2 + biasOptional is performed within the operator, and layer normalization is performed on the computation result. Corresponds to x1 in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>When quantMode = "static", the shape supports 1-8 dimensions, and the data type supports FLOAT32, FLOAT16, and BFLOAT16.</li><li>When quantMode = "dynamic", the shape supports 2-8 dimensions, and the data type supports FLOAT16 and BFLOAT16.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2 (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the input of the addition computation in AddLayerNorm. The computation x1 + x2 + biasOptional is performed within the operator, and layer normalization is performed on the computation result. Corresponds to x2 in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The data type and shape must be consistent with x1.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (aclTensor*)</td>
      <td>Input</td>
      <td>Indicates the gamma parameter in layer normalization. Corresponds to gamma in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>When quantMode = "static", the shape supports 1-8 dimensions.</li><li>When quantMode = "dynamic", the shape supports 2-8 dimensions.</li><li>The data type must be consistent with x1.</li><li>The data dimensions must be the same as the last few dimensions of x1 or be [1, the last dimension of x1]. In perTensor mode, the shape is [1, the last dimension of x1]. The number of dimensions of gamma must not exceed the number of dimensions of x1.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta (aclTensor*)</td>
      <td>Input</td>
      <td>Corresponds to beta in the LayerNorm formula. Indicates the beta parameter in layer normalization. Corresponds to beta in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>When quantMode = "static", the shape supports 1-8 dimensions.</li><li>When quantMode = "dynamic", the shape supports 2-8 dimensions.</li><li>The data type must be consistent with x1.</li><li>The shape must be consistent with gamma.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>biasOptional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Optional input parameter. An aclTensor that satisfies the following constraints can be passed in, or nullptr can be used as a placeholder to indicate that the optional input does not exist. Indicates the input of the addition computation in AddLayerNorm. The computation x1 + x2 + biasOptional is performed within the operator, and layer normalization is performed on the computation result. Corresponds to biasOptional in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>When quantMode = "static", the shape supports 1-8 dimensions.</li><li>When quantMode = "dynamic", the shape supports 2-8 dimensions.</li><li>The data type must be consistent with x1.</li><li>The shape can be consistent with gamma or x1. In perTensor mode, the shape is consistent with x1.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scales1Optional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Optional input parameter. Indicates the scale/smooth input in the first fused quantization operator. Corresponds to scales1Optional in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The shape can be consistent with gamma or be [1]. In perTensor mode, the shape is [1].</li><li>When an optional input parameter is passed in, see <a href="#constraints">Constraints</a> for the data type and value constraints.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scales2Optional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Optional input parameter. Indicates the scale/smooth input in the second fused quantization operator. Corresponds to scales2Optional in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The data type and shape must be consistent with scales1Optional.</li><li>When an optional input parameter is passed in, see <a href="#constraints">Constraints</a> for the value constraints.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>zeroPoints1Optional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Optional input parameter. Indicates the zeroPoints input in the first fused quantization operator. Valid only when quantMode = "static". Corresponds to zeroPoints1Optional in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The data type and shape must be consistent with scales1Optional.</li><li>When an optional input parameter is passed in, see <a href="#constraints">Constraints</a> for the value constraints.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>zeroPoints2Optional (aclTensor*)</td>
      <td>Optional input</td>
      <td>Optional input parameter. Indicates the zeroPoints input in the second fused quantization operator. Valid only when quantMode = "static". Corresponds to zeroPoints2Optional in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The data type and shape must be consistent with scales1Optional.</li><li>When an optional input parameter is passed in, see <a href="#constraints">Constraints</a> for the value constraints.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>quantMode (char*)</td>
      <td>Input</td>
      <td>Quantization mode. Determines whether the fused operator fuses a static or dynamic quantization operator. Corresponds to quantMode in the formula description. The value can be "static" or "dynamic".</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>Indicates epsilon in the corresponding LayerNorm. The value added to the denominator to ensure numerical stability. Corresponds to epsilon in the formula. No validation is performed for values greater than 0. When a value less than or equal to 0 is passed in, the operator executes normally (inf/NaN may be produced when the variance is 0), and only a warning is printed.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>additionalOutput (bool)</td>
      <td>Input</td>
      <td>Indicates whether to enable the output of x = x1 + x2 + biasOptional.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>divMode (bool)</td>
      <td>Input</td>
      <td>Valid only when quantMode = "static". Indicates whether the static quantization handles scale by multiplication or division. When true is passed in, division is performed on scale in the operator quantization computation. Corresponds to divMode in the formula description.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the result of the LayerNorm result output y quantized by the first-path quantization operator. Corresponds to y1Out in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The shape must be consistent with the input x1/x2.</li></ul></td>
      <td>INT8</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the result of the LayerNorm result output y quantized by the second-path quantization operator. Corresponds to y2Out in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>When scales2Optional is a null pointer, y2Out is a placeholder output. It is not written, and its shape is not validated.</li><li>In other cases, the shape must be consistent with the input x1/x2.</li></ul></td>
      <td>INT8</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>xOut (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the result output x of Add. Corresponds to x in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The data type and shape must be consistent with the input x1/x2.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>layernormRes (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the result output layernormRes of layernorm. Corresponds to y in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The data type and shape must be consistent with the input x1/x2.</li></ul></td>
      <td>FLOAT32, FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>outScales1Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the outScale result output of the first-path dynamic quantization computation. Valid only when quantMode = "dynamic". Corresponds to outScales1Out in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The shape is the prefix of the shape of input x1 after excluding the trailing dimensions occupied by gamma (number of dimensions = number of dimensions of x1 - number of dimensions of gamma).</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>0-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>outScales2Out (aclTensor*)</td>
      <td>Output</td>
      <td>Indicates the outScale result output of the second-path dynamic quantization computation. Valid only when quantMode = "dynamic". Corresponds to outScales2Out in the formula.</td>
      <td><ul><li>Supports empty tensor.</li><li>The shape is the prefix of the shape of input x1 after excluding the trailing dimensions occupied by gamma (number of dimensions = number of dimensions of x1 - number of dimensions of gamma).</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>0-7</td>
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
      <td>If the passed-in parameter is a required input, output, or required attribute, and it is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>The value of quantMode does not meet the constraints.</td>
    </tr>
    <tr>
      <td>The input data type combination is invalid. For valid data type combinations, see the constraints and description below.</td>
    </tr>
    <tr>
      <td>The shapes of x1, gamma, and outScales1Out satisfy any of the following conditions:
      <ol>
      <li>The dimensions of gamma are inconsistent with the last few dimensions of x1 (including two cases: the number of dimensions of gamma is greater than the number of dimensions of x1, and the trailing dimensions of gamma are not equal to those of x1; in the static perTensor case, when gamma is [1, N], the first dimension 1 is handled by broadcast and is excluded).</li>
      <li>When the quantization mode is dynamic, that is, the value of the input quantMode is "dynamic", the dimension of x1 is less than 2.</li>
      <li>When the quantization mode is dynamic, that is, the value of the input quantMode is "dynamic", the shape of outScales1Out is not the prefix of the shape of input x1 after excluding the trailing dimensions occupied by gamma (that is, the number of dimensions is not equal to the number of dimensions of x1 minus the number of dimensions of gamma, or the first few dimensions are inconsistent with x1).</li></ol></td>
    </tr>
    <tr>
      <td>The shapes of all input tensors satisfy any of the following equality relationships:
      <ol>
      <li>The shapes of x1, x2, xOut, layernormRes, and y1 are not the same. When the optional input scales2Optional exists, this condition is tightened to: the shapes of x1, x2, xOut, layernormRes, y1, and y2 are not the same.</li>
      <li>The shapes of gamma and beta are not the same.</li>
      <li>When biasOptional exists, its shape is different from both gamma and x1.</li>
      <li>When the quantization mode is dynamic, that is, the value of the input quantMode is "dynamic", and at the same time the optional input scales2Optional exists, the shape of outScales1Out is different from the shape of outScales2Out.</li>
      </ol>
      </td>
    </tr>
    <tr>
      <td>The existence of the optional inputs (scales1Optional, scales2Optional, zeroPoints1Optional, zeroPoints2Optional) does not satisfy the specific combination relationship.</td>
    </tr>
  </tbody></table>

## aclnnAddLayerNormQuantV2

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
      <td>The workspace size allocated on the Device side. Obtained by the first-phase API aclnnAddLayerNormQuantV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation process.</td>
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

- Product constraints:
  <!-- npu="950" id7 -->
  - <term>Ascend 950PR&950DT products</term>:
    - Supports `quantMode` values "static" or "dynamic". When `quantMode="dynamic"`, `gamma` supports 2-8 dimensions.
    - `quantMode="static"` supports perChannel and perTensor quantization modes, and `quantMode="dynamic"` supports perChannel mode only. In perChannel mode, the shapes of `scales1Optional`, `scales2Optional`, `zeroPoints1Optional`, and `zeroPoints2Optional` are consistent with `gamma`. In perTensor mode, the shape of the above inputs is `[1]`, and `gamma` is [1, the last dimension of x1].
    - The data type of `scales1Optional`, `scales2Optional`, `zeroPoints1Optional`, and `zeroPoints2Optional` can be consistent with `x1`, or be FLOAT32 (when `x1` is FLOAT16/BFLOAT16). For `quantMode="dynamic"`, they must be consistent with `x1` (FLOAT16 or BFLOAT16).
  <!-- end id7 -->

  <!-- npu="A3,910b" id8 -->
  - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
    - In the current scenario, `quantMode`, `additionalOutput`, and `divMode` only support `static`, `false`, and `false`, respectively.
    - In the current scenario, `scales2Optional` and `zeroPoints2Optional` only support empty.
    - In the current scenario, only the per-tensor quantization mode is supported, that is, the shape of `scales1Optional` and `zeroPoints1Optional` is [1], and the shape of `gamma` and `beta` is [1, the last dimension of x1].
    - In the current scenario, the data type of `scales1Optional` and `zeroPoints1Optional` must remain consistent with that of `x1`.
  <!-- end id8 -->

  <!-- npu="310p" id9 -->
  - <term>Atlas inference products</term>:
    - In the current scenario, `quantMode`, `additionalOutput`, and `divMode` only support `static`, `false`, and `false`, respectively.
    - In the current scenario, `scales2Optional` and `zeroPoints2Optional` only support empty.
    - In the current scenario, only the per-tensor quantization mode is supported, that is, the shape of `scales1Optional` and `zeroPoints1Optional` is [1], and the shape of `gamma` and `beta` is [1, the last dimension of x1].
    - In the current scenario, the data type of `scales1Optional` and `zeroPoints1Optional` must remain consistent with that of `x1`.
    - In the current scenario, the BFLOAT16 type is not supported.
    - The norm axis length of input parameters `x1` and `x2` must be greater than or equal to 32 bytes.
  <!-- end id9 -->

- Functional dimensions:

  * The optional inputs (scales1Optional, scales2Optional, zeroPoints1Optional, zeroPoints2Optional) support the following combinations:

    | scales1Optional | scales2Optional | zeroPoints1Optional | zeroPoints2Optional | quantMode | Whether Valid |
    | --------------- | --------------- | ------------------- | ------------------- | ----------------- | :------ |
    | T               | T               | T                   | T                   | "static"          | T       |
    | T               | T               | T                   | F                   | "static"          | F       |
    | T               | T               | F                   | T                   | "static"          | F       |
    | T               | T               | F                   | F                   | "static"          | T       |
    | T               | F               | T                   | T                   | "static"          | F       |
    | T               | F               | T                   | F                   | "static"          | T       |
    | T               | F               | F                   | T                   | "static"          | F       |
    | T               | F               | F                   | F                   | "static"          | T       |
    | F               | X               | X                   | X                   | "static"          | F       |
    | T               | T               | F                   | F                   | "dynamic"         | T       |
    | T               | F               | F                   | F                   | "dynamic"         | T       |
    | F               | T               | F                   | F                   | "dynamic"         | F       |
    | F               | F               | F                   | F                   | "dynamic"         | T       |
    | X               | X               | T                   | X                   | "dynamic"         | F       |
    | X               | X               | X                   | T                   | "dynamic"         | F       |

    Where:

    - `T` indicates that the optional input exists or the combination mode is valid.
    - `F` indicates that the optional input does not exist or the combination is invalid.
    - `X` indicates that either case is valid.
- Data type support description:

  - When `quantMode` is "static":

    | x1 data type | x2 data type | Gamma Data Type | Beta Data Type | Data Type Of Bias | Data Type Of scale1 | Data Type Of scale2 | Data Type Of zeroPoints1 | Data Type Of zeroPoints2  | Data Type Of y1 | Data Type Of y2 | x data type | Data Type Of layernormRes | Data Type Of outScale1 | Data Type Of outScale2 |
    | ---------- | --------- | ------------- | ----------- | ------------ | -------------- | -------------- | ------------------ | -------------------| ------------------- | --------- | ---------- | --------- | ----------------- | :--------------- |
    | FLOAT16    | FLOAT16   | FLOAT16    | FLOAT16    | FLOAT16    | FLOAT16        | FLOAT16        | FLOAT16            | FLOAT16         |     INT8      | INT8       | FLOAT16     | FLOAT16       | FLOAT32           | FLOAT32          |
    | BFLOAT16   | BFLOAT16  | BFLOAT16   | BFLOAT16   | BFLOAT16   | BFLOAT16       | BFLOAT16       | BFLOAT16           | BFLOAT16         |     INT8      | INT8       | BFLOAT16    | BFLOAT16      | FLOAT32           | FLOAT32          |
    | FLOAT32    | FLOAT32   | FLOAT32    | FLOAT32    | FLOAT32    | FLOAT32        | FLOAT32        | FLOAT32            | FLOAT32          |     INT8      | INT8       | FLOAT32     | FLOAT32       | FLOAT32           | FLOAT32          |
    | FLOAT16    | FLOAT16   | FLOAT16    | FLOAT16    | FLOAT16    | FLOAT32        | FLOAT32        | FLOAT32            | FLOAT32          |     INT8      | INT8       | FLOAT16     | FLOAT16       | FLOAT32           | FLOAT32          |
    | BFLOAT16   | BFLOAT16  | BFLOAT16   | BFLOAT16   | BFLOAT16   | FLOAT32        | FLOAT32        | FLOAT32            | FLOAT32          |     INT8      | INT8       | BFLOAT16    | BFLOAT16       | FLOAT32           | FLOAT32          |

  - When `quantMode` is "dynamic":

    | x1 data type | x2 data type | Gamma Data Type | Beta Data Type | Data Type Of Bias | Data Type Of scale1 | Data Type Of scale2 | Data Type Of zeroPoints1 | Data Type Of zeroPoints2 | Data Type Of y1 | Data Type Of y2 | x data type | Data Type Of layernormRes | Data Type Of outScale1 | Data Type Of outScale2 |
    | ---------- | --------- | ------------- | ----------- | ------------ | -------------- | -------------- | ------------------ |     ------------------- | ------------------- | --------- | ---------- | --------- | ----------------- | :--------------- |
    | FLOAT16    | FLOAT16   | FLOAT16       | FLOAT16     | FLOAT16      | FLOAT16        | FLOAT16      | FLOAT16         | FLOAT16           |     INT8      | INT8       | FLOAT16     | FLOAT16           | FLOAT32           | FLOAT32          |
    | BFLOAT16   | BFLOAT16  | BFLOAT16      | BFLOAT16    | BFLOAT16     | BFLOAT16       | BFLOAT16     | BFLOAT16        | BFLOAT16          |     INT8      | INT8       | BFLOAT16    | BFLOAT16          | FLOAT32           | FLOAT32          |

- Deterministic computation:

  - aclnnAddLayerNormQuantV2 defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_layer_norm_quant_v2.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)              \
    do {                                     \
        std::printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

uint16_t FloatToFp16(float value)
{
    uint32_t x;
    memcpy(&x, &value, sizeof(x));
    uint16_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = x & 0x7FFFFF;
    if (exp <= 0)
        return sign;
    if (exp >= 31)
        return sign | 0x7C00;
    return sign | (exp << 10) | (mantissa >> 13);
}

float Fp16ToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mantissa = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        f = sign;
    } else if (exp == 31) {
        f = sign | 0x7F800000 | (mantissa << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (mantissa << 13);
    }
    float result;
    memcpy(&result, &f, sizeof(result));
    return result;
}

std::vector<uint16_t> MakeFp16Data(size_t size, float value)
{
    uint16_t fp16Val = FloatToFp16(value);
    return std::vector<uint16_t>(size, fp16Val);
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // Boilerplate. Initialize resources; on failure, release resources allocated in this function to avoid context leak.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        aclFinalize();
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        aclrtResetDevice(deviceId);
        aclFinalize();
        return ret;
    }
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
        *deviceAddr = nullptr;
        return ret;
    }
    // Call aclrtMemcpy to copy host data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        // Free the device memory allocated in this call when copy fails, so the caller does not hold an invalid address.
        aclrtFree(*deviceAddr);
        *deviceAddr = nullptr;
        return ret;
    }

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create the aclTensor.
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. (Boilerplate) device/stream initialization, see the ACL API manual.
    // Fill in deviceId according to the actual device.
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = Init(deviceId, &stream);
    // Init already releases resources on failure; return directly here.
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct inputs and outputs according to the API definition. This example uses no optional bias input.
    float eps = 1e-6;
    bool additionalOut = false;
    bool divMode = false;
    const char* quantMode = "static";

    std::vector<int64_t> xShape = {1, 32};
    std::vector<int64_t> gammaShape = {1, 32};
    std::vector<int64_t> scaleShape = {1, 32};

    std::vector<int64_t> reduceShape = {1};

    // Declare and initialize all resource handles as null, so failure paths can also release them via the cleanup label.
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* betaDeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* biasDeviceAddr = nullptr;
    void* s1DeviceAddr = nullptr;
    void* z1DeviceAddr = nullptr;

    // Device addresses for outputs used in the no-bias case.
    void* y1DeviceAddr = nullptr;
    void* y2DeviceAddr = nullptr;
    void* xDeviceAddr = nullptr;
    void* layernormResDeviceAddr = nullptr;
    void* outScales1DeviceAddr = nullptr;
    void* outScales2DeviceAddr = nullptr;

    void* workspaceAddr = nullptr;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* beta = nullptr;
    aclTensor* gamma = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* s1 = nullptr;
    aclTensor* z1 = nullptr;

    // aclTensors used in the no-bias case.
    aclTensor* y1 = nullptr;
    aclTensor* y2 = nullptr;
    aclTensor* x = nullptr;
    aclTensor* layernormRes = nullptr;
    aclTensor* outScales1 = nullptr;
    aclTensor* outScales2 = nullptr;

    int64_t xShapeSize = GetShapeSize(xShape);
    int64_t gammaShapeSize = GetShapeSize(gammaShape);
    int64_t scaleShapeSize = GetShapeSize(scaleShape);
    int64_t reduceShapeSize = GetShapeSize(reduceShape);
    int64_t y1Size = GetShapeSize(xShape);
    int64_t xSize = GetShapeSize(xShape);
    int64_t layernormResSize = GetShapeSize(xShape);

    std::vector<uint16_t> x1HostData = MakeFp16Data(xShapeSize, 1.0f);
    std::vector<uint16_t> x2HostData = MakeFp16Data(xShapeSize, 1.0f);
    std::vector<uint16_t> gammaHostData = MakeFp16Data(gammaShapeSize, 1.0f);
    std::vector<uint16_t> betaHostData = MakeFp16Data(gammaShapeSize, 1.0f);
    std::vector<uint16_t> biasHostData = MakeFp16Data(gammaShapeSize, 1.0f);

    std::vector<uint16_t> s1HostData = MakeFp16Data(scaleShapeSize, 1.0f);
    std::vector<uint16_t> z1HostData = MakeFp16Data(scaleShapeSize, 1.0f);

    // Host data used in the no-bias case.
    std::vector<int8_t> y1HostData(xShapeSize, 0);
    std::vector<int8_t> y2HostData(xShapeSize, 0);
    std::vector<uint16_t> xHostData(xShapeSize, 0);
    std::vector<uint16_t> layernormResHostData(xShapeSize, 0);
    std::vector<float> outScales1HostData(reduceShapeSize, 0);
    std::vector<float> outScales2HostData(reduceShapeSize, 0);

    // Result buffers are also declared up front so that goto cleanup never jumps over initialized local variables.
    std::vector<int8_t> resultDataY1(xShapeSize, 0);
    std::vector<int8_t> resultDataY2(xShapeSize, 0);
    std::vector<uint16_t> resultDataX(xShapeSize, 0);
    std::vector<uint16_t> resultDataLayernormRes(xShapeSize, 0);

    // Create input aclTensors.
    ret = CreateAclTensor(x1HostData, xShape, &x1DeviceAddr, aclDataType::ACL_FLOAT16, &x1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(x2HostData, xShape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(gammaHostData, gammaShape, &gammaDeviceAddr, aclDataType::ACL_FLOAT16, &gamma);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(betaHostData, gammaShape, &betaDeviceAddr, aclDataType::ACL_FLOAT16, &beta);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(biasHostData, gammaShape, &biasDeviceAddr, aclDataType::ACL_FLOAT16, &bias);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(s1HostData, scaleShape, &s1DeviceAddr, aclDataType::ACL_FLOAT16, &s1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(z1HostData, scaleShape, &z1DeviceAddr, aclDataType::ACL_FLOAT16, &z1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    // Create output aclTensors for the no-bias case.
    ret = CreateAclTensor(y1HostData, xShape, &y1DeviceAddr, aclDataType::ACL_INT8, &y1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(y2HostData, xShape, &y2DeviceAddr, aclDataType::ACL_INT8, &y2);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT16, &x);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(layernormResHostData, xShape, &layernormResDeviceAddr, aclDataType::ACL_FLOAT16,
                          &layernormRes);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(outScales1HostData, reduceShape, &outScales1DeviceAddr, aclDataType::ACL_FLOAT, &outScales1);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);
    ret = CreateAclTensor(outScales2HostData, reduceShape, &outScales2DeviceAddr, aclDataType::ACL_FLOAT, &outScales2);
    CHECK_RET(ret == ACL_SUCCESS, goto cleanup);

    // Example of calling aclnnAddLayerNormQuantV2.

    // 1. Example without the optional bias input.
    // Call the first-stage interface of aclnnAddLayerNormQuantV2.
    ret = aclnnAddLayerNormQuantV2GetWorkspaceSize(x1, x2, gamma, beta, nullptr, s1, nullptr, z1, nullptr, quantMode,
                                                   eps, additionalOut, divMode, y1, y2, x, layernormRes, outScales1,
                                                   outScales2, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLayerNormQuantV2GetWorkspaceSize failed. ERROR: %d\n", ret);
              goto cleanup);

    // 2. Allocate device memory according to workspaceSize returned by the first-stage interface.
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); goto cleanup);
    }
    // 3. Call the second-stage interface of aclnnAddLayerNormQuantV2.
    ret = aclnnAddLayerNormQuantV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddLayerNormQuantV2 failed. ERROR: %d\n", ret); goto cleanup);

    // 4. (Boilerplate) Synchronize to wait for task completion.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); goto cleanup);

    // 5. Copy the output results from device to host according to the API definition.

    ret = aclrtMemcpy(resultDataY1.data(), resultDataY1.size() * sizeof(resultDataY1[0]), y1DeviceAddr,
                      y1Size * sizeof(resultDataY1[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from Device to host failed. ERROR: %d\n", ret); goto cleanup);
    LOG_PRINT("==== AddLayerNormQuantV2 y1 output\n");
    for (int64_t i = 0; i < y1Size; i++) {
        LOG_PRINT("result[%ld] is: %d\n", i, resultDataY1[i]);
    }

    // y2 has no actual meaning in this example: scales2 and zeroPoints2 are passed as nullptr to GetWorkspaceSize.
    // Per README "when scales2 is absent, y2Out is meaningless and can be ignored", y2 is not read or printed,
    // to avoid printing undefined output.
    LOG_PRINT("==== AddLayerNormQuantV2 y2 output: skipped (scales2 is nullptr, y2Out is undefined)\n");

    // x is valid only when additionalOut=true: per additionalOutput in aclnn_add_layer_norm_quant_v2.h,
    // when it is false the operator does not write xOut, so xOut contains dirty data and must not be read or printed.
    if (additionalOut) {
        ret = aclrtMemcpy(resultDataX.data(), resultDataX.size() * sizeof(resultDataX[0]), xDeviceAddr,
                          xSize * sizeof(resultDataX[0]), ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from Device to host failed. ERROR: %d\n", ret);
                  goto cleanup);
        LOG_PRINT("==== AddLayerNormQuantV2 x output\n");
        for (int64_t i = 0; i < xSize; i++) {
            LOG_PRINT("result[%ld] is: %f\n", i, Fp16ToFloat(resultDataX[i]));
        }
    } else {
        LOG_PRINT("==== AddLayerNormQuantV2 x output: skipped (additionalOut=false, xOut is undefined)\n");
    }

    ret = aclrtMemcpy(resultDataLayernormRes.data(), resultDataLayernormRes.size() * sizeof(resultDataLayernormRes[0]),
                      layernormResDeviceAddr, layernormResSize * sizeof(resultDataLayernormRes[0]),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from Device to host failed. ERROR: %d\n", ret); goto cleanup);
    LOG_PRINT("==== AddLayerNormQuantV2 layernormRes output\n");
    for (int64_t i = 0; i < layernormResSize; i++) {
        LOG_PRINT("result[%ld] is: %f\n", i, Fp16ToFloat(resultDataLayernormRes[i]));
    }

cleanup:
    // 6. Destroy aclTensor and aclScalar according to the API definition; both success and failure paths release here.
    if (x1 != nullptr) {
        aclDestroyTensor(x1);
    }
    if (x2 != nullptr) {
        aclDestroyTensor(x2);
    }
    if (beta != nullptr) {
        aclDestroyTensor(beta);
    }
    if (gamma != nullptr) {
        aclDestroyTensor(gamma);
    }
    if (bias != nullptr) {
        aclDestroyTensor(bias);
    }
    if (s1 != nullptr) {
        aclDestroyTensor(s1);
    }
    if (z1 != nullptr) {
        aclDestroyTensor(z1);
    }

    if (y1 != nullptr) {
        aclDestroyTensor(y1);
    }
    if (y2 != nullptr) {
        aclDestroyTensor(y2);
    }
    if (x != nullptr) {
        aclDestroyTensor(x);
    }
    if (layernormRes != nullptr) {
        aclDestroyTensor(layernormRes);
    }
    if (outScales1 != nullptr) {
        aclDestroyTensor(outScales1);
    }
    if (outScales2 != nullptr) {
        aclDestroyTensor(outScales2);
    }

    // 7. Release device resources according to the API definition.
    if (x1DeviceAddr != nullptr) {
        aclrtFree(x1DeviceAddr);
    }
    if (x2DeviceAddr != nullptr) {
        aclrtFree(x2DeviceAddr);
    }
    if (gammaDeviceAddr != nullptr) {
        aclrtFree(gammaDeviceAddr);
    }
    if (betaDeviceAddr != nullptr) {
        aclrtFree(betaDeviceAddr);
    }
    if (biasDeviceAddr != nullptr) {
        aclrtFree(biasDeviceAddr);
    }
    if (s1DeviceAddr != nullptr) {
        aclrtFree(s1DeviceAddr);
    }
    if (z1DeviceAddr != nullptr) {
        aclrtFree(z1DeviceAddr);
    }

    if (y1DeviceAddr != nullptr) {
        aclrtFree(y1DeviceAddr);
    }
    if (y2DeviceAddr != nullptr) {
        aclrtFree(y2DeviceAddr);
    }
    if (xDeviceAddr != nullptr) {
        aclrtFree(xDeviceAddr);
    }
    if (layernormResDeviceAddr != nullptr) {
        aclrtFree(layernormResDeviceAddr);
    }
    if (outScales1DeviceAddr != nullptr) {
        aclrtFree(outScales1DeviceAddr);
    }
    if (outScales2DeviceAddr != nullptr) {
        aclrtFree(outScales2DeviceAddr);
    }

    if (workspaceSize > 0 && workspaceAddr != nullptr) {
        aclrtFree(workspaceAddr);
    }

    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ret;
}
```
