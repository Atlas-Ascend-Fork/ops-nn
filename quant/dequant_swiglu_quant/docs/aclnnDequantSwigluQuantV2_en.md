# aclnnDequantSwigluQuantV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:37:10.074Z pushedAt=2026-11-25T07:56:35.647Z nl=2 -->

## Applicable Products

<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id12 -->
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

- Description: Adds dequant and quant operations before and after the Swish gated linear unit activation function to implement the DequantSwigluQuant computation of x. Compared with [aclnnDequantSwigluQuant](aclnnDequantSwigluQuant.md), this API has two types of added parameters:

  <!-- npu="950,960" id9 -->
  1\) Adds three input parameters used on <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>: dstType, roundModeOptional, and activateDim.
  <!-- end id9 -->

  <!-- npu="950,A3,910b" id8 -->
  2\) On <term>Atlas A3 products</term> and <term>Atlas A2 products</term>, adds four parameters for the GPT-OSS variant SwiGLU: swigluMode, clampLimit, gluAlpha, and gluBias. When this API is used on <term>Ascend 950PR&950DT products</term>, these four parameters must be set to their default values. Select the appropriate API according to the actual case.
  <!-- end id8 -->

- Formula when swigluMode is 0:

  $$
  dequantOut_i = Dequant(x_i)
  $$

  $$
  swigluOut_i = SwiGLU(dequantOut_i)=Swish(A_i)*B_i
  $$

  $$
  out_i = Quant(swigluOut_i)
  $$

  where A<sub>i</sub> indicates the first half of dequantOut<sub>i</sub>, and B<sub>i</sub> indicates the second half of dequantOut<sub>i</sub>.

- Formula when swigluMode is 1:

  $$
  dequantOut_i = Dequant(x_i)
  $$

  $$
  x\_glu = x\_glu.clamp(min=None, max=clampLimit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clampLimit, max=clampLimit)
  $$

  $$
  out\_glu = x\_glu * sigmoid(gluAlpha * x\_glu)
  $$

  $$
  swigluOut_i = out\_glu * (x\_linear + gluBias)
  $$

  $$
  out_i = Quant(swigluOut_i)
  $$

  where x\_glu indicates the even-index part of dequantOut<sub>i</sub>, and x\_linear indicates the odd-index part of dequantOut<sub>i</sub>.

- Formula when swigluMode is 2:

  The computation logic is the same as when swigluMode is 1 (also the GPT-OSS variant SwiGLU, using clampLimit, gluAlpha, and gluBias):

  $$
  dequantOut_i = Dequant(x_i)
  $$

  $$
  x\_glu = x\_glu.clamp(min=None, max=clampLimit)
  $$

  $$
  x\_linear = x\_linear.clamp(min=-clampLimit, max=clampLimit)
  $$

  $$
  out\_glu = x\_glu * sigmoid(gluAlpha * x\_glu)
  $$

  $$
  swigluOut_i = out\_glu * (x\_linear + gluBias)
  $$

  $$
  out_i = Quant(swigluOut_i)
  $$

  The difference from swigluMode 1 is the split method of x\_glu and x\_linear: when swigluMode is 2, x\_glu indicates the first half of dequantOut<sub>i</sub>, and x\_linear indicates the second half of dequantOut<sub>i</sub> (consistent with the split method of swigluMode 0). When swigluMode is 1, the split is interleaved by parity index.

- Formula for computing when swigluMode is 3 (variant SwiGLU, using clampLimit):

  $$
  dequantOut_i = Dequant(x_i)
  $$

  $$
  gate = dequantOut_i[:, :H/2]
  $$

  $$
  up = dequantOut_i[:, H/2:]
  $$

  $$
  gate = SiLU(gate) = gate * sigmoid(gate)
  $$

  $$
  gate = gate.clamp(max=clampLimit)
  $$

  $$
  up = up.clamp(min=-clampLimit, max=clampLimit)
  $$

  $$
  swigluOut_i = gate * up
  $$

  $$
  out_i = Quant(swigluOut_i)
  $$

  where gate indicates the first half of dequantOut<sub>i</sub>, and up indicates the second half of dequantOut<sub>i</sub> (consistent with the split method of swigluMode 0). swigluMode 3 combines the SiLU activation method of swigluMode 0 with the front-back split and clamp limiting mechanism of swigluMode 2, but does not use the gluAlpha and gluBias parameters.

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). The "aclnnDequantSwigluQuantV2GetWorkspaceSize" API must be called first to obtain the workspace size required for computation and the executor that includes the operator computation process. Then the "aclnnDequantSwigluQuantV2" API is called to execute the computation.

```Cpp
aclnnStatus aclnnDequantSwigluQuantV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *weightScaleOptional,
  const aclTensor *activationScaleOptional,
  const aclTensor *biasOptional,
  const aclTensor *quantScaleOptional,
  const aclTensor *quantOffsetOptional,
  const aclTensor *groupIndexOptional,
  bool             activateLeft,
  char            *quantModeOptional,
  int64_t          dstType,
  char            *roundModeOptional,
  int64_t          activateDim,
  int64_t          swigluMode,
  double           clampLimit,
  double           gluAlpha,
  double           gluBias,
  const aclTensor *yOut,
  const aclTensor *scaleOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnDequantSwigluQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnDequantSwigluQuantV2GetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1480px"><colgroup>
  <col style="width: 301px">
  <col style="width: 115px">
  <col style="width: 150px">
  <col style="width: 350px">
  <col style="width: 177px">
  <col style="width: 104px">
  <col style="width: 138px">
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
      <td>x (aclTensor*)</td>
      <td>Input</td>
      <td>Input data to be processed, which is x in the formula.</td>
      <td><ul><li>The shape is [X1,X2,...Xn,2H], with no more than 8 dimensions and no fewer than 2 dimensions.</li><li>The dimension of input x corresponding to activateDim must be a multiple of 2.</li><li>When groupIndexOptional is not a null pointer, the data type of x only supports BFLOAT16 and INT32.</li></ul></td>
      <td>FLOAT16, BFLOAT16, INT32</td>
      <td>ND</td>
      <td>2-8</td>
      <td>x</td>
    </tr>
     <tr>
      <td>weightScaleOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Dequantization scale of weight.</td>
      <td><ul><li>The shape supports 1 dimension or 2 dimensions, represented as [2H] or [groupNum, 2H], and the value 2H must remain consistent with the last dimension of x.</li><li>Optional parameter that supports passing a null pointer. It is mandatory when the data type of input x is INT32, and a null pointer cannot be passed. When groupIndexOptional is a null pointer, the shape is [2H] or [1, 2H]. When groupIndexOptional is not a null pointer, the shape is [groupNum, 2H].</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1 or 2</td>
      <td>x</td>
      </tr>
    <tr>
      <td>activationScaleOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Dequantization scale of the activation function.</td>
      <td><ul><li>Dequantization scale of the activation function.</li><li>The shape is [X1,X2,...Xn], with no more than 7 dimensions and no fewer than 1 dimension. The dimension is one less than that of x, and the shape is consistent with the shape of x in the corresponding dimensions.</li><li>Optional parameter that supports passing a null pointer.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1-7</td>
      <td>x</td>
    </tr>
      <tr>
      <td>biasOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Bias of Matmul, which is biasOptional in the formula.</td>
      <td><ul><li>The shape supports 1 dimension or 2 dimensions, represented as [2H] or [groupNum, 2H], and the value 2H must remain consistent with the last dimension of x. When groupIndexOptional is a null pointer, the shape is [2H]. When groupIndexOptional is not a null pointer, the shape is [groupNum, 2H].</li><li>Optional parameter that supports passing a null pointer.</li></ul></td>
      <td>FLOAT, FLOAT16, BFLOAT16, INT32</td>
      <td>ND</td>
      <td>1 or 2</td>
      <td>x</td>
    </tr>
       <tr>
      <td>quantScaleOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Quantization scale, which is quantScaleOptional in the formula.</td>
      <td><ul><li>Optional parameter that supports passing a null pointer. It must be input when quantModeOptional is static.</li><li>The shape supports 1 dimension or 2 dimensions. For specific constraints, see the product descriptions below.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>-</td>
      <td>x</td>
    </tr>
       <tr>
      <td>quantOffsetOptional (aclTensor*)</td>
      <td>Input</td>
      <td>Quantization offset.</td>
      <td><ul><li>Optional parameter that supports passing a null pointer. It is supported only when quantModeOptional is static. Passing a non-null pointer when quantModeOptional is dynamic reports an error.</li><li>The shape supports 1 dimension or 2 dimensions. For specific constraints, see the product descriptions below.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>-</td>
      <td>x</td>
    </tr>
      <tr>
      <td>groupIndexOptional (aclTensor*)</td>
      <td>Input</td>
      <td>group_index required for MoE grouping.</td>
      <td><ul><li>The shape supports a 1D or 2D tensor, with shape [groupNum] or [groupNum, 2], where groupNum is greater than or equal to 1.</li><li>Optional parameter. Supports passing a null pointer.</li></ul></td>
      <td>INT32, INT64</td>
      <td>ND</td>
      <td>1 or 2</td>
      <td>x</td>
    </tr>
      <tr>
      <td>activateLeft (bool)</td>
      <td>Input</td>
      <td>Indicates whether to perform SwiGLU activation on the left half of the input.</td>
      <td>When the value is false, activation is performed on the right half of the input. If swigluMode is 1, activateLeft must be true.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>quantModeOptional (char*)</td>
      <td>Input</td>
      <td>Indicates whether dynamic quantization or static quantization is used.</td>
      <td><ul><li>Supports "dynamic" and "static".</li><li>Supports passing a null pointer. When a null pointer is passed, "static" is used by default.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>Indicates the data type of the specified output y.</td>
      <td><ul><li>The value range of dstType is [2, 34, 35, 36, 40, 41], corresponding to INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, and FLOAT4_E1M2 respectively.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>roundModeOptional (char*)</td>
      <td>Input</td>
      <td>Indicates the rounding mode for the output y result.</td>
      <td><ul><li>The value range is ["rint", "round", "floor", "ceil", "trunc"].</li><li>When the data type of output y is INT8, FLOAT8_E5M2, or FLOAT8_E4M3FN, only the "rint" mode is supported.</li><li>When the data type of output y is HIFLOAT8, only the "round" mode is supported.</li><li>Supports passing a null pointer. When a null pointer is passed, "rint" is used by default.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>activateDim (int64_t)</td>
      <td>Input</td>
      <td>Indicates the split axis selected when performing swish computation.</td>
      <td><ul><li>The value range of activateDim is [-xDim, xDim - 1] (where xDim indicates the dimension of input x).</li><li>When activateDim does not correspond to the trailing axis of x, groupIndexOptional is not allowed as input.</li><li>When activateDim does not correspond to the trailing axis of x, quantModeOptional only supports dynamic.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>swigluMode (int64_t)</td>
      <td>Input</td>
      <td>Indicates the computation mode of SwiGLU.</td>
      <td><ul><li>Value range: [0, 1, 2, 3]. The default value is 0.</li><li>0: indicates the traditional SwiGLU computation method.</li><li>1: indicates a SwiGLU variant (GPT-OSS variant) that uses parity-based splitting and supports the clampLimit, gluAlpha activation coefficient, and gluBias bias.</li><li>2: the computation method is the same as 1 (also a SwiGLU variant, supporting clampLimit, gluAlpha, and gluBias). The difference is that it uses contiguous first-half/second-half splitting (consistent with the split method of 0) instead of parity-based splitting.</li><li>3: a SwiGLU variant. The split method is the same as 0 and 2, using contiguous first-half/second-half splitting. The difference from 2 is that clamp is applied after silu, and gluAlpha and gluBias are not supported.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>clampLimit (double)</td>
      <td>Input</td>
      <td>Indicates the threshold value used by the SwiGLU variant.</td>
      <td><ul><li>This parameter is optional.</li><li>Used to clip the input. Its value must be greater than 0 and less than infinity to avoid excessively large values affecting the stability of SwiGLU computation. The default value is 7.0.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>gluAlpha (double)</td>
      <td>Input</td>
      <td>Indicates the parameter used by the SwiGLU variant.</td>
      <td><ul><li>This parameter is optional.</li><li>Used to adjust the scaling of the linear part in the glu activation function. The default value is 1.702.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>gluBias (double)</td>
      <td>Input</td>
      <td>Indicates the bias parameter used by the SwiGLU variant.</td>
      <td><ul><li>This parameter is optional.</li><li>Used to add an offset in the linear computation of SwiGLU. The default value is 1.0.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
      <tr>
      <td>yOut (aclTensor*)</td>
      <td>Output</td>
      <td>-</td>
      <td><ul><li>When activateDim corresponds to the trailing axis of x, the shape is [X1,X2,...Xn,H].</li><li>When activateDim does not correspond to the trailing axis of x, the shape is [X1,X2,...,XactivateDim / 2,...,2H].</li><li>When the data type of yOut is FLOAT4_E2M1 or FLOAT4_E1M2, the last dimension of yOut must be a multiple of 2.</li><li>When activateDim does not correspond to the trailing axis of x, the trailing axis of yOut must not exceed 5120.</li></ul></td>
      <td>INT8, HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2</td>
      <td>ND</td>
      <td>2-8</td>
      <td>x</td>
    </tr>
    <tr>
      <td>scaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>-</td>
      <td><ul><li>When activateDim corresponds to the trailing axis of x, the shape is [X1,X2,...,Xn].</li><li>When activateDim does not correspond to the trailing axis of x, the shape is [X1,X2,...,XactivateDim / 2,...,Xn].</li><li>When quantModeOptional is static, scaleOut is not computed.</li></ul></td>
      <td>FLOAT</td>
      <td>ND</td>
      <td>1-7</td>
      <td>x</td>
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
      <td>Returns the operator executor, which includes the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

  <!-- npu="A3,910b" id7 -->
  - <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
    - In the x parameter, only 2-dimensional input is supported, and the data type is INT32 or BFLOAT16.
    - In the quantScaleOptional parameter, the shape validation rule is determined by whether groupIndexOptional is null and the value of quantModeOptional (H is half of the last dimension of x, that is, the last dimension of y):
      - When groupIndexOptional is a null pointer (in this case quantModeOptional only supports dynamic): a null pointer can be passed; when not null, the shape is [H] or [1, H].
      - When groupIndexOptional is not a null pointer (groupNum is the 0th dimension of groupIndexOptional):
        - static: must input, the shape is [groupNum] (one quantization parameter per group) or [groupNum, H] (per-channel for each group), and quantOffsetOptional must adopt the same shape rule.
        - dynamic: a null pointer can be passed; when not null, the shape is [H] or [1, H] (when groupNum is 1), or [groupNum, H] (when groupNum is greater than 1, the 0th dimension must be equal to groupNum).
    - In the quantOffsetOptional parameter, its constraint is also determined by whether groupIndexOptional is null and the value of quantModeOptional (H is half of the last dimension of x, that is, the last dimension of y):
      - When groupIndexOptional is a null pointer: a null pointer must be passed.
      - When groupIndexOptional is not a null pointer (groupNum is the 0th dimension of groupIndexOptional):
        - static: must input, the data type and shape must be consistent with quantScaleOptional.
        - dynamic: a null pointer must be passed.
    - In the groupIndexOptional parameter, only INT64 is supported. It is an optional parameter and supports passing a null pointer. The shape supports 1 dimension or 2 dimensions: 1 dimension is [groupNum], where each element indicates the number of tokens in the group; 2 dimensions is [groupNum, 2], where each row indicates [realGroupIdx, count]. When x is BFLOAT16, only 1 dimension is supported; 2 dimensions cannot be used at the same time as biasOptional or a non-zero swigluMode.
    - In the biasOptional parameter, when groupIndexOptional is a null pointer and swigluMode is not 0, biasOptional input is not allowed, and a null pointer must be passed.
    - In the dstType parameter, only 2-INT8 input is supported.
    - In the roundModeOptional parameter, only a null pointer or "rint" input is supported.
    - In the activateDim parameter, only -1 is supported.
  <!-- end id7 -->
  <!-- npu="950,960" id11 -->
  - <term>Ascend 950PR&950DT products</term>, <term>Ascend 960DT products</term>:
    - Empty tensors are not supported for input x or outputs yOut and scaleOut. If any dimension of the shape is 0 or the total number of elements is 0, parameter validation fails.
    - In the quantScaleOptional parameter, the data type must be FLOAT, and the shape supports 1 dimension or 2 dimensions; when quantModeOptional is static, it must be input, and when dynamic, a null pointer can be passed (H is the last dimension of y):
      - When groupIndexOptional is a null pointer: under static, the shape is [1] or [H]; under dynamic, the shape is [H] or [1, H].
      - When groupIndexOptional is not a null pointer (groupNum is the 0th dimension of groupIndexOptional): under static, the 0th dimension must be groupNum, and the shape is [groupNum] or [groupNum, H] (for 2 dimensions, the last dimension is H or 1); under dynamic, the shape must be [groupNum, H].
    - In the quantOffsetOptional parameter, the data type must be FLOAT, the shape supports 1 dimension or 2 dimensions, and it is supported only when quantModeOptional is static (passing a non-null pointer under dynamic reports an error). It is optional:
      - When groupIndexOptional is a null pointer: the shape is [1] or [H].
      - When groupIndexOptional is not a null pointer (groupNum is the 0th dimension of groupIndexOptional): the 0th dimension must be groupNum, and the shape is [groupNum] or [groupNum, H] (for 2 dimensions, the last dimension is H or 1).
      - When quantScaleOptional and quantOffsetOptional exist at the same time, the total number of elements of the two must be the same.
    - In the groupIndexOptional parameter, the data types INT32 and INT64 are supported.
  <!-- end id11 -->

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 979px"><colgroup>
  <col style="width: 272px">
  <col style="width: 103px">
  <col style="width: 604px">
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
      <td>The mandatory parameters x, yOut, and scaleOut are null pointers.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type of the input or output is not within the supported range.</td>
    </tr>
    <tr>
      <td rowspan="10">ACLNN_ERR_INNER_TILING_ERROR</td>
      <td rowspan="10">561002</td>
      <td>When the data type of x is int32, weightScaleOptional is a null pointer.</td>
    </tr>
    <tr>
      <td>When groupIndexOptional is not a null pointer and quantModeOptional is static, quantScaleOptional is a null pointer.</td>
    </tr>
    <tr>
      <td>quantModeOptional is not within the specified value range.</td>
    </tr>
    <tr>
      <td>dstType is not within the specified value range.</td>
    </tr>
    <tr>
      <td>roundModeOptional is not within the specified value range.</td>
    </tr>
    <tr>
      <td>activateDim is not within the specified value range.</td>
    </tr>
    <tr>
      <td>The shapes of weightScaleOptional, activationScaleOptional, biasOptional, quantScaleOptional, and groupIndexOptional do not satisfy the constraints with x.</td>
    </tr>
    <tr>
      <td>The dimension of x is less than 2, or the last dimension of x is not a multiple of 2.</td>
    </tr>
    <tr>
      <td>The shape of yOut or scaleOut is inconsistent with the result deduced from x (for example, the last dimension of yOut is not half of the last dimension of x).</td>
    </tr>
    <tr>
      <td>The data type of x is FLOAT16 and groupIndexOptional is not a null pointer.</td>
    </tr>
  </tbody></table>

## aclnnDequantSwigluQuantV2

- **Parameters:**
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
      <td>Workspace size allocated on the Device side. It is obtained by the first-phase API aclnnDequantSwigluQuantV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor, which includes the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to be executed.</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnDequantSwigluQuantV2 defaults to a deterministic implementation.

- The dimension of input x corresponding to activateDim must be a multiple of 2, and the number of dimensions of x must be greater than 1.
- When the data type of input x is INT32, weightScaleOptional cannot be null. When the data type of input x is not INT32, weightScaleOptional is not allowed and a null pointer must be passed.
- When the data type of input x is not INT32, activationScaleOptional is not allowed and a null pointer must be passed.
- When the data type of input x is not INT32, biasOptional is not allowed and a null pointer must be passed.
- When the data type of output yOut is FLOAT4_E2M1 or FLOAT4_E1M2, the last dimension of yOut must be a multiple of 2.
- When the dimension corresponding to activateDim is not the trailing axis of x, the trailing axis of output yOut must not exceed 5120.
- The sum of all elements of groupIndexOptional must not be greater than the product of the remaining axes of input x except the trailing axis.
- The part of output yOut and scaleOut that exceeds the sum of all elements of groupIndexOptional is not cleared, and the memory in that part contains garbage data.
<!-- npu="A3,910b" id10 -->
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
  - When groupIndexOptional is input, the memory size of the input tensor supported by the operator has an upper limit, and the trailing axis of x must not exceed 7232.
  - The last dimension of x must be divisible by 64.
  - When quantModeOptional is dynamic, quantOffsetOptional must be null.
<!-- end id10 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```C++
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dequant_swiglu_quant_v2.h"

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

  // Call aclCreateTensor to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
  // Fill in deviceId according to the actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output. Custom construction is needed based on the API.
  std::vector<int64_t> xShape = {2, 64};
  std::vector<int64_t> weightScaleShape = {1, 64};
  std::vector<int64_t> activationScaleShape = {2};
  std::vector<int64_t> biasShape = {1, 64};
  std::vector<int64_t> scaleShape = {1, 32}; // quantscale
  std::vector<int64_t> offsetShape = {1};
  std::vector<int64_t> groupIndexShape = {1};
  std::vector<int64_t> outShape = {2, 32};
  std::vector<int64_t> scaleOutShape = {2};

  void* xDeviceAddr = nullptr;
  void* weightScaleDeviceAddr = nullptr;
  void* activationScaleDeviceAddr = nullptr;
  void* biasDeviceAddr = nullptr;

  void* scaleDeviceAddr = nullptr;
  void* offsetDeviceAddr = nullptr;
  void* groupIndexDeviceAddr = nullptr;
  void* outDeviceAddr = nullptr;
  void* scaleOutDeviceAddr = nullptr;

  aclTensor* x = nullptr;
  aclTensor* weightScale = nullptr;
  aclTensor* activationScale= nullptr;
  aclTensor* bias = nullptr;

  aclTensor* scale = nullptr;
  aclTensor* offset = nullptr;
  aclTensor* groupIndex = nullptr;
  aclTensor* out = nullptr;
  aclTensor* scaleOut = nullptr;

  std::vector<int32_t> xHostData = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                                    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
                                    43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
                                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                                    23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
                                    43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
  std::vector<float> weightScaleData(64, 1.0);
  std::vector<float> activationScaleData(2, 1.0);
  std::vector<float> biasData(64, 1.0);
  std::vector<int64_t> groupIndexData = {1};
  std::vector<float> scaleHostData(32, 1);
  std::vector<float> offsetHostData = {1};
  std::vector<int8_t> outHostData(64, 0);
  std::vector<float> scaleOutHostData = {0, 0};

  bool activateLeft = true;
  int64_t dstType = 2;
  int64_t activateDim = -1;
  int64_t swigluMode = 1;
  float clampLimit = 7.0;
  float gluAlpha = 1.702;
  float gluBias = 1.0;

  // Create x aclTensor.
  ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_INT32, &x);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create weightScale aclTensor.
  ret = CreateAclTensor(weightScaleData, weightScaleShape, &weightScaleDeviceAddr, aclDataType::ACL_FLOAT, &weightScale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create activationScale.
  ret = CreateAclTensor(activationScaleData, activationScaleShape, &activationScaleDeviceAddr, aclDataType::ACL_FLOAT, &activationScale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create bias.
  ret = CreateAclTensor(biasData, biasShape, &biasDeviceAddr, aclDataType::ACL_FLOAT, &bias);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create scale aclTensor.
  ret = CreateAclTensor(scaleHostData, scaleShape, &scaleDeviceAddr, aclDataType::ACL_FLOAT, &scale);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create offset aclTensor.
  ret = CreateAclTensor(offsetHostData, offsetShape, &offsetDeviceAddr, aclDataType::ACL_FLOAT, &offset);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create groupIndex aclTensor.
  ret = CreateAclTensor(groupIndexData, groupIndexShape, &groupIndexDeviceAddr, aclDataType::ACL_INT64, &groupIndex);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create out aclTensor.
  ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_INT8, &out);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create scaleOut aclTensor.
  ret = CreateAclTensor(scaleOutHostData, scaleOutShape, &scaleOutDeviceAddr, aclDataType::ACL_FLOAT, &scaleOut);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // 3. Call the CANN operator library API. Modify it to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor;
  // Call the first-phase API of aclnnDequantSwigluQuantV2.
  ret = aclnnDequantSwigluQuantV2GetWorkspaceSize(x, weightScale, activationScale, bias, scale, nullptr, groupIndex, activateLeft, "dynamic", dstType, "rint", activateDim, swigluMode, clampLimit, gluAlpha, gluBias, out, scaleOut, &workspaceSize, &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDequantSwigluQuantV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnDequantSwigluQuantV2.
  ret = aclnnDequantSwigluQuantV2(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDequantSwigluQuantV2 failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronize and wait for the task execution to finish.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value and copy the result from the device-side memory to the host side. Modify it based on the specific API definition.
  auto size = GetShapeSize(outShape);
  std::vector<int8_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  for (int64_t i = 0; i < size; i++) {
    LOG_PRINT("result[%ld] is: %d\n", i, resultData[i]);
  }
  // 6. Release aclTensor and aclScalar. Modify it based on the specific API definition.
  aclDestroyTensor(x);
  aclDestroyTensor(scale);
  aclDestroyTensor(offset);
  aclDestroyTensor(out);
  aclDestroyTensor(scaleOut);
  // 7. Release device resources. Modify it based on the specific API definition.
  aclrtFree(xDeviceAddr);
  aclrtFree(scaleDeviceAddr);
  aclrtFree(offsetDeviceAddr);
  aclrtFree(outDeviceAddr);
  aclrtFree(scaleOutDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
