# aclnnDynamicMxQuantV3

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-09-22T21:29:22.960Z -->

## Applicable Products

<!-- npu="960" id7 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id7 -->
<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Not Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Not Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not Supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not Supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not Supported
<!-- end id6 -->

## Function

- Description: MX quantization with destination data types in the FLOAT4 and FLOAT8 classes. On the given axis, for each blocksize count of numbers, calculate the quantization scale mxscale corresponding to the group as the corresponding part of the output mxscaleOut. Then divide each number in the group by mxscale, convert it to the corresponding dstType according to round_mode, and obtain the quantized result y as the corresponding part of the output yOut. The scaleAlg parameter selects the scale calculation algorithm. When scaleAlg=3, quantization uses blocksize=16. The output is FLOAT4_E2M1 and the scale is FLOAT8_E4M3FN; other supported algorithms output a FLOAT8_E8M0 scale. Compared with aclnnDynamicMxQuantV2, this API adds the maxLowBound parameter, which can be used to set the lower clamp value of the maximum absolute value calculated for each block, and adds the quantization algorithm for scaleAlg=3.

- Formula:
  - Scenario 1, when scaleAlg is 0:
    - Group the input x along the axis dimension by k = blocksize elements. Each group of k elements $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized into $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, where k = blocksize.

    $$
    shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
    mxscale = 2^{shared\_exp}\\
    P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
    $$

    - The quantized $P_{i}$ form the output yOut at positions corresponding to $V_{i}$, and mxscale forms the output mxscaleOut according to the group composition on the axis dimension.

    - emax: The exponent of the maximum normal number of the corresponding data type.

        | DataType | Emax |
        | :-----------: | :--: |
        |  FLOAT4_E2M1  |  2   |
        |  FLOAT4_E1M2  |  0   |
        | FLOAT8_E4M3FN |  8   |
        |  FLOAT8_E5M2  |  15  |

  - Scenario 2: When scaleAlg is 1, only FP8 types are involved:
    - Divide the long vector into blocks, each with a length of k. Compute a block scale factor $S_{fp32}^b$ for each block individually, and then map all elements within the block to the target low-precision type FP8 using the same $S_{fp32}^b$. If the last block has fewer than k elements, treat the missing values as 0 and process it as a complete block.
    - Find the maximum absolute value of the values in this block:
      $$
      Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
      $$
    - When maxLowBound > 0, apply lower-bound clamping to the maximum absolute value:
      $$
      Amax(D_{fp32}^b)=max(Amax(D_{fp32}^b), maxLowBound)
      $$
    - Map FP32 to the representable range of the target data type FP8, where $Amax(DType)$ is the maximum value that the target precision can represent.
      $$
      S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
      $$
    - Convert the block scale factor $S_{fp32}^b$ to the representable scale value $S_{ue8m0}^b$ in FP8 format.
    - Extract the unbiased exponent $E_{int}^b$ and mantissa $M_{fixp}^b$ from the block floating-point scale factor $S_{fp32}^b$.
    - To ensure no overflow during quantization, round up the exponent and keep it within the representable range of FP8:
      $
      E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, and } E_{int}^b < 254 \text{ and } M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a subnormal number, and } M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{otherwise} \end{cases}
      $
    - Calculate the block scale factor: $S_{ue8m0}^b=2^{E_{int}^b}$
    - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
    - Apply to the final quantization step. For each element within a block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^n)$. The final quantized output is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ represents the block scale factor, i.e., $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ represents the quantized data within the block.
  - Scenario 3: When scaleAlg is 2, only the FP4_E2M1 type is involved:
    - When dstTypeMax = 0.0/6.0/7.0:
      - Group the input x along the axis dimension by k = blocksize values, with k values in each group  $\{\{V_i\}_{i=1}^{k}\}$ dynamically quantized to $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = blocksize:
      $$
      shared\_exp = \begin{cases} ceil(log_2(max_i(|V_i|))) - emax, & \text{ if} the one/two bits before the high bits of the mantissa \text{ are 1, and the mantissa is not all zeros} \\ floor(log_2(max_i(|V_i|))) - emax, & \text{ otherwise} \end{cases} \\
      $$
      $$
      P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space blocksize\\
      $$
      - The quantized $P_{i}$ form the output yOut at the positions of corresponding $V_{i}$, and mxscale forms the output mxscaleOut according to the group composition on the corresponding axis dimension.
    - When dstTypeMax != 0.0/6.0/7.0:
      - Divide the long vector into blocks, each of length k, calculate a block scaling factor $S_{fp32}^b$ for each block independently, and then map all elements in the block to the target low-precision type using the same $S_{fp32}^b$. If the last block has fewer than k elements, treat the missing values as 0 and process the block as a complete one.
      - Find the maximum absolute value in the block:
      $$
      Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
      $$
      - Map FP32 to within the range representable by the target data type. Where dst_max_value=0, $Amax(DType)$ is the maximum value representable by the target precision; where dst_max_value!=0, $Amax(DType)$ is the value passed in for dst_max_value.
      $$
      S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
      $$
      - Convert the block scaling factor $S_{fp32}^b$ to the scaling value $S_{ue8m0}^b$ representable in the FP8 format.
      - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the floating-point scaling factor $S_{fp32}^b$ of the block.
      - To ensure no overflow during quantization, round up the exponent and keep it within the representable range of FP8:
        $$
        E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{ if} S_{fp32}^b \text{ is a normal number, and} E_{int}^b < 254 \text{ and} M_{fixp}^b > 0 \\ E_{int}^b, & \text{ otherwise} \end{cases}
        $$
      - Calculate the block scale factor: $S_{ue8m0}^b=2^{E_{int}^b}$
      - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
      - Apply to the final quantization step. For each element within a block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^n)$. The final quantized output is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ represents the block scale factor, i.e., $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ represents the quantized data within the block.
      - The quantized $P_{i}$ form the output yOut at the positions of corresponding $V_{i}$, and mxscale forms the output mxscaleOut according to the group composition on the corresponding axis dimension.

  - Scenario 4: When scaleAlg is 3, the destination type is FLOAT4_E2M1:
    - Group the input x along its last axis into blocks of $k=16$ elements. $b$ identifies a block along the last axis, $i$ identifies a valid position within block $b$, and $V_i$ is the input value at that position. Elements in a block share one scale. The input type is FLOAT16 or BFLOAT16; use only valid elements if the last block contains fewer than 16 elements.
    - Find the maximum absolute input value $A_b$ in block $b$:
      $$
      A_b = \max_{i \in b}|V_i|.
      $$
    - When $A_b>0$, clamp $A_b$ from below by maxLowBound, multiply it by $1/6$, then convert it to FLOAT8_E4M3FN using round-to-nearest-even and saturation. The result $S_b$ is the scale actually stored and shared within block $b$. When $A_b=0$, $S_b=0$:
      $$
      S_b=\begin{cases}
      0, & A_b=0, \\
      \operatorname{cast}_{\mathrm{E4M3FN},\mathrm{rint},\mathrm{sat}}\!\left(\max(A_b,\mathrm{maxLowBound})\times\frac{1}{6}\right), & A_b>0
      \end{cases}
      $$
    - Convert the stored $S_b$ to FP32 and take its reciprocal to obtain the FP32 quantization multiplier $R_b$ for the block. Set $R_b$ to 0 when $A_b=0$:
      $$
      R_b=\begin{cases}
      0, & A_b=0, \\
      1/\operatorname{FP32}(S_b), & A_b>0
      \end{cases}
      $$
    - Convert each $V_i$ in the block to FP32 and multiply it by $R_b$, then convert the product to the BF16 intermediate $T_i$. Preserve whether discarded mantissa bits were nonzero (sticky) during this conversion:
      $$
      T_i=\operatorname{bf16}_{\mathrm{sticky}}\!\left(\operatorname{FP32}(V_i)\times R_b\right).
      $$
    - Convert $T_i$ to FLOAT4_E2M1 using the rounding mode specified by roundModeOptional to obtain the quantized value $P_i$:
      $$
      P_i=\operatorname{cast}_{\mathrm{E2M1},\mathrm{roundModeOptional}}(T_i).
      $$
    - The $P_i$ values form yOut at the positions corresponding to the original input, and the $S_b$ values form mxscaleOut in block order along the last axis.

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnDynamicMxQuantV3GetWorkspaceSize" API to obtain the workspace size required for the computation and the executor that contains the operator computation process, and then call the "aclnnDynamicMxQuantV3" API to execute the computation.

```cpp
aclnnStatus aclnnDynamicMxQuantV3GetWorkspaceSize(
  const aclTensor *x,
  int64_t          axis,
  char            *roundModeOptional,
  int64_t          dstType,
  int64_t          blocksize,
  int64_t          scaleAlg,
  double           dstTypeMax,
  double           maxLowBound,
  const aclTensor *yOut,
  const aclTensor *mxscaleOut,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnDynamicMxQuantV3(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnDynamicMxQuantV3GetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1547px"><colgroup>
  <col style="width: 200px">
  <col style="width: 120px">
  <col style="width: 250px">
  <col style="width: 330px">
  <col style="width: 212px">
  <col style="width: 100px">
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
      <td>x (aclTensor*)</td>
      <td>Input</td>
      <td>Represents input x, corresponding to Vi and di in the formula.</td>
      <td><ul><li>If the destination type is FLOAT4_E2M1 or FLOAT4_E1M2, the last dimension of x must be an even number.</li><li>If the type of x is FLOAT, only blocksize=32 is supported, and the dimension of the quantization axis cannot be less than 32.</li><li>When scaleAlg=3, x must be FLOAT16 or BFLOAT16, and its last dimension must be even.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>axis (int64_t)</td>
      <td>Input</td>
      <td>Axis on which quantization is performed, corresponding to axis in the formula.</td>
      <td><ul><li>The value range is [-D, D-1], where D is the number of dimensions of the shape of x.</li><li>When scaleAlg=3, only the last axis is supported (axis=-1 or D-1).</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundModeOptional (char*)</td>
      <td>Input</td>
      <td>Indicates the data conversion mode, corresponding to round_mode in the formula.</td>
      <td><ul><li>When dstType is 40/41, {"rint", "floor", "round"} are supported.</li><li>When dstType is 36/35, only {"rint"} is supported.</li><li>If a null pointer is passed in, the "rint" mode is used.</li></ul></td>
      <td>STRING</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>Indicates the type of yOut after data conversion, corresponding to DType in the formula.</td>
      <td><ul><li>The value ranges from {35, 36, 40, 41}, corresponding to the data types of output yOut: {35:FLOAT8_E5M2, 36:FLOAT8_E4M3FN, 40:FLOAT4_E2M1, 41:FLOAT4_E1M2}.</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blocksize (int64_t)</td>
      <td>Input</td>
      <td>Indicates the count of elements to be quantized each time, corresponding to blocksize in the formula.</td>
      <td><ul><li>When scaleAlg=3, blocksize must be 16. Otherwise, blocksize must be a nonzero multiple of 32 and cannot exceed 1024.</li><li>When scaleAlg is 2, blocksize must be 32.</li><li>When the data type of x is FLOAT, blocksize must be 32.</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>Indicates the calculation method of mxscaleOut, corresponding to scaleAlg in the formula.</td>
      <td><ul><li>Supports 0, 1, 2, and 3, corresponding to scenarios 1, 2, 3, and 4.</li><li>When dstType is FLOAT4_E1M2, only 0 is supported; when dstType is FLOAT4_E2M1, 0, 2, and 3 are supported; when dstType is FLOAT8_E4M3FN or FLOAT8_E5M2, only 0 and 1 are supported.</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax (double)</td>
      <td>Input</td>
      <td>Indicates the value of maxType, corresponding to Amax(DType) in the formula.</td>
      <td><ul><li>Supports 0.0 and 6.0-12.0. The value 0.0 indicates that Amax(DType) is the maximum value of the quantized output data type; the value 6.0-12.0 indicates that Amax(DType) is the passed-in value. A nonzero value can be specified only for FLOAT4_E2M1 with blocksize=32. dstTypeMax takes effect only when scaleAlg=2. When scaleAlg is 0, 1, or 3, dstTypeMax must be 0.0.</li></ul></td>
      <td>DOUBLE</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>maxLowBound (double)</td>
      <td>Input</td>
      <td>Indicates the lower-bound clamp value of the maximum absolute value calculated for each block, corresponding to maxLowBound in the formula.</td>
      <td><ul><li>Takes effect when scaleAlg=1 or 3; otherwise, it must be 0.0. See Constraints below for the permitted values.</li><li>When maxLowBound > 0, use $Amax = max(Amax, maxLowBound)$ for scale calculation; with scaleAlg=3, all-zero blocks retain a zero scale and all-NaN blocks produce a NaN scale.</li></ul></td>
      <td>DOUBLE</td>
      <td>ND</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut (aclTensor*)</td>
      <td>Output</td>
      <td>Represents the quantized result of input x, corresponding to Pi and di in the formula.</td>
      <td><ul><li>The shape is the same as that of input x.</li></ul></td>
      <td>FLOAT4_E2M1, FLOAT4_E1M2, FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
      <td>1-7</td>
      <td>×</td>
    </tr>
    <tr>
      <td>mxscaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Quantization scale of each group, corresponding to mxscale and Sb in the formula.</td>
      <td><ul><li>The shape on the axis dimension is the value of the corresponding axis of x divided by blocksize, rounded up, and then even-padded, with a pad value of 0.</li><li>When axis is a non-tail axis, the mxscaleOut output needs to be interleaved every two rows.</li><li>When scaleAlg=3, the scale is E4M3FN and the unused member of the final scale pair is zero.</li></ul></td>
      <td>FLOAT8_E8M0 (scaleAlg=0/1/2); FLOAT8_E4M3FN (scaleAlg=3)</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t)</td>
      <td>Output</td>
      <td>Returns the workspace size required for the Device side application.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator calculation process.</td>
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

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 253px">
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
      <td>x is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="4">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="4">161002</td>
      <td> The data types and data formats of x, axis, roundModeOptional, dstType, blocksize, scaleAlg, dstTypeMax, maxLowBound, yOut, or mxscaleOut are not within the supported range.</td>
    </tr>
    <tr>
      <td>The shapes of x, yOut, or mxscaleOut do not meet the validation conditions.</td>
    </tr>
    <tr>
      <td>axis, roundModeOptional, dstType, blocksize, scaleAlg, and dstTypeMax do not match the currently supported values.</td>
    </tr>
    <tr>
      <td>maxLowBound is not 0.0 but scaleAlg is neither 1 nor 3; maxLowBound is negative; or, when scaleAlg=1 or 3, its FLOAT32 value is not finite.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>The current platform is not within the range of supported platforms.</td>
    </tr>
  </tbody></table>

## aclnnDynamicMxQuantV3

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1149px"><colgroup>
  <col style="width: 173px">
  <col style="width: 124px">
  <col style="width: 852px">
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
      <td>Workspace memory address requested on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device side, obtained by the first-phase API aclnnDynamicMxQuantV3GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for task execution.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnDynamicMxQuantV3 defaults to a deterministic implementation.
- The shape constraints for x and mxscaleOut are as follows:
  - rank(mxscaleOut) = rank(x) + 1.
  - axis_change = axis if axis >= 0 else axis + rank(x).
  - mxscaleOut.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2.
  - mxscaleOut.shape[-1] = 2.
  - Other dimensions are consistent with input x.
  - For example, with scaleAlg=3, x.shape=(2, 34) and blocksize=16, the three blocks per row give yOut.shape=(2, 34) and mxscaleOut.shape=(2, 2, 2); the fourth scale value in each row is zero.
- When scaleAlg=3 (NVFP4):
  - x must be FLOAT16 or BFLOAT16, with rank 1 to 7 and an even last dimension. Only the last axis (axis=-1 or rank(x)-1) is supported.
  - blocksize=16, dstType=40 (FLOAT4_E2M1), and dstTypeMax=0.0 are required. The scale output must be FLOAT8_E4M3FN. The origin and storage formats of x, yOut, and mxscaleOut must be ND.
  - roundModeOptional supports "rint", "round", and "floor".
- When the data type of x is FLOAT:
  - blocksize must be 32.
  - The dimension of the quantization axis cannot be less than 32.
- The constraints on maxLowBound are as follows:
  - Takes effect when scaleAlg=1 or 3. For scaleAlg=0 or 2, maxLowBound must be 0.0.
  - When scaleAlg=1 or 3, maxLowBound must be finite and non-negative after conversion to FLOAT32.
  - When maxLowBound > 0, the maximum absolute value calculated for each nonzero block is compared with maxLowBound, and the larger value is used for scale calculation. With scaleAlg=3, an all-NaN block produces a NaN scale, and a block with a defined maximum absolute value of zero produces a zero scale.

## Example

For NVFP4, use the following parameters and output tensors. The C++ example below runs FP8. To adapt it for NVFP4, update the parameters and output types and shapes as shown, and adjust the FP4 output buffer allocation, initialization, and readback to the packed byte count. The example's `CreateAclTensor` helper and output readback assume one byte per output element, so changing only the types and shapes is insufficient.

| Parameter or tensor | Example value for NVFP4 |
| :-- | :-- |
| x | FLOAT16, shape=(2, 34) |
| axis, roundModeOptional | -1, "rint" |
| dstType, blocksize, scaleAlg | 40 (FLOAT4_E2M1), 16, 3 |
| dstTypeMax, maxLowBound | 0.0, 0.0 |
| yOut | FLOAT4_E2M1, logical shape=(2, 34); 68 logical elements packed into 34 bytes (17 bytes per row) |
| mxscaleOut | FLOAT8_E4M3FN, shape=(2, 2, 2), occupying 8 bytes; the last scale in each row is zero padding |

The following sample code is for reference only. For details about compilation and execution, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_mx_quant_v3.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
    do {                                  \
        if (!(cond)) {                    \
            Finalize(deviceId, stream);   \
            return_expr;                  \
        }                                 \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

    int64_t
    GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    // Boilerplate: resource initialization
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
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device memory
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host data to device memory
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Calculate the strides of the contiguous tensor
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the aclCreateTensor API to create an aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int aclnnDynamicMxQuantV3Test(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct inputs and outputs. Custom construction is required based on the API
    std::vector<int64_t> xShape = {1, 4};
    std::vector<int64_t> yOutShape = {1, 4};
    std::vector<int64_t> mxscaleOutShape = {1, 1, 2};
    void* xDeviceAddr = nullptr;
    void* yOutDeviceAddr = nullptr;
    void* mxscaleOutDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* yOut = nullptr;
    aclTensor* mxscaleOut = nullptr;
    // Values corresponding to BF16: (0, 8, 64, 512)
    std::vector<uint16_t> xHostData = {0, 16640, 17024, 17408};
    // Values corresponding to float8_e4m3: (0, 4, 32, 256)
    std::vector<uint8_t> yOutHostData = {0, 72, 96, 120};
    // Values corresponding to float8_e8m0: (2)
    std::vector<uint8_t> mxscaleOutHostData = {128, 0};
    int64_t axis = -1;
    char* roundModeOptional = const_cast<char*>("rint");
    int64_t dstType = 36;
    int64_t blocksize = 32;
    int64_t scaleAlg = 1;
    double dstTypeMax = 0.0;
    double maxLowBound = 0.5;
    // Create the x aclTensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> xTensorPtr(x, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> xDeviceAddrPtr(xDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the yOut aclTensor
    ret = CreateAclTensor(yOutHostData, yOutShape, &yOutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &yOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> yOutTensorPtr(yOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> yOutDeviceAddrPtr(yOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the mxscaleOut aclTensor
    ret = CreateAclTensor(mxscaleOutHostData, mxscaleOutShape, &mxscaleOutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &mxscaleOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> mxscaleOutTensorPtr(mxscaleOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> mxscaleOutDeviceAddrPtr(mxscaleOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Call the CANN operator library API. Replace it with the actual API name
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // Call the first-phase API of aclnnDynamicMxQuantV3
    ret = aclnnDynamicMxQuantV3GetWorkspaceSize(x, axis, roundModeOptional, dstType, blocksize, scaleAlg, dstTypeMax, maxLowBound, yOut, mxscaleOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicMxQuantV3GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory based on the workspaceSize calculated by the first-phase API
    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }
    // Call the second-phase API of aclnnDynamicMxQuantV3
    ret = aclnnDynamicMxQuantV3(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicMxQuantV3 failed. ERROR: %d\n", ret); return ret);

    // (boilerplate) Synchronously wait for the task execution to complete
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Obtain the output values and copy the result on the device-side memory to the host side. Modify it according to the specific API definition
    auto size = GetShapeSize(yOutShape);
    std::vector<uint8_t> yOutData(
        size, 0);  // fp8 data cannot be printed directly in C. Read it as uint8 and manually convert the binary data to fp8
    ret = aclrtMemcpy(yOutData.data(), yOutData.size() * sizeof(yOutData[0]), yOutDeviceAddr,
                      size * sizeof(yOutData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy yOut from device to host failed. ERROR: %d\n", ret);
              return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("yOut[%ld] is: %d\n", i, yOutData[i]);
    }
    size = GetShapeSize(mxscaleOutShape);
    std::vector<uint8_t> mxscaleOutData(
        size, 0);  // In C, fp8 data cannot be printed directly. Read it out as uint8 and convert it to fp8 manually.
    ret = aclrtMemcpy(mxscaleOutData.data(), mxscaleOutData.size() * sizeof(mxscaleOutData[0]), mxscaleOutDeviceAddr,
                      size * sizeof(mxscaleOutData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy mxscaleOut from device to host failed. ERROR: %d\n", ret);
              return ret);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("mxscaleOut[%ld] is: %d\n", i, mxscaleOutData[i]);
    }
    return ACL_SUCCESS;
}

int main()
{
    // 1. (Boilerplate) Initialize device/stream. For details, see the acl API manual.
    // Fill in deviceId according to the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnDynamicMxQuantV3Test(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDynamicMxQuantV3Test failed. ERROR: %d\n", ret); return ret);

    Finalize(deviceId, stream);
    return 0;
}
```

## Revision History

| Date | Contributor | Change |
| :-- | :-- | :-- |
| 2026-11-25 | F0rty-tw0 | Document scaleAlg=3 computation, constraints, and output types. |
