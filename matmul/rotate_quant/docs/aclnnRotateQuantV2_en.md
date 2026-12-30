# aclnnRotateQuantV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:18:58.832Z pushedAt=2026-11-25T07:56:35.489Z nl=2 -->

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

- **Differences from V1**:
  - The V2 version adds the `groupList` and `groupListType` parameters to specify the quantization grouping.

- **User selection suggestions**:
  - Select the V2 version if you need to specify quantization grouping.

- Description: performs a rotation transformation on tensor x, then performs an optional clamp operation, and finally performs MX quantization (the target data type is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2).
- Formula:
  1. Rotation transformation

    $$
    Y = (x.\text{reshape}(*,k) @ \text{rotation}).\text{reshape}(m, n)
    $$

    Where: $\mathbf{x} \in \mathbb{R}^{m \times n}$, $\mathbf{Y} \in \mathbb{R}^{m \times n}$, $\mathbf{rotation} \in \mathbb{R}^{k \times k}$.

  2. When alpha is within the valid range (0.0, 1.0), perform the clamp computation

    $$
    groupMaxVal = GroupMax(|Y|) \\
    limit = alpha * groupMaxVal \\
    Y = Y.clamp(min=-limit, max=limit)
    $$

    Where: GroupMax indicates that every 32 elements form a group, and the maximum value within each group is calculated.

  3. Perform quantization

    <!-- npu="A3,910b" id7 -->
    - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: symmetric dynamic quantization (pertoken row-wise quantization)
      - Scale factor calculation (row-wise calculation)

        $$
        s_i = \frac{\max_{j \in [0,\ n-1]} |Y_{i,j}|}{C_{\text{MAX}}}
        $$

        Where: $s_i$ is the scale factor of row $i$; $C_{\text{MAX}}$ is the maximum value of the quantization range, which is 127 for int8 and 7 for quint4x2.
      - Quantization computation

        $$
        y_{i,j} = \frac{Y_{i,j}}{s_i}
        $$

    <!-- end id7 -->
    <!-- npu="960,950" id8 -->
    - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>: MX quantization

      - Scenario 1, when scaleAlg is 0:
        - Group the input x along the axis dimension into groups of k = 32 numbers. Each group of k numbers  $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized to $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = 32

          $$
          shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
          mxscale = 2^{shared\_exp}\\
          P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space 32\\
          $$

        - The quantized $P_{i}$ values form the output yOut according to the positions of the corresponding $V_{i}$, and mxscale values form the output mxscaleOut according to the corresponding groups along the axis dimension.

        - emax: The exponent of the maximum normal number of the corresponding data type.

            |   DataType    | emax |
            | :-----------: | :--: |
            |  FLOAT4_E2M1  |  2   |
            | FLOAT8_E4M3FN |  8   |
            |  FLOAT8_E5M2  |  15  |

      - Scenario 2: When scaleAlg is 1:
        - Divide the long vector into blocks, each with a length of k. Compute a block scale factor $S_{fp32}^b$ for each block individually, and then map all elements within the block to the target low-precision type FP8 using the same $S_{fp32}^b$. If the last block has fewer than k elements, treat the missing values as 0 and process it as a complete block.
        - Find the maximum absolute value in the block:

          $$
          Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
          $$

        - Map FP32 to the representable range of the target data type FP8, where $Amax(DType)$ is the maximum value that the target precision can represent.

          $$
          S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
          $$

        - Convert the block scale factor $S_{fp32}^b$ to the representable scale value $S_{ue8m0}^b$ in FP8 format.
        - Extract the unbiased exponent $E_{int}^b$ and mantissa $M_{fixp}^b$ from the block floating-point scale factor $S_{fp32}^b$.
        - To ensure no overflow during quantization, round up the exponent and keep it within the representable range of FP8:

          $
          E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{ if} S_{fp32}^b \text{ is a normal number, and} E_{int}^b < 254 \text{ and} M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{ if} S_{fp32}^b \text{ is a subnormal number, and} M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{ otherwise} \end{cases}
          $

        - Calculate the block scale factor: $S_{ue8m0}^b=2^{E_{int}^b}$
        - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
        - The final step of quantization: for each element in the block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantized output is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ denotes the block scaling factor, that is, $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ denotes the quantized data in the block.

      - Use case 3: when scaleAlg is 2, only the FP4_E2M1 type is involved:
        - When dstTypeMax = 6.0/7.0:
          - Group the input x along the axis dimension into groups of k = 32 values. Each group of k values  $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized to $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = 32:

            $
            shared\_exp = \begin{cases} ceil(log_2(max_i(|V_i|))) - emax, & \text{ if} the one/two bits preceding the high bits of the mantissa \text{ are 1, and the mantissa is not all 0} \\ floor(log_2(max_i(|V_i|))) - emax, & \text{ otherwise} \end{cases} \\
            $

            $$
            P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space 32\\
            $$

          - The quantized $P_{i}$ values form the output yOut according to the positions of the corresponding $V_{i}$, and mxscale values form the output mxscaleOut according to the corresponding groups along the axis dimension.
        - When dstTypeMax != 6.0/7.0:
          - The long vector is divided into blocks, each with a length of k. A block scale factor $S_{fp32}^b$ is computed separately for each block, and then all elements in the block are mapped to the target low-precision type using the same $S_{fp32}^b$. If the last block has fewer than k elements, the missing values are treated as 0, and the block is processed as a complete one.
          - Find the maximum absolute value in the block:

            $$
            Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
            $$

          - Map FP32 to within the range representable by the target data type, where if dst_max_value=0, $Amax(DType)$ is the maximum value representable by the target precision; if dst_max_value!=0, $Amax(DType)$ is the value passed in for dst_max_value.

            $$
            S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
            $$

          - Convert the block scaling factor $S_{fp32}^b$ to the scale value $S_{ue8m0}^b$ representable in FP4_E2M1 format.
          - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the floating-point quantization scale factor $S_{fp32}^b$ of the block.
          - To prevent overflow during quantization, round up the exponent, keeping it within the range representable by FP4_E2M1:

            $
            E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{ if} S_{fp32}^b \text{ is a normal number, and} E_{int}^b < 254 \text{ and} M_{fixp}^b > 0 \\ E_{int}^b, & \text{ otherwise} \end{cases}
            $

          - Calculate the block scale factor: $S_{ue8m0}^b=2^{E_{int}^b}$
          - Calculate the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
          - The final step of quantization: for each element in the block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantized output is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ denotes the block scaling factor, that is, $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ denotes the quantized data in the block.
          - The quantized $P_{i}$ values form the output yOut according to the positions of the corresponding $V_{i}$, and mxscale values form the output mxscaleOut according to the corresponding groups along the axis dimension.

    <!-- end id8 -->

    <!-- npu="960" id15 -->
    - <term>Ascend 960DT products</term>: HiF4 quantization
      - Rounds the rotation result to BF16, divides the last dimension into groups of 64 elements, and generates one 4-byte scale encoding for each group; the encodings of all groups form scaleOut:
        - 1 byte E6M2 primary scale: computed from the maximum absolute value of the 64 elements in the group and encoded as `ea`, corresponding to primary scale value `S_a`;
        - 1 byte (8 bits) level-2 adjustment bits: for each 8-element subgroup, compare `bf16(Amax_8 / S_a)` with threshold `T_8`; if it is greater than or equal to the threshold, the corresponding bit is 1 and the subgroup multiplier is `0.5 / S_a`, otherwise `1 / S_a`;
        - 2 bytes (16 bits) level-3 adjustment bits: for each 4-element subgroup, compare after the level-2 adjustment with threshold `T_16`; if it is greater than or equal to the threshold, the corresponding bit is 1 and the final subgroup multiplier is additionally multiplied by `0.5`;
        - Each element is quantized as `y = cast_hif4(bf16(Y * r))` to HIFLOAT4 (E1M2), where `r` is the final multiplier of the 4-element subgroup containing the element and `Y` is the BF16-rounded rotation result.
      - Thresholds are selected by scaleAlg:
        - scaleAlg=0 (mse_first, biased): `T_8=4.0`, `T_16=2.0`;
        - scaleAlg=1 (unbiased): `T_8=3.75`, `T_16=1.875`.
      - `scaleOut` has data type HIFLOAT4_SCALE and shape `(*, N/64, 1)`. Each 4-byte encoding consists of 1-byte `ea`, 1 byte of packed E1P8 adjustment bits, and 2 bytes of packed E1P16 adjustment bits. The unbiased thresholds activate the 0.5 level-2/level-3 scaling at smaller subgroup maxima, reducing quantization bias.
    <!-- end id15 -->

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md): first call the `aclnnRotateQuantV2GetWorkspaceSize` API to obtain the input parameters and compute the required workspace size according to the process, then call the `aclnnRotateQuantV2` API to execute the computation.

```c++
aclnnStatus aclnnRotateQuantV2GetWorkspaceSize(
  const aclTensor   *x,
  const aclTensor   *rotation,
  const aclTensor   *alpha,
  const aclTensor   *groupList,
  int64_t            groupListType,
  int64_t            axis,
  char              *roundMode,
  int64_t            scaleAlg,
  double             dstTypeMax,
  bool               trans,
  aclTensor         *yOut,
  aclTensor         *scaleOut,
  uint64_t          *workspaceSize,
  aclOpExecutor    **executor)
```

```c++
aclnnStatus aclnnRotateQuantV2(
  void            *workspace,
  uint64_t         workspaceSize,
  aclOpExecutor   *executor,
  aclrtStream      stream)
```

## aclnnRotateQuantV2GetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1491px"><colgroup>
  <col style="width: 162px">
  <col style="width: 121px">
  <col style="width: 332px">
  <col style="width: 200px">
  <col style="width: 275px">
  <col style="width: 118px">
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
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x (aclTensor*)</td>
      <td>Input</td>
      <td>Input tensor to be rotated and quantized.</td>
      <td>Supports null tensor.</td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rotation (aclTensor*)</td>
      <td>Input</td>
      <td>Rotation matrix.</td>
      <td>Supports null tensor.</td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2 or 3 or 4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alpha (aclTensor*)</td>
      <td>Input</td>
      <td>Scale factor of the range to be limited by clamp.</td>
      <td>Optional parameter. The shape is (1,), the data type is BFLOAT16, and the valid value range is (0.0, 1.0). No clamp operation is performed when the value is out of the valid range.</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>-</td>
    </tr>
    <tr>
      <td>groupList (aclTensor*)</td>
      <td>Optional input</td>
      <td>Represents the quantization group size distribution of input `x`.</td>
      <td>Does not support null tensor.</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupListType (int64_t)</td>
      <td>Input</td>
      <td>Represents the grouping mode of the groupList input.</td>
      <td>Supports values 0 and 1 when groupList is not nullptr.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis (int64_t)</td>
      <td>Input</td>
      <td>Represents the axis (reduce axis) on which quantization occurs.</td>
      <td>Currently only supports -1 or the positive index of the last dimension.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode (char*)</td>
      <td>Input</td>
      <td>Represents the data conversion mode.</td>
      <td>Supports "rint", "round", and "floor". When a null pointer is passed in, the "rint" mode is adopted.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>Represents the scale computation algorithm.</td>
      <td>Values: 0, 1, and 2; FLOAT8 supports 0 and 1; FLOAT4_E2M1 supports 0 and 2; HIFLOAT4 supports 0 (mse_first, biased) and 1 (unbiased); INT8/INT4 supports only 0.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax (double)</td>
      <td>Input</td>
      <td>Represents the maximum value of the quantization target type.</td>
      <td>Supports value 0.0 or a value within the range [6.0, 12.0] (representing Amax as the input value).</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>trans (bool)</td>
      <td>Input</td>
      <td>Represents whether the output y is transposed.</td>
      <td>Currently only supports false.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut (aclTensor*)</td>
      <td>Output</td>
      <td>Quantized output tensor.</td>
      <td>The output tensor must be pre-allocated. The data type of yOut is the quantization output type (y_dtype). For a torch single-operator call, it is passed in through a parameter. For an aclnn call, there is no need to pass in the y_dtype parameter separately; the dtype is obtained through yOut.</td>
      <td>FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2, HIFLOAT4, INT8, INT32</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Scale factor computed by dynamic quantization.</td>
      <td>The output tensor must be pre-allocated. When the data type of yOut is HIFLOAT4, the shape is (*, CeilDiv(N,64), 1) and the data type is HIFLOAT4_SCALE.</td>
      <td>FLOAT8_E8M0, HIFLOAT4_SCALE, FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be applied on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  Returns the aclnnStatus status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 288px">
  <col style="width: 125px">
  <col style="width: 742px">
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
      <td>A null pointer exists in the input parameters.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type, dimension, shape, or parameter value of the input parameters does not conform to the constraints.</td>
    </tr>
  </tbody>
  </table>

## aclnnRotateQuantV2

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 173px">
  <col style="width: 133px">
  <col style="width: 849px">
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
      <td>Workspace memory address applied on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size applied on the Device side, obtained by the first-phase API aclnnRotateQuantV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the Stream on which the task is executed.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  Returns the aclnnStatus status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

<!-- npu="960,950" id9 -->
- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:
  - groupList supports passing in nullptr.
  - When groupList is not nullptr:
    - groupListType must take a value from [0, 1].
    - The shape of groupList is (E,), where E represents the number of groups. E must be greater than or equal to 1 and less than or equal to 1024.
    - The values of groupList must satisfy the following conditions. Otherwise, whether the output conforms to expectations cannot be guaranteed:
      - When groupListType is 0, groupList must be a non-negative monotonically non-decreasing sequence, representing the cumsum result (cumulative sum) of the size of each group after grouping. The last value must be less than or equal to the first dimension of the tensor in x.
      - When groupListType is 1, groupList must be a non-negative sequence, representing the size of each group after grouping. The sum of the values must be less than or equal to the first dimension of the tensor in x.
    - A null tensor is not supported for rotation.
  - When groupList is passed in as nullptr, the shape of x is (*, N), with a dimension range of [1, 7]; the shape of rotation is (K, K) or (N/K, K, K), with a dimension range of [2, 3]. K currently only supports values 32, 64, 128, and 256.
  - When groupList is not nullptr, the shape of x is (M, N), limited to two dimensions; the shape of rotation is (E, K, K) or (E, N/K, K, K), with a dimension range of [3, 4]. K currently only supports values 32, 64, 128, and 256.
  - The length (N) of the last dimension of x must be an integer multiple of K.
  - The output type of yOut is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2, and the shape is the same as that of x.
  - x and rotation must have the same data type, and both must be BFLOAT16 or FLOAT16.
  - The lengths of the last two dimensions of rotation must be the same.
  - The shape of scaleOut must be (*, CeilDiv(N,64), 2). The number of dimensions of the shape ranges from 2 to 8, and the data type is FLOAT8_E8M0.
  - The data type of yOut must be in [FLOAT4_E2M1,FLOAT8_E4M3FN,FLOAT8_E5M2], and the shape of yOut must be the same as that of x.
  - alpha is an optional input. If it is not a null pointer, the shape is (1,), the data type is BFLOAT16, and the valid value range is (0.0, 1.0). If a null pointer is passed in or the value is out of the valid range, no clamp operation is performed.
  - Currently, only -1 or D-1 is supported for axis, where D is the number of dimensions of the shape of x.
  - roundMode supports "rint", "round", and "floor". If a null pointer is passed in, the "rint" mode is used. When the data type of yOut is FLOAT8_E4M3FN or FLOAT8_E5M2, only "rint" is supported for roundMode.
  - The valid values of scaleAlg are 0, 1, and 2. When the data type of yOut is FLOAT8_E4M3FN or FLOAT8_E5M2, only 0 and 1 are supported; when the data type of yOut is FLOAT4_E2M1, only 0 and 2 are supported; INT8/INT4 supports only 0.
  - dstTypeMax: When scaleAlg=2, dstTypeMax must be in the range [6.0, 12.0]. In other use cases, only 0.0 is supported.
  - trans supports only false.
<!-- end id9 -->
<!-- npu="950,A3,910b" id14 -->
- <term>Ascend 950PR&950DT products</term>, <term>Atlas A3 products</term>, and <term>Atlas A2 products</term>: HIFLOAT4 quantized output is not supported.
<!-- end id14 -->
<!-- npu="960" id13 -->
- <term>Ascend 960DT products</term>:
  - When the data type of yOut is HIFLOAT4, the shape is the same as x; in this case, scaleOut has data type HIFLOAT4_SCALE and shape (*, CeilDiv(N,64), 1).
  - When the data type of yOut is HIFLOAT4, alpha can only be a null pointer, scaleAlg supports 0 (mse_first, biased) and 1 (unbiased), roundMode supports only "rint", and dstTypeMax supports only 0.0.
  - When the data type of yOut is HIFLOAT4, K of rotation supports only 64, 128, and 256; in grouped scenarios, groupList must be in ND format.
<!-- end id13 -->
<!-- npu="A3,910b" id10 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
  - groupList only supports passing in nullptr.
  - The shape of x is (M, N), and the shape of rotation is (K, K).
  - The shape of rotation must be a square matrix (K, K).
  - The length (N) of the second dimension of x must be a multiple of K, and N must be divisible by 8.
  - When the output data type of yOut is int8, the shape of y must be the same as the shape of x (M, N).
  - When the output data type of yOut is int32, the shape of y must be (M, N//8).
  - x and rotation must have the same data type.
  - The shape of scaleOut must be (M), and the data type must be FLOAT.
  - alpha is an optional input. In the current version, only a null pointer can be passed.
  - axis currently supports only -1 or 1.
  <!-- npu="A3,910b" id11 -->
  - The roundMode of <term>Atlas A3 products</term> and <term>Atlas A2 products</term> currently only supports rint.
  <!-- end id11 -->
  - scaleAlg supports only 0.
  - dstTypeMax supports only 0.0.
  - trans supports only false.
  - The value range of N is [128, 16000].
  - The value range of K is [16, 1024].
  - scaleOut supports only 1D shapes.

<!-- end id10 -->
- If a batch axis of x (all dimensions except the last one) is produced by expand (stride 0 and a length greater than 1), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or matrix dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.
- Deterministic computation:
  - aclnnRotateQuantV2 defaults to a deterministic implementation.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

This example uses the V2 API to execute normal RotateQuant: groupList is passed in as nullptr, and groupListType is set to 0. Select the supported output data type and scale layout according to the running device. Grouped quantization is not enabled.

```cpp
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_rotate_quant_v2.h"

static void Check(int code, const char* api)
{
    if (code != ACL_SUCCESS) {
        throw std::runtime_error(std::string(api) + " failed, code=" + std::to_string(code));
    }
}

struct Resources {
    int32_t deviceId = 0; // Select deviceId according to the actual device.
    bool aclReady = false;
    bool deviceReady = false;
    aclrtStream stream = nullptr;
    void* workspace = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> buffers;

    ~Resources()
    {
        // On abnormal exit, first wait for the submitted tasks to finish, then release the memory they reference.
        if (stream != nullptr) {
            aclrtSynchronizeStream(stream);
        }
        for (auto tensor : tensors) {
            aclDestroyTensor(tensor);
        }
        for (auto buffer : buffers) {
            aclrtFree(buffer);
        }
        if (workspace != nullptr) {
            aclrtFree(workspace);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        if (deviceReady) {
            aclrtResetDevice(deviceId);
        }
        if (aclReady) {
            aclFinalize();
        }
    }
};

static aclTensor* CreateDeviceTensor(Resources& resources, const std::vector<int64_t>& shape, aclDataType dtype,
                                     const void* hostData, size_t bytes, void** deviceData)
{
    Check(aclrtMalloc(deviceData, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    resources.buffers.push_back(*deviceData);
    Check(aclrtMemcpy(*deviceData, bytes, hostData, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");

    // stride is computed by logical elements; the Device storage byte count is explicitly provided by the caller according to dtype.
    std::vector<int64_t> strides(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = strides[i - 1] * shape[i - 1];
    }
    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                        shape.data(), shape.size(), *deviceData);
    if (tensor == nullptr) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    resources.tensors.push_back(tensor);
    return tensor;
}

int main()
{
    Resources resources;
    try {
        resources.tensors.reserve(4);
        resources.buffers.reserve(4);
        Check(aclInit(nullptr), "aclInit");
        resources.aclReady = true;
        Check(aclrtSetDevice(resources.deviceId), "aclrtSetDevice");
        resources.deviceReady = true;
        Check(aclrtCreateStream(&resources.stream), "aclrtCreateStream");

        const char* socName = aclrtGetSocName();
        if (socName == nullptr) {
            throw std::runtime_error("aclrtGetSocName failed");
        }
        std::string soc(socName);
        std::transform(soc.begin(), soc.end(), soc.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        const bool isInt = soc.rfind("ascend910b", 0) == 0 || soc.rfind("ascend910_93", 0) == 0;
        const bool isMx = soc.rfind("ascend950", 0) == 0 || soc.rfind("ascend350", 0) == 0 ||
                          soc.rfind("ascend960dt", 0) == 0;
        if (!isInt && !isMx) {
            throw std::runtime_error("Unsupported SOC for this example: " + std::string(socName));
        }
        std::printf("Current SOC: %s; mode=ordinary, y=%s, scale=%s\n", socName,
                    isMx ? "FLOAT8_E4M3FN" : "INT8", isMx ? "FLOAT8_E8M0" : "FLOAT");

        const int64_t M = 1024;
        const int64_t N = 256;
        const int64_t K = 64;
        const int64_t scaleSlots = 2 * ((N + 63) / 64);
        const int64_t group_list_type = 0;

        std::vector<int64_t> xShape = {M, N};
        std::vector<int64_t> rotShape = {K, K};
        std::vector<int64_t> yShape = {M, N};
        std::vector<int64_t> scaleShape = isMx ? std::vector<int64_t>{M, (N + 63) / 64, 2} :
                                               std::vector<int64_t>{M};

        // uint16_t stores the FP16 original bits: 0x3800=0.5, 0x3c00=1.0. Use a two-dimensional identity rotation matrix.
        std::vector<uint16_t> xHost(M * N, 0x3800);
        std::vector<uint16_t> rotHost(K * K, 0);
        for (int64_t j = 0; j < K; ++j) {
            rotHost[j * K + j] = 0x3c00;
        }

        // INT8 and FP8 each occupy one byte per element; the FP8 branch only prints the original encoding.
        std::vector<int8_t> yHost(M * N, 0);
        std::vector<float> scaleFloatHost(isMx ? 0 : M, 0.0f);
        std::vector<uint8_t> scaleMxHost(isMx ? M * scaleSlots : 0, 0);
        void* scaleHostData = isMx ? static_cast<void*>(scaleMxHost.data()) :
                                    static_cast<void*>(scaleFloatHost.data());
        const size_t yBytes = yHost.size() * sizeof(int8_t);
        const size_t scaleBytes = isMx ? scaleMxHost.size() * sizeof(uint8_t) :
                                        scaleFloatHost.size() * sizeof(float);
        void* xDevice = nullptr;
        void* rotDevice = nullptr;
        void* yDevice = nullptr;
        void* scaleDevice = nullptr;

        aclTensor* x = CreateDeviceTensor(resources, xShape, ACL_FLOAT16, xHost.data(), xHost.size() * sizeof(uint16_t),
                                          &xDevice);
        aclTensor* rotation = CreateDeviceTensor(resources, rotShape, ACL_FLOAT16, rotHost.data(),
                                                 rotHost.size() * sizeof(uint16_t), &rotDevice);
        aclTensor* yOut = CreateDeviceTensor(resources, yShape, isMx ? ACL_FLOAT8_E4M3FN : ACL_INT8,
                                             yHost.data(), yBytes, &yDevice);
        aclTensor* scaleOut = CreateDeviceTensor(resources, scaleShape, isMx ? ACL_FLOAT8_E8M0 : ACL_FLOAT,
                                                 scaleHostData, scaleBytes, &scaleDevice);

        int64_t axis = -1;
        char roundMode[] = "rint";
        int64_t scaleAlg = 0;
        double dstTypeMax = 0.0;
        bool trans = false;
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;

        // V2 is compatible with the normal mode: all platforms pass in a null group list, and group_list_type explicitly adopts the default semantic value 0.
        Check(
            aclnnRotateQuantV2GetWorkspaceSize(x, rotation, nullptr, nullptr, group_list_type, axis, roundMode,
                                               scaleAlg, dstTypeMax, trans, yOut, scaleOut, &workspaceSize, &executor),
            "aclnnRotateQuantV2GetWorkspaceSize");
        if (workspaceSize != 0) {
            Check(aclrtMalloc(&resources.workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc workspace");
        }
        Check(aclnnRotateQuantV2(resources.workspace, workspaceSize, executor, resources.stream), "aclnnRotateQuantV2");
        Check(aclrtSynchronizeStream(resources.stream), "aclrtSynchronizeStream");

        Check(aclrtMemcpy(yHost.data(), yBytes, yDevice, yBytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "aclrtMemcpy Y D2H");
        Check(aclrtMemcpy(scaleHostData, scaleBytes, scaleDevice, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST),
              "aclrtMemcpy scale D2H");

        if (isMx) {
            // The original encoding of FP8/E8M0 cannot be directly interpreted as the integer value of the quantization result.
            std::printf("Y first code=0x%02x, scale first code=0x%02x\n",
                        static_cast<unsigned>(static_cast<uint8_t>(yHost[0])),
                        static_cast<unsigned>(scaleMxHost[0]));
        } else {
            std::printf("Y first value=%d, scale first value=%f\n", static_cast<int>(yHost[0]),
                        static_cast<double>(scaleFloatHost[0]));
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
    return 0;
}
```
