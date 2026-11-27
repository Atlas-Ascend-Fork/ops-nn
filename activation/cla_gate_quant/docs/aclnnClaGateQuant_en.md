# aclnnClaGateQuant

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

## Description

- API function: This is a fused operator that implements the combination computation of the two-path head-wise gate weighted merging of CLA (Cross-Layer Attention) and dynamic block quantization. It first applies Sigmoid gating to the Attention outputs of the Global/CLA branch and the Local/SWA branch and merges them with weights. It then reshapes the merged result to [T, K] (K = N*D) and performs block-based dynamic quantization, outputting low-precision FP8/FP4 tensors and the corresponding E8M0 scale factors. When dstType is FLOAT8_E4M3FN or FLOAT8_E5M2, the value of scaleAlg specifies different algorithms for computing mxscale. The quantization mode is controlled by `dualAxisFlag`: in single-axis mode (dualAxisFlag=0, by default), only one set of quantization data is output along the K direction ([1,32] block, row-wise), and colDataOut / colScaleOut are passed as null pointers; in dual-axis mode (dualAxisFlag=1), col-wise quantization data is also output along the T direction ([32,1] block, col-wise).
- Computation formulas:

  **Stage 1: CLA gate fusion**

  - Two-path head-wise Sigmoid gating (z_g and z_l are the two gate logits):

    $$
    s_g = \sigma(z_g), \qquad s_l = \sigma(z_l)
    $$

    Here $\sigma(x) = \dfrac{1}{1 + e^{-x}}$ is the Sigmoid function.

  - CLA gate fusion (per token, per head):

    $$
    merged[t, n, d] = s_g[t, n] \cdot O_g[t, n, d] + s_l[t, n] \cdot O_l[t, n, d]
    $$

  - Logical matrix before quantization:

    $$
    X = \operatorname{reshape}(merged, [T, K]), \qquad K = N \times D
    $$

  **Stage 2: Dual-axis dynamic block quantization**

  - Scenario 1: when scaleAlg is 0, which is the OCP Microscaling Formats (Mx) Specification implementation:
    - **Row-wise quantization (K direction)**: Group X along the K dimension by 32 numbers, and quantize a group of 32 numbers $\{\{V_i\}_{i=1}^{32}\}$ to $\{mxscale\_row, \{P_i\}_{i=1}^{32}\}$

      $$
      shared\_exp = floor(log_2(max_i(|V_i|))) - emax
      $$

      $$
      mxscale\_row = 2^{shared\_exp}
      $$

      $$
      P_i = cast\_to\_dst\_type(V_i/mxscale\_row, round\_mode), \space i\space from\space 1\space to\space 32
      $$

    - **Col-wise quantization (T direction, only when dualAxisFlag=1)**: Group X along the T dimension by 32 numbers, and quantize a group of 32 numbers $\{\{V_j\}_{j=1}^{32}\}$ to $\{mxscale\_col, \{P_j\}_{j=1}^{32}\}$

      $$
      shared\_exp = floor(log_2(max_j(|V_j|))) - emax
      $$

      $$
      mxscale\_col = 2^{shared\_exp}
      $$

      $$
      P_j = cast\_to\_dst\_type(V_j/mxscale\_col, round\_mode), \space j\space from\space 1\space to\space 32
      $$

    - The $P_{i}$ values after row-wise quantization are placed at the positions of the corresponding $V_{i}$ values to form the output rowDataOut, and mxscale\_row is grouped along the corresponding K dimension to form the output rowScaleOut (the scales of every two adjacent groups form a pair, stored in the last dimension, with the shape [T, ceil(N*D/64), 2]; when the last group has fewer than two values, even padding fills 0). The $P_{j}$ values after col-wise quantization are placed at the positions of the corresponding $V_{j}$ values to form the output colDataOut, and mxscale\_col is grouped along the corresponding T dimension to form the output colScaleOut (with the shape [ceil(T/64), N*D, 2], and even padding also fills 0).
    - emax: the exponent bits of the largest normal number of the corresponding data type.

      |   DataType    | emax |
      | :-----------: | :--: |
      |  FLOAT4_E2M1  |  2   |
      |  FLOAT4_E1M2  |  0   |
      | FLOAT8_E4M3FN |  8   |
      |  FLOAT8_E5M2  |  15  |

  - Scenario 2: when scaleAlg is 1, only FP8 types are involved (round-up algorithm):
    - **Row-wise quantization (K direction)**: Group X along the K dimension by 32 numbers, with a length of 32 for each group. Compute a block scale factor $S_{fp32}^b$ for each group separately, and then map all elements in the group to the target low-precision type FP8 by using the same $S_{fp32}^b$. If the last group has fewer than 32 elements, treat the missing values as 0 and process the group as a complete group.
      - Find the maximum absolute value of the numbers in the group:
        $$
        Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{32})
        $$
      - Map FP32 to the range representable by the target data type FP8, where $Amax(DType)$ is the maximum value representable by the target precision (448 for FLOAT8_E4M3FN and 57344 for FLOAT8_E5M2)
        $$
        S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
        $$
      - Convert the block scale factor $S_{fp32}^b$ to a scale value $S_{ue8m0}^b$ representable in the FP8 format
      - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the block floating-point scale factor $S_{fp32}^b$
      - To prevent overflow during quantization, round the exponent up within the range representable by FP8:
        $$
        E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为正规数，且} E_{int}^b < 254 \text{且} M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为非正规数，且} M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{否则} \end{cases}
        $$
      - Compute the block scale factor: $mxscale\_row=S_{ue8m0}^b=2^{E_{int}^b}$
      - Compute the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
      - Apply the final quantization step. For each element in the group, $P_i = cast\_to\_dst\_type(d_{fp32}^i \cdot R_{fp32}^b)$. The final row-wise quantization result is $\left(mxscale\_row, [P_i]_{i=1}^{32}\right)$, where $mxscale\_row$ is the block scale factor, that is, $S_{ue8m0}^b$, and $[P_i]_{i=1}^{32}$ represents the quantized data in the group.
    - **Col-wise quantization (T direction, only when dualAxisFlag=1)**: Meanwhile, group X along the T dimension by 32 numbers, use the same round-up algorithm as row-wise quantization, compute the block scale factor independently and quantize each group, and obtain $mxscale\_col$ and $\{P_j\}_{j=1}^{32}$. The col-wise quantization result is $\left(mxscale\_col, [P_j]_{j=1}^{32}\right)$.

    - The $P_{i}$ values after row-wise quantization are placed at the positions of the corresponding $V_{i}$ values to form the output rowDataOut, and mxscale\_row is grouped along the corresponding K dimension to form the output rowScaleOut (the scales of every two adjacent groups form a pair, stored in the last dimension, with the shape [T, ceil(N*D/64), 2]; when the last group has fewer than two values, even padding fills 0). The $P_{j}$ values after col-wise quantization are placed at the positions of the corresponding $V_{j}$ values to form the output colDataOut, and mxscale\_col is grouped along the corresponding T dimension to form the output colScaleOut (with the shape [ceil(T/64), N*D, 2], and even padding also fills 0).

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnClaGateQuantGetWorkspaceSize" API to obtain the workspace size required for the computation and the executor that contains the operator computation flow. Then call the "aclnnClaGateQuant" API to execute the computation.

```cpp
aclnnStatus aclnnClaGateQuantGetWorkspaceSize(
  const aclTensor *globalAttn,
  const aclTensor *localAttn,
  const aclTensor *globalGateLogits,
  const aclTensor *localGateLogits,
  const char       *roundMode,
  int64_t          scaleAlg,
  int64_t          dstType,
  const char       *inputAttnLayout,
  bool            dualAxisFlag,
  const aclTensor *rowDataOut,
  const aclTensor *rowScaleOut,
  const aclTensor *colDataOut,
  const aclTensor *colScaleOut,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnClaGateQuant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnClaGateQuantGetWorkspaceSize

- **Parameters:**

  <table style="table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 180px">
  <col style="width: 120px">
  <col style="width: 280px">
  <col style="width: 320px">
  <col style="width: 250px">
  <col style="width: 120px">
  <col style="width: 140px">
  <col style="width: 140px">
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
      <td>globalAttn (aclTensor*)</td>
      <td>Input</td>
      <td>The Attention output of the Global/CLA branch, that is, O_g in the formula.</td>
      <td><ul><li>The shape is [T, N, D], where T is a dynamic dimension (the number of tokens on this rank).</li><li>The data type is the same as localAttn, and BF16/FP16 are supported.</li><li>The data format is ND (logical layout TND, specified by the inputAttnLayout parameter).</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>localAttn (aclTensor*)</td>
      <td>Input</td>
      <td>The Attention output of the Local/SWA branch, that is, O_l in the formula.</td>
      <td><ul><li>The shape is the same as globalAttn, that is, [T, N, D].</li><li>The data type is the same as globalAttn, and BF16/FP16 are supported.</li><li>The data format is ND (logical layout TND).</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalGateLogits (aclTensor*)</td>
      <td>Input</td>
      <td>The value before the Sigmoid of the Global gate, z_g.</td>
      <td><ul><li>The shape is [T, N], where T is the same as that of the two inputs.</li><li>The data type is the same as globalAttn / localAttn.</li><li>The data format is ND.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>localGateLogits (aclTensor*)</td>
      <td>Input</td>
      <td>The value before the Sigmoid of the Local gate, z_l.</td>
      <td><ul><li>The shape is [T, N], where T is the same as that of the two inputs.</li><li>The data type is the same as globalAttn / localAttn.</li><li>The data format is ND.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>roundMode (char*)</td>
      <td>Input</td>
      <td>The rounding mode for the quantized data conversion, corresponding to round_mode in the formula.</td>
      <td><ul><li>When dstType is 35/36 and the corresponding data type of the outputs rowDataOut and colDataOut is FLOAT8_E5M2/FLOAT8_E4M3FN, only {"rint"} is supported.</li><li>When dstType is 40/41 and the corresponding data type of the outputs rowDataOut and colDataOut is FLOAT4_E2M1/FLOAT4_E1M2, {"rint", "floor", "round"} is supported.</li><li>When you pass a null pointer, the "rint" mode is used.</li></ul></td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>The computation method for rowScaleOut and colScaleOut.</td>
      <td><ul><li>The value range is {0, 1}. A value of 0 represents scenario 1 (the OCP Microscaling Formats (Mx) Specification implementation), and a value of 1 represents scenario 2 (the cuBLAS round-up algorithm, FP8 only).</li><li>When dstType is 40/41 (FP4), only scaleAlg 0 is supported.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>The data type of rowDataOut and colDataOut after the specified quantization conversion.</td>
      <td><ul><li>The input range is {35, 36, 40, 41}, which correspond to the data types of the outputs rowDataOut and colDataOut: {35: FLOAT8_E5M2, 36: FLOAT8_E4M3FN, 40: FLOAT4_E2M1, 41: FLOAT4_E1M2}.</li><li>When dstType is 40/41, K=N*D must be divisible by 4.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>inputAttnLayout (char*)</td>
      <td>Input</td>
      <td>The layout format of the input globalAttn/localAttn tensors.</td>
      <td><ul><li>Currently, only the value TND is supported.</li></ul></td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dualAxisFlag (bool)</td>
      <td>Input</td>
      <td>The quantization mode.</td>
      <td><ul><li>When the value is false (by default), the API performs single-axis quantization and outputs only one set of row-wise quantization data. In this case, colDataOut / colScaleOut must be null pointers, and the API does not access the col outputs. The rowDataOut / rowScaleOut outputs are bitwise identical to those in dual-axis mode.</li><li>When the value is true, the API performs dual-axis quantization and outputs both row-wise and col-wise quantization data.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>rowDataOut (aclTensor*)</td>
      <td>Output</td>
      <td>The corresponding result of the fusion result after row-wise quantization, corresponding to <i>P<sub>i</sub></i> in the formula.</td>
      <td><ul><li>The shape is [T, N*D].</li><li>The data type is determined by dstType.</li></ul></td>
      <td>FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>rowScaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>The quantization scale of each [1,32] group in row-wise quantization, corresponding to mxscale_row in the formula.</td>
      <td><ul><li>The shape is [T, ceil(N*D/64), 2].</li><li>The data type is FLOAT8_E8M0.</li><li>Even padding is required, and the pad fill value is 0.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>-</td>
    </tr>
    <tr>
      <td>colDataOut (aclTensor*)</td>
      <td>Output</td>
      <td>The corresponding result of the fusion result after col-wise quantization, corresponding to <i>P<sub>j</sub></i> in the formula.</td>
      <td><ul><li>When dualAxisFlag=1, the shape is [T, N*D], and the data type is the same as rowDataOut (the numeric encoding is usually different from that of rowDataOut).</li><li>When dualAxisFlag=0, pass a null pointer, and the API does not access this output.</li></ul></td>
      <td>FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>colScaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>The quantization scale of each [32,1] group in col-wise quantization, corresponding to mxscale_col in the formula.</td>
      <td><ul><li>When dualAxisFlag=1, the shape is [ceil(T/64), N*D, 2], and the data type is FLOAT8_E8M0.</li><li>Even padding is required, and the pad fill value is 0.</li><li>When dualAxisFlag=0, pass a null pointer, and the API does not access this output.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>-</td>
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
      <td>Returns the op executor, which contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>
- **Return Value:**

  aclnnStatus: Returns a status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="table-layout: fixed; width: 1056px"><colgroup>
  <col style="width: 253px">
  <col style="width: 126px">
  <col style="width: 677px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>globalAttn, localAttn, globalGateLogits, localGateLogits, rowDataOut, rowScaleOut, workspaceSize, or executor is a null pointer; or when dualAxisFlag=1, colDataOut or colScaleOut is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>The data types and data formats of globalAttn, localAttn, globalGateLogits, localGateLogits, roundMode, scaleAlg, dstType, rowDataOut, rowScaleOut, colDataOut, and colScaleOut are not within the supported range.</td>
    </tr>
    <tr>
      <td>The shapes of globalAttn, localAttn, globalGateLogits, localGateLogits, rowDataOut, rowScaleOut, colDataOut, or colScaleOut do not meet the validation conditions (for example, the globalAttn/localAttn shapes are inconsistent, or the gate logits are not [T, N]).</td>
    </tr>
    <tr>
      <td>roundMode, scaleAlg, or dstType does not conform to the currently supported values (for example, dstType is not in {35, 36, 40, 41}; when dstType is 40/41, K is not divisible by 4 or scaleAlg is not 0; or for FP8 output, roundMode is not "rint").</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>The current platform is not within the supported platform range.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>A Tiling or internal computation error occurred.</td>
    </tr>
  </tbody></table>

## aclnnClaGateQuant

- **Parameters:**

  <table style="table-layout: fixed; width: 953px"><colgroup>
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
      <td>The workspace memory address applied on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size applied on the Device side, obtained by the first-phase API aclnnClaGateQuantGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the Stream for task execution.</td>
    </tr>
  </tbody></table>
- **Return Value:**

  aclnnStatus: Returns a status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnClaGateQuant uses a deterministic implementation by default.
- The input globalAttn / localAttn must be 3-dimensional tensors with the same shape, [T, N, D]; N ∈ [1,128], and D ∈ {128, 256}.
- The input globalGateLogits / localGateLogits must be 2-dimensional tensors, [T, N], with the same data type as globalAttn / localAttn.
- When dstType is FLOAT4_E2M1/FLOAT4_E1M2, K=N*D must be divisible by 4.
- The FP8 output types (FLOAT8_E5M2/FLOAT8_E4M3FN) support only the "rint" rounding mode.
- The quantization block is fixed at 32: row-wise uses a [1,32] block (along the K direction), and col-wise uses a [32,1] block (along the T direction);
- Shape constraints for rowScaleOut and colScaleOut:
  - rowScaleOut.shape[1] = ceil(ceil(N*D/32) / 2) = ceil(N*D/64).
  - rowScaleOut.shape[2] = 2.
  - colScaleOut.shape[0] = ceil(ceil(T/32) / 2) = ceil(T/64).
  - colScaleOut.shape[2] = 2.
  - Both require even padding, and the pad fill value is 0.
- When dualAxisFlag=0 (single-axis mode), colDataOut / colScaleOut must be null pointers, and the API does not validate or access the col outputs. The rowDataOut / rowScaleOut outputs are bitwise identical to those in dual-axis mode (dualAxisFlag=1).
<!-- npu="950" id7 -->
- Batch consistency description:
  - <term>Ascend 950PR&950DT products</term>: Single-axis implements batch consistency by default. Dual-axis is supported by default when the T axis is a multiple of 64; otherwise, it is not supported.
<!-- end id7 -->

## Examples

The following sample code is for reference only. For details about the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_cla_gate_quant.h"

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
    // Call aclrtMalloc to apply for device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of a contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the aclCreateTensor API to create an aclTensor.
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

int aclnnClaGateQuantTest(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct the input and output. Customize the construction based on the API definition.
    // Input globalAttn / localAttn shape: [T, N, D] = [256, 64, 128], K = N*D = 8192
    std::vector<int64_t> outShape = {256, 64, 128};
    // Input gate logits shape: [T, N] = [256, 64]
    std::vector<int64_t> logitsShape = {256, 64};
    // Quantized data output shape: [T, K] = [256, 8192]
    std::vector<int64_t> dataOutShape = {256, 8192};
    // rowScaleOut shape: [T, ceil(K/64), 2] = [256, 128, 2]
    std::vector<int64_t> rowScaleOutShape = {256, 128, 2};
    // colScaleOut shape: [ceil(T/64), K, 2] = [4, 8192, 2]
    std::vector<int64_t> colScaleOutShape = {4, 8192, 2};

    void* globalAttnDeviceAddr = nullptr;
    void* localAttnDeviceAddr = nullptr;
    void* globalGateLogitsDeviceAddr = nullptr;
    void* localGateLogitsDeviceAddr = nullptr;
    void* rowDataOutDeviceAddr = nullptr;
    void* rowScaleOutDeviceAddr = nullptr;
    void* colDataOutDeviceAddr = nullptr;
    void* colScaleOutDeviceAddr = nullptr;

    aclTensor* globalAttn = nullptr;
    aclTensor* localAttn = nullptr;
    aclTensor* globalGateLogits = nullptr;
    aclTensor* localGateLogits = nullptr;
    aclTensor* rowDataOut = nullptr;
    aclTensor* rowScaleOut = nullptr;
    aclTensor* colDataOut = nullptr;
    aclTensor* colScaleOut = nullptr;

    // Initialize input data (BF16)
    std::vector<uint16_t> outHostData(256 * 64 * 128, 0);
    for (int64_t i = 0; i < 256 * 64 * 128; i++) {
        outHostData[i] = static_cast<uint16_t>(i % 100);
    }
    std::vector<uint16_t> logitsHostData(256 * 64, 0);
    for (int64_t i = 0; i < 256 * 64; i++) {
        logitsHostData[i] = static_cast<uint16_t>(i % 50);
    }
    std::vector<uint8_t> rowDataOutHostData(256 * 8192, 0);
    std::vector<uint8_t> rowScaleOutHostData(256 * 128 * 2, 0);
    std::vector<uint8_t> colDataOutHostData(256 * 8192, 0);
    std::vector<uint8_t> colScaleOutHostData(4 * 8192 * 2, 0);

    // Parameter settings
    const char* roundMode = "rint";
    int64_t scaleAlg = 1;                    // cuBLAS
    int64_t dstType = 36;                    // FLOAT8_E4M3FN
    const char* layout = "TND";              // TND
    bool dualAxisFlag = true;                // Dual-axis quantization.

    // Create the globalAttn aclTensor.
    ret = CreateAclTensor(outHostData, outShape, &globalAttnDeviceAddr, aclDataType::ACL_BF16, &globalAttn);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> globalAttnTensorPtr(globalAttn, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> globalAttnDeviceAddrPtr(globalAttnDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the localAttn aclTensor.
    ret = CreateAclTensor(outHostData, outShape, &localAttnDeviceAddr, aclDataType::ACL_BF16, &localAttn);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> localAttnTensorPtr(localAttn, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> localAttnDeviceAddrPtr(localAttnDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the globalGateLogits aclTensor.
    ret = CreateAclTensor(logitsHostData, logitsShape, &globalGateLogitsDeviceAddr, aclDataType::ACL_BF16, &globalGateLogits);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> globalGateLogitsTensorPtr(globalGateLogits, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> globalGateLogitsDeviceAddrPtr(globalGateLogitsDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the localGateLogits aclTensor.
    ret = CreateAclTensor(logitsHostData, logitsShape, &localGateLogitsDeviceAddr, aclDataType::ACL_BF16, &localGateLogits);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> localGateLogitsTensorPtr(localGateLogits, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> localGateLogitsDeviceAddrPtr(localGateLogitsDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the rowDataOut aclTensor.
    ret = CreateAclTensor(rowDataOutHostData, dataOutShape, &rowDataOutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &rowDataOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> rowDataOutTensorPtr(rowDataOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> rowDataOutDeviceAddrPtr(rowDataOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the rowScaleOut aclTensor.
    ret = CreateAclTensor(rowScaleOutHostData, rowScaleOutShape, &rowScaleOutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &rowScaleOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> rowScaleOutTensorPtr(rowScaleOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> rowScaleOutDeviceAddrPtr(rowScaleOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the colDataOut aclTensor.
    ret = CreateAclTensor(colDataOutHostData, dataOutShape, &colDataOutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &colDataOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> colDataOutTensorPtr(colDataOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> colDataOutDeviceAddrPtr(colDataOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the colScaleOut aclTensor.
    ret = CreateAclTensor(colScaleOutHostData, colScaleOutShape, &colScaleOutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &colScaleOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> colScaleOutTensorPtr(colScaleOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> colScaleOutDeviceAddrPtr(colScaleOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Call the CANN operator library API
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;

    // Call the first-phase API of aclnnClaGateQuant (dual-axis quantization)
    ret = aclnnClaGateQuantGetWorkspaceSize(globalAttn, localAttn, globalGateLogits, localGateLogits,
        roundMode, scaleAlg, dstType, layout, dualAxisFlag,
        rowDataOut, rowScaleOut, colDataOut, colScaleOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnClaGateQuantGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    // Call the second-phase API of aclnnClaGateQuant
    ret = aclnnClaGateQuant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnClaGateQuant failed. ERROR: %d\n", ret); return ret);

    // (Boilerplate) Synchronously wait for the task execution to complete.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Obtain the output value and copy the result from the device memory to the host.
    auto size1 = GetShapeSize(dataOutShape);
    auto size2 = GetShapeSize(dataOutShape);
    std::vector<uint8_t> rowDataOutData(size1, 0);
    std::vector<uint8_t> colDataOutData(size2, 0);

    ret = aclrtMemcpy(rowDataOutData.data(), rowDataOutData.size() * sizeof(uint8_t), rowDataOutDeviceAddr,
                      size1 * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy rowDataOut from device to host failed. ERROR: %d\n", ret);
              return ret);
    ret = aclrtMemcpy(colDataOutData.data(), colDataOutData.size() * sizeof(uint8_t), colDataOutDeviceAddr,
                      size2 * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy colDataOut from device to host failed. ERROR: %d\n", ret);
              return ret);

    // Print some output results.
    LOG_PRINT("rowDataOut first 10 elements:\n");
    for (int64_t i = 0; i < 10 && i < size1; i++) {
        LOG_PRINT("rowDataOut[%ld] = %d\n", i, rowDataOutData[i]);
    }
    LOG_PRINT("colDataOut first 10 elements:\n");
    for (int64_t i = 0; i < 10 && i < size2; i++) {
        LOG_PRINT("colDataOut[%ld] = %d\n", i, colDataOutData[i]);
    }

    return ACL_SUCCESS;
}

int main()
{
    // 1. (Boilerplate) Device/stream initialization. For details, see the ACL API documentation.
    // Set deviceId based on the actual device in use.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnClaGateQuantTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnClaGateQuantTest failed. ERROR: %d\n", ret); return ret);

    Finalize(deviceId, stream);
    return 0;
}
```
