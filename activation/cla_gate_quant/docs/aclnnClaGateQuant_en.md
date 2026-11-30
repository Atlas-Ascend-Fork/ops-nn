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

- API functions: A fused operator that combines the head-wise weighted gate merging of CLA (Cross-Layer Attention) and dynamic block quantization. The Attention outputs of the Global/CLA branch and the Local/SWA branch are each gated by Sigmoid and merged with weights. The merged result is then reshaped to [T, K] (K = N*D) and block-based dynamic quantization is performed, producing low-precision FP8/FP4 tensors and the corresponding E8M0 scaling factors. When dstType is FLOAT8_E4M3FN or FLOAT8_E5M2, different algorithms for computing mxscale are specified based on the value of scaleAlg. The quantization mode is controlled by `dualAxisFlag`. In single-axis mode (dualAxisFlag=0, default), only one set of quantized data is output along the K axis (`[1,32]` block, row-wise), and colDataOut/colScaleOut are passed as null pointers. In dual-axis mode (dualAxisFlag=1), col-wise quantized data is additionally output along the T axis (`[32,1]` block, col-wise).
- Computation formula:

  **Stage 1: CLA gate merging**

  - Two head-wise Sigmoid gates (`z_g` and `z_l` are the two gate logits):

    $$
    s_g = \sigma(z_g), \qquad s_l = \sigma(z_l)
    $$

    Here, $\sigma(x) = \dfrac{1}{1 + e^{-x}}$ is the Sigmoid function.

  - CLA gate merging (per token and per head):

    $$
    merged[t, n, d] = s_g[t, n] \cdot O_g[t, n, d] + s_l[t, n] \cdot O_l[t, n, d]
    $$

  - Logical matrix before quantization:

    $$
    X = \operatorname{reshape}(merged, [T, K]), \qquad K = N \times D
    $$

  **Stage 2: Dual-axis dynamic block quantization**

  - Scenario 1, when scaleAlg is 0, that is, the OCP Microscaling Formats (Mx) Specification implementation:
    - **Row-wise quantization (K axis)**: X is grouped every 32 values along the K dimension. A group of 32 values $\{\{V_i\}_{i=1}^{32}\}$ is quantized into $\{mxscale\_row, \{P_i\}_{i=1}^{32}\}$.

      $$
      shared\_exp = floor(log_2(max_i(|V_i|))) - emax
      $$

      $$
      mxscale\_row = 2^{shared\_exp}
      $$

      $$
      P_i = cast\_to\_dst\_type(V_i/mxscale\_row, round\_mode), \space i\space from\space 1\space to\space 32
      $$

    - **Col-wise quantization (T axis, only when dualAxisFlag=1)**: X is grouped every 32 values along the T dimension. A group of 32 values $\{\{V_j\}_{j=1}^{32}\}$ is quantized into $\{mxscale\_col, \{P_j\}_{j=1}^{32}\}$.

      $$
      shared\_exp = floor(log_2(max_j(|V_j|))) - emax
      $$

      $$
      mxscale\_col = 2^{shared\_exp}
      $$

      $$
      P_j = cast\_to\_dst\_type(V_j/mxscale\_col, round\_mode), \space j\space from\space 1\space to\space 32
      $$

    - After row-wise quantization, $P_{i}$ values form the output rowDataOut at the corresponding positions of $V_{i}$, and mxscale\_row values form the output rowScaleOut by groups along the K dimension (the scales of every two adjacent groups form a pair stored in the last dimension, with shape [T, ceil(N*D/64), 2]. If the last group has fewer than two members, even padding is filled with 0). After col-wise quantization, $P_{j}$ values form the output colDataOut at the corresponding positions of $V_{j}$, and mxscale\_col values form the output colScaleOut by groups along the T dimension (with shape [ceil(T/64), N*D, 2], also filled with even padding of 0).
    - emax: the exponent position of the largest normal number of the corresponding data type.

      |   DataType    | emax |
      | :-----------: | :--: |
      |  FLOAT4_E2M1  |  2   |
      |  FLOAT4_E1M2  |  0   |
      | FLOAT8_E4M3FN |  8   |
      |  FLOAT8_E5M2  |  15  |

  - Scenario 2, when scaleAlg is 1, involves only FP8 types (round-up algorithm):
    - **Row-wise quantization (K axis)**: X is grouped every 32 values along the K dimension, with each group of length 32. A block scaling factor $S_{fp32}^b$ is computed independently for each group, and then all elements in the group are mapped to the target low-precision type FP8 using the same $S_{fp32}^b$. If the last group has fewer than 32 elements, the missing values are treated as 0 and the group is processed as a complete group.
      - Find the maximum absolute value in the group:
        $$
        Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{32})
        $$
      - Map FP32 to the range representable by the target data type FP8, where $Amax(DType)$ is the maximum value representable by the target precision (448 for FLOAT8_E4M3FN and 57344 for FLOAT8_E5M2):
        $$
        S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
        $$
      - Convert the block scaling factor $S_{fp32}^b$ to the scaling value $S_{ue8m0}^b$ representable in the FP8 format.
      - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the block floating-point scaling factor $S_{fp32}^b$.
      - To avoid overflow during quantization, round the exponent up within the range representable by FP8:
        $$
        E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, and } E_{int}^b < 254 \text{ and } M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a subnormal number, and } M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{otherwise} \end{cases}
        $$
      - Compute the block scaling factor: $mxscale\_row=S_{ue8m0}^b=2^{E_{int}^b}$.
      - Compute the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$.
      - Apply the final step of quantization. For each element in the group, $P_i = cast\_to\_dst\_type(d_{fp32}^i \cdot R_{fp32}^b)$. The final row-wise quantization result is $\left(mxscale\_row, [P_i]_{i=1}^{32}\right)$, where $mxscale\_row$ is the scaling factor of the block, that is, $S_{ue8m0}^b$, and $[P_i]_{i=1}^{32}$ is the quantized data in the group.
    - **Col-wise quantization (T axis, only when dualAxisFlag=1)**: Meanwhile, X is grouped every 32 values along the T dimension. Using the same round-up algorithm as row-wise quantization, a block scaling factor is computed independently for each group and quantization is performed, producing $mxscale\_col$ and $\{P_j\}_{j=1}^{32}$. The col-wise quantization result is $\left(mxscale\_col, [P_j]_{j=1}^{32}\right)$.

    - After row-wise quantization, $P_{i}$ values form the output rowDataOut at the corresponding positions of $V_{i}$, and mxscale\_row values form the output rowScaleOut by groups along the K dimension (the scales of every two adjacent groups form a pair stored in the last dimension, with shape [T, ceil(N*D/64), 2]. If the last group has fewer than two members, even padding is filled with 0). After col-wise quantization, $P_{j}$ values form the output colDataOut at the corresponding positions of $V_{j}$, and mxscale\_col values form the output colScaleOut by groups along the T dimension (with shape [ceil(T/64), N*D, 2], also filled with even padding of 0).

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnClaGateQuantGetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process, and then call the "aclnnClaGateQuant" API to execute the computation.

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
      <th>Instructions</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>globalAttn (aclTensor*)</td>
      <td>Input</td>
      <td>Attention output of the Global/CLA branch, which is O_g in the formula.</td>
      <td><ul><li>The shape is [T, N, D], where T is a dynamic dimension (the number of tokens on the current rank).</li><li>The data type is the same as that of localAttn, supporting BF16/FP16.</li><li>The data format is ND (logical layout TND, specified by the inputAttnLayout parameter).</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>localAttn (aclTensor*)</td>
      <td>Input</td>
      <td>Attention output of the Local/SWA branch, which is O_l in the formula.</td>
      <td><ul><li>The shape is the same as that of globalAttn, which is [T, N, D].</li><li>The data type is the same as that of globalAttn, supporting BF16/FP16.</li><li>The data format is ND (logical layout TND).</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>globalGateLogits (aclTensor*)</td>
      <td>Input</td>
      <td>Pre-Sigmoid value z_g of the global gate.</td>
      <td><ul><li>The shape is [T, N], where T is consistent with the two input tensors.</li><li>The data type is the same as that of globalAttn/localAttn.</li><li>The data format is ND.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>localGateLogits (aclTensor*)</td>
      <td>Input</td>
      <td>Pre-Sigmoid value z_l of the local gate.</td>
      <td><ul><li>The shape is [T, N], where T is consistent with the two input tensors.</li><li>The data type is the same as that of globalAttn/localAttn.</li><li>The data format is ND.</li><li>Empty tensors are not supported.</li></ul></td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>roundMode (char*)</td>
      <td>Input</td>
      <td>Rounding mode for quantized data conversion, corresponding to round_mode in the formula.</td>
      <td><ul><li>When dstType is 35/36, that is, the output rowDataOut and colDataOut data types are FLOAT8_E5M2/FLOAT8_E4M3FN, only {"rint"} is supported.</li><li>When dstType is 40/41, that is, the output rowDataOut and colDataOut data types are FLOAT4_E2M1/FLOAT4_E1M2, {"rint", "floor", "round"} are supported.</li><li>When a null pointer is passed, the "rint" mode is used.</li></ul></td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>Computation method of rowScaleOut and colScaleOut.</td>
      <td><ul><li>Value range: {0, 1}. The value 0 indicates scenario 1 (OCP Microscaling Formats (Mx) Specification implementation), and 1 indicates scenario 2 (cuBLAS round-up algorithm, FP8 only).</li><li>When dstType is 40/41 (FP4), only scaleAlg 0 is supported.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>Data type of rowDataOut and colDataOut after the specified quantization conversion.</td>
      <td><ul><li>The input range is {35, 36, 40, 41}, which correspond to the output rowDataOut and colDataOut data types {35: FLOAT8_E5M2, 36: FLOAT8_E4M3FN, 40: FLOAT4_E2M1, 41: FLOAT4_E1M2}.</li><li>When dstType is 40/41, K=N*D must be divisible by 4.</li></ul></td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>inputAttnLayout (char*)</td>
      <td>Input</td>
      <td>Layout format of the input globalAttn/localAttn tensors.</td>
      <td><ul><li>Currently, only the value TND is supported.</li></ul></td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dualAxisFlag (bool)</td>
      <td>Input</td>
      <td>Quantization mode.</td>
      <td><ul><li>false (default): single-axis quantization, outputting only one set of row-wise quantized data. In this case, colDataOut/colScaleOut must be passed as null pointers, and the API does not access the col outputs. rowDataOut/rowScaleOut are bit-identical to those in dual-axis mode.</li><li>true: dual-axis quantization, outputting both row-wise and col-wise sets of quantized data.</li></ul></td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>rowDataOut (aclTensor*)</td>
      <td>Output</td>
      <td>Row-wise quantized result of the fused result, corresponding to <i>P<sub>i</sub></i> in the formula.</td>
      <td><ul><li>The shape is [T, N*D].</li><li>The data type is determined by dstType.</li></ul></td>
      <td>FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>rowScaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Quantization scale corresponding to each row-wise [1,32] group, corresponding to mxscale_row in the formula.</td>
      <td><ul><li>The shape is [T, ceil(N*D/64), 2].</li><li>The data type is FLOAT8_E8M0.</li><li>Even padding is required, and the padding value is 0.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>-</td>
    </tr>
    <tr>
      <td>colDataOut (aclTensor*)</td>
      <td>Output</td>
      <td>Col-wise quantized result of the fused result, corresponding to <i>P<sub>j</sub></i> in the formula.</td>
      <td><ul><li>When dualAxisFlag=1: the shape is [T, N*D], and the data type is the same as that of rowDataOut (the numerical encoding usually differs from that of rowDataOut).</li><li>When dualAxisFlag=0: pass a null pointer, and the API does not access this output.</li></ul></td>
      <td>FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, FLOAT4_E1M2</td>
      <td>ND</td>
      <td>2</td>
      <td>-</td>
    </tr>
    <tr>
      <td>colScaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Quantization scale corresponding to each col-wise [32,1] group, corresponding to mxscale_col in the formula.</td>
      <td><ul><li>When dualAxisFlag=1: the shape is [ceil(T/64), N*D, 2], and the data type is FLOAT8_E8M0.</li><li>Even padding is required, and the padding value is 0.</li><li>When dualAxisFlag=0: pass a null pointer, and the API does not access this output.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device.</td>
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
  </tbody></table>
- **Return value:**

  aclnnStatus: the return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API completes the input validation and reports an error in the following scenarios:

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
      <td>globalAttn, localAttn, globalGateLogits, localGateLogits, rowDataOut, rowScaleOut, workspaceSize, or executor is a null pointer. When dualAxisFlag=1, colDataOut or colScaleOut is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="3">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="3">161002</td>
      <td>The data types and data formats of globalAttn, localAttn, globalGateLogits, localGateLogits, roundMode, scaleAlg, dstType, rowDataOut, rowScaleOut, colDataOut, and colScaleOut are outside the supported range.</td>
    </tr>
    <tr>
      <td>The shapes of globalAttn, localAttn, globalGateLogits, localGateLogits, rowDataOut, rowScaleOut, colDataOut, or colScaleOut do not meet the validation conditions (for example, the shapes of globalAttn/localAttn are inconsistent, or the gate logits are not [T, N]).</td>
    </tr>
    <tr>
      <td>roundMode, scaleAlg, or dstType does not meet the currently supported values (for example, dstType is not in {35, 36, 40, 41}, K is not divisible by 4 when dstType is 40/41 or scaleAlg is not 0, or roundMode is not "rint" for FP8 output).</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_RUNTIME_ERROR</td>
      <td>361001</td>
      <td>The current platform is not within the supported platform range.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>Tiling or internal computation error.</td>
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
      <td>Memory address of the workspace requested on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device, obtained from the first-phase API aclnnClaGateQuantGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the execution task.</td>
    </tr>
  </tbody></table>
- **Return value:**

  aclnnStatus: the return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnClaGateQuant is a deterministic implementation by default.
- The input globalAttn/localAttn must be 3D tensors with the same shape [T, N, D], where N ∈ [1,128] and D ∈ {128, 256}.
- The input globalGateLogits/localGateLogits must be 2D tensors [T, N] with the same data type as globalAttn/localAttn.
- When dstType is FLOAT4_E2M1/FLOAT4_E1M2, K=N*D must be divisible by 4.
- FP8 output types (FLOAT8_E5M2/FLOAT8_E4M3FN) support only the "rint" rounding mode.
- The quantization block is fixed at 32: row-wise is a [1,32] block (along the K axis), and col-wise is a [32,1] block (along the T axis).
- Constraints on the shapes of rowScaleOut and colScaleOut:
  - rowScaleOut.shape[1] = ceil(ceil(N*D/32) / 2) = ceil(N*D/64).
  - rowScaleOut.shape[2] = 2.
  - colScaleOut.shape[0] = ceil(ceil(T/32) / 2) = ceil(T/64).
  - colScaleOut.shape[2] = 2.
  - Both require even padding, and the padding value is 0.
- When dualAxisFlag=0 (single-axis mode), colDataOut/colScaleOut must be passed as null pointers. The API does not validate or access the col outputs. rowDataOut/rowScaleOut are bit-identical to those in dual-axis mode (dualAxisFlag=1).
<!-- npu="950" id7 -->
- Batch consistency:
  - <term>Ascend 950PR&950DT products</term>: single-axis mode supports the default batch consistency implementation, and dual-axis mode supports it by default when the T axis is a multiple of 64. Otherwise, it is not supported.
<!-- end id7 -->

## Examples

The example code is as follows for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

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
    // Fixed boilerplate, resource initialization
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
    // Call aclrtMalloc to request device memory
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host data to the device memory
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of a contiguous tensor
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

int aclnnClaGateQuantTest(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct the inputs and outputs. Construct them based on the API definition.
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

    // Input data initialization (BF16)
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
    bool dualAxisFlag = true;                // Dual-axis quantization

    // Create the globalAttn aclTensor
    ret = CreateAclTensor(outHostData, outShape, &globalAttnDeviceAddr, aclDataType::ACL_BF16, &globalAttn);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> globalAttnTensorPtr(globalAttn, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> globalAttnDeviceAddrPtr(globalAttnDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the localAttn aclTensor
    ret = CreateAclTensor(outHostData, outShape, &localAttnDeviceAddr, aclDataType::ACL_BF16, &localAttn);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> localAttnTensorPtr(localAttn, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> localAttnDeviceAddrPtr(localAttnDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the globalGateLogits aclTensor
    ret = CreateAclTensor(logitsHostData, logitsShape, &globalGateLogitsDeviceAddr, aclDataType::ACL_BF16, &globalGateLogits);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> globalGateLogitsTensorPtr(globalGateLogits, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> globalGateLogitsDeviceAddrPtr(globalGateLogitsDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the localGateLogits aclTensor
    ret = CreateAclTensor(logitsHostData, logitsShape, &localGateLogitsDeviceAddr, aclDataType::ACL_BF16, &localGateLogits);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> localGateLogitsTensorPtr(localGateLogits, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> localGateLogitsDeviceAddrPtr(localGateLogitsDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the rowDataOut aclTensor
    ret = CreateAclTensor(rowDataOutHostData, dataOutShape, &rowDataOutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &rowDataOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> rowDataOutTensorPtr(rowDataOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> rowDataOutDeviceAddrPtr(rowDataOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the rowScaleOut aclTensor
    ret = CreateAclTensor(rowScaleOutHostData, rowScaleOutShape, &rowScaleOutDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &rowScaleOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> rowScaleOutTensorPtr(rowScaleOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> rowScaleOutDeviceAddrPtr(rowScaleOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the colDataOut aclTensor
    ret = CreateAclTensor(colDataOutHostData, dataOutShape, &colDataOutDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &colDataOut);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> colDataOutTensorPtr(colDataOut, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> colDataOutDeviceAddrPtr(colDataOutDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the colScaleOut aclTensor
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

    // Request device memory based on the workspaceSize computed by the first-phase API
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

    // (Fixed boilerplate) Synchronously wait for the task to complete
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Obtain the output values and copy the results on the device memory to the host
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

    // Print some output results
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
    // 1. (Fixed boilerplate) device/stream initialization. See the acl API manual.
    // Fill in the deviceId based on the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnClaGateQuantTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnClaGateQuantTest failed. ERROR: %d\n", ret); return ret);

    Finalize(deviceId, stream);
    return 0;
}
```
