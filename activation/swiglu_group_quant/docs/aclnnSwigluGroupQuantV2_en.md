# aclnnSwigluGroupQuantV2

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

### API Functions

`aclnnSwigluGroupQuantV2` is the V2 API of [aclnnSwigluGroupQuant](aclnnSwigluGroupQuant_en.md). It corresponds to the independent quantization mode **`quantMode=5` (mx_quant_v2)** and adds the following on the basis of the V1 MX quantization:

- The `alpha` and `bias` attributes are added to support the variant ClippedSwiGLU activation
  $A' \cdot \sigma(\alpha \cdot A') \cdot (B' + \beta)$.
- The data type of `weightOptional` is extended from FLOAT32 to **FLOAT16, BFLOAT16, and FLOAT32**.
- The quantization scale uses **cuBLAS** (`scale_alg=1`, without the amax lower limit) and shares the same MX kernel with the first path of the dual-axis operator `swiglu_group_quant_with_dual_axis`. Therefore, the first-path quantization values of training (dual-axis) and inference (single-axis `quantMode=5`) are consistent.

> **Relationship with V1**: `quantMode=5` is an independent mode and is not derived from any parameter combination of V1.
> The `quantMode=0/1/2/3` of V1 uses `aclnnSwigluGroupQuant`. Only `quantMode=5` uses this API.
> When `alpha=1.0`, `bias=0.0`, and weight is FLOAT32 (or not passed), the activation of this API is
> consistent with `quantMode=1` of V1, but the quantization scale encoding is different (see "Quantization computation").

### Computation Formula

**Basic computation process**

```txt
Step 1: Input splitting
Step 2: Clamp processing (optional)
Step 3: Variant SwiGLU activation
Step 4: Weight weighting (optional)
Step 5: MX FP8 quantization (cuBLAS)
```

> `quantMode=5` does not support `groupIndexOptional` and `scaleOptional`. Therefore, there is no group truncation or static quantization step.
> The input `x` must be 2D, and all `T` rows participate in the computation.

<details>
<summary><strong>Step 1: Input splitting</strong></summary>

The input tensor $\mathbf{x} \in \mathbb{R}^{T \times D}$ is split into two parts along the last dimension ($H = D/2$):

$$
\mathbf{x}_0[t, h] = \mathbf{x}[t, h], \quad h \in [0, H)
$$

$$
\mathbf{x}_1[t, h] = \mathbf{x}[t, h + H], \quad h \in [0, H)
$$

</details>

<details>
<summary><strong>Step 2: Clamp processing (optional)</strong></summary>

When `clampLimit > 0`, limit the input:

$$
\mathbf{x}_0'[t, h] = \min(\mathbf{x}_0[t, h], c)
$$

$$
\mathbf{x}_1'[t, h] = \min(\max(\mathbf{x}_1[t, h], -c), c)
$$

Here, $c$ is `clampLimit`. It is not enabled when `clampLimit = -1.0`.

**Function of Clamp**:

- $\mathbf{x}_0$ (gating branch) is limited to the positive range $[0, c]$ to prevent the Sigmoid gradient from vanishing.
- $\mathbf{x}_1$ (linear branch) is limited to the symmetric range $[-c, c]$ to prevent numerical overflow.

</details>

<details>
<summary><strong>Step 3: Variant SwiGLU</strong></summary>

Activation function (computed element-wise), in the variant form with `alpha` and `bias`:

$$
\mathbf{y}_{\text{swiglu}}[t, h] = \mathbf{x}_0'[t, h] \cdot \sigma\!\left(\alpha \cdot \mathbf{x}_0'[t, h]\right) \cdot \left(\mathbf{x}_1'[t, h] + \beta\right)
$$

Here:

- $\alpha$ is `alpha`
- $\beta$ is `bias`
- $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ is the Sigmoid function

When $\alpha = 1.0$ and $\beta = 0.0$, it degrades to the standard SwiGLU:

$$
\mathbf{y}_{\text{swiglu}}[t, h] = \text{Swish}(\mathbf{x}_0'[t, h]) \cdot \mathbf{x}_1'[t, h],
\quad \text{Swish}(z) = z \cdot \sigma(z)
$$

**Decomposition of the complete computation steps**:

$$
\begin{aligned}
t_1[t, h] &= -\alpha \cdot \mathbf{x}_0'[t, h] \quad \text{(muls)} \\
t_2[t, h] &= e^{t_1[t, h]} = e^{-\alpha \cdot \mathbf{x}_0'[t, h]} \quad \text{(exp)} \\
t_3[t, h] &= t_2[t, h] + 1 = 1 + e^{-\alpha \cdot \mathbf{x}_0'[t, h]} \quad \text{(adds)} \\
t_4[t, h] &= \frac{\mathbf{x}_0'[t, h]}{t_3[t, h]} = \mathbf{x}_0'[t, h] \cdot \sigma\!\left(\alpha \cdot \mathbf{x}_0'[t, h]\right) \quad \text{(div)} \\
t_5[t, h] &= \mathbf{x}_1'[t, h] + \beta \quad \text{(adds)} \\
\mathbf{y}_{\text{swiglu}}[t, h] &= t_4[t, h] \cdot t_5[t, h] \quad \text{(mul)}
\end{aligned}
$$

**yOrigin output**:

When `outputOrigin` is set to True, `yOrigin` outputs the SwiGLU result $\mathbf{y}_{\text{swiglu}}$
(before **weight weighting**, but already including the effects of clamp, alpha, and bias), which can be directly used to compute `grad_weight` in backward.

</details>

<details>
<summary><strong>Step 4: Weight weighting (optional)</strong></summary>

When `weight` is provided, weight the SwiGLU output:

$$
\mathbf{y}_{\text{weighted}}[t, h] = \mathbf{y}_{\text{swiglu}}[t, h] \cdot w[t]
$$

Here, $w[t]$ is the weight value of the t-th token, which can be passed in FLOAT16, BFLOAT16, or FLOAT32 and is processed as FP32 during computation.

**MoE scenario**: weight comes from the softmax output of the expert router and indicates the weight of this token for the current expert.

</details>

<details>
<summary><strong>Step 5: MX FP8 quantization (cuBLAS)</strong></summary>

**MX quantization principle**: a combination of **E8M0 Scale** + **FP8 Data** is used.

**Grouping method**: every **32 elements** form a group. Elements fewer than 32 are padded with 0 to participate in the computation:

$$
\mathbf{y} = [\mathbf{g}_0, \mathbf{g}_1, \ldots, \mathbf{g}_K], \quad \mathbf{g}_i \in \mathbb{R}^{32}
$$

**Amax computation** (cuBLAS without a lower limit):

$$
a_i = \max_{j=0}^{31} |\mathbf{g}_i[j]|
$$

**Raw scale computation**:

$$
s_i^{\text{raw}} = \frac{a_i}{M_{\text{fp8}}}
$$

Here, $M_{\text{fp8}}}$ takes the following values:

- FP8 E4M3FN: $M_{\text{fp8}} = 448.0$
- FP8 E5M2: $M_{\text{fp8}} = 57344.0$

**Exponent round-up (cuBLAS)**: extract the unbiased exponent $E_i$ and the mantissa $M_i$ from $s_i^{\text{raw}}$. To prevent quantization overflow, round the exponent up:

$$
E_i^{*} =
\begin{cases}
E_i + 1, & s_i^{\text{raw}} \text{is a normal number, and } E_i < 254 \text{ and } M_i > 0 \\
E_i + 1, & s_i^{\text{raw}} \text{is a subnormal number, and } M_i > 0.5 \\
E_i, & \text{otherwise}
\end{cases}
$$

$$
s_i = 2^{E_i^{*}}
$$

**E8M0 Scale encoding**: $s_i$ is stored in FLOAT8_E8M0 in the form of an unbiased exponent:

$$
s_i^{\text{e8m0}} = E_i^{*} + 127
$$

**All-zero block handling**: when $a_i = 0$, $s_i^{\text{e8m0}} = 0$ (without the amax lower limit, consistent with the dual-axis operator).

**Quantization computation**:

$$
\mathbf{y}_{\text{quant}}[t, j] = \text{cast\_fp8\_rint}\!\left(\mathbf{y}_{\text{weighted}}[t, j] \cdot \frac{1}{s_i}\right),
\quad j \in \text{group } i
$$

Here, `cast_fp8_rint` is the type conversion from FP32 to FP8, using the **RINT (round to nearest)** mode.

</details>

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnSwigluGroupQuantV2GetWorkspaceSize" API to obtain the workspace size required for computation and the executor that contains the operator computation process, and then call the "aclnnSwigluGroupQuantV2" API to execute the computation.

```Cpp
aclnnStatus aclnnSwigluGroupQuantV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *weightOptional,
  const aclTensor *groupIndexOptional,
  const aclTensor *scaleOptional,
  int64_t          dstType,
  int64_t          quantMode,
  int64_t          blockSize,
  bool             roundScale,
  double           clampLimit,
  double           dstTypeMax,
  bool             outputOrigin,
  double           alpha,
  double           bias,
  const aclTensor *yOut,
  const aclTensor *yScaleOut,
  const aclTensor *yOriginOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluGroupQuantV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnSwigluGroupQuantV2GetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1480px"><colgroup>
  <col style="width: 260px">
  <col style="width: 110px">
  <col style="width: 220px">
  <col style="width: 420px">
  <col style="width: 180px">
  <col style="width: 90px">
  <col style="width: 100px">
  <col style="width: 100px">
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
      <td>x (aclTensor*)</td>
      <td>Input</td>
      <td>SwiGLU input.</td>
      <td><ul><li><b>Must be 2D</b>, with shape [T, D].</li><li>D must be <b>greater than or equal to 64 and divisible by 64</b>.</li><li>The data type is FLOAT16 or BFLOAT16.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>weightOptional (aclTensor*)</td>
      <td>Input (optional)</td>
      <td>MoE weight tensor, used for the weighting computation of the SwiGLU output.</td>
      <td><ul><li>Optional parameter.</li><li>When not empty, the data type is <b>FLOAT16, BFLOAT16, or FLOAT32</b>, and the number of elements must equal T.</li><li><b>FLOAT16 and BFLOAT16 are capabilities newly added in V2</b>.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1-8</td>
      <td>×</td>
    </tr>
    <tr>
      <td>groupIndexOptional (aclTensor*)</td>
      <td>Input (optional)</td>
      <td>Group index.</td>
      <td><ul><li><b>Not supported in quantMode=5. A nullptr must be passed.</b></li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>scaleOptional (aclTensor*)</td>
      <td>Input (optional)</td>
      <td>Static quantization invScale.</td>
      <td><ul><li><b>Not supported in quantMode=5. A nullptr must be passed.</b></li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>Target quantization type.</td>
      <td><ul><li>The values 35 and 36 are supported, indicating FLOAT8_E5M2 and FLOAT8_E4M3FN, respectively.</li><li>FP4 types (FLOAT4_E2M1/FLOAT4_E1M2) are not supported.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode (int64_t)</td>
      <td>Input</td>
      <td>Quantization mode.</td>
      <td><ul><li>The values 0, 1, 2, 3, and 5 are supported.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>blockSize (int64_t)</td>
      <td>Input</td>
      <td>Quantization block size.</td>
      <td><ul><li>0 indicates that the default block size of the current quantization mode is used.</li><li>When quantMode is 5, 0 or 32 is supported.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundScale (bool)</td>
      <td>Input</td>
      <td>Whether to round the scale to a power of 2.</td>
      <td><ul><li>When quantMode is 5, roundScale must be true.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clampLimit (double)</td>
      <td>Input</td>
      <td>Clamp threshold before the SwiGLU computation.</td>
      <td><ul><li>-1.0 indicates that clamp is not enabled.</li><li>When clamp is enabled, clampLimit must be greater than 0.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax (double)</td>
      <td>Input</td>
      <td>Maximum finite value of the target quantization type.</td>
      <td><ul><li>This parameter does not take effect when quantMode is 5.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputOrigin (bool)</td>
      <td>Input</td>
      <td>Whether to output the SwiGLU result before the weight weighting.</td>
      <td><ul><li>true indicates that yOrigin is output. When it is false, the yOrigin output is invalid.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha (double)</td>
      <td>Input</td>
      <td><b>Newly added in V2.</b> Scaling coefficient of the Sigmoid input in the SwiGLU activation.</td>
      <td><ul><li>Must be a finite positive number (alpha &gt; 0).</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias (double)</td>
      <td>Input</td>
      <td><b>Newly added in V2.</b> Bias of the linear branch in the SwiGLU activation.</td>
      <td><ul><li>Must be a finite number.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut (aclTensor*)</td>
      <td>Output</td>
      <td>Quantization output.</td>
      <td><ul><li>The shape is [T, D/2].</li><li>The data type must be the same as dstType.</li></ul></td>
      <td>FLOAT8_E5M2, FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
    </tr>
    <tr>
      <td>yScaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Quantization scale output.</td>
      <td><ul><li>The shape is [T, ceil(ceil((D/2)/32)/2), 2]. In the last dimension, every 2 scales are stored in a pair.</li><li>The data type is FLOAT8_E8M0.</li><li>Unused padding positions are filled with 0.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>×</td>
    </tr>
    <tr>
      <td>yOriginOut (aclTensor*)</td>
      <td>Output</td>
      <td>SwiGLU result before the weight weighting.</td>
      <td><ul><li>The shape is [T, D/2].</li><li>The data type must be the same as that of x.</li><li>Null pointers are not supported.</li><li>When outputOrigin is false, no content is written, but the shape is still [T, D/2].</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>×</td>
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

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 253px">
  <col style="width: 140px">
  <col style="width: 762px">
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
      <td>A null pointer exists in x, yOut, yScaleOut, yOriginOut, workspaceSize, or executor.</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>The data type of an input or output is outside the supported range.</td>
    </tr>
    <tr>
      <td>The shape of an input or output does not meet the constraints (for example, x is not 2D, or D is not aligned by 64).</td>
    </tr>
    <tr>
      <td>dstType, quantMode, blockSize, roundScale, or clampLimit does not meet the currently supported values.</td>
    </tr>
    <tr>
      <td>alpha is not a finite positive number, or bias is not a finite number.</td>
    </tr>
    <tr>
      <td>weightOptional does not meet the optional input constraints, or groupIndexOptional/scaleOptional is illegally passed.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>The shape information between multiple input tensors does not match, or an input attribute is outside the value range (see Parameters).</td>
    </tr>
  </tbody></table>

## aclnnSwigluGroupQuantV2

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
      <td>Memory address of the workspace requested on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device, obtained from the first-phase API aclnnSwigluGroupQuantV2GetWorkspaceSize.</td>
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

- Deterministic computation: aclnnSwigluGroupQuantV2 is a deterministic implementation by default.
- **Quantization modes**: `quantMode=0/1/2/3/5` is supported. `dstType` supports 35 (FLOAT8_E5M2) and 36 (FLOAT8_E4M3FN).
- **Input shape**: `x` must be 2D `[T, D]`, with `D >= 64` and `D % 64 == 0`.
- **blockSize** supports 0 or 32. **roundScale** must be true.
- **Not supported**: `groupIndexOptional` (group truncation) and `scaleOptional` (static quantization). Both must be passed as `nullptr`.
- **weightOptional** supports FLOAT16, BFLOAT16, and FLOAT32, with the number of elements being `T`.
- **`yOriginOut` semantics**: the output is the SwiGLU activation result before the weight weighting (including the effects of clamp, alpha, and bias). It is independent of the `weight` value and can be directly used to compute `grad_weight` in backward.
- **Scale algorithm**: fixed cuBLAS (`scale_alg=1`), without the amax lower limit. The scale of an all-zero block is encoded as 0.
  This algorithm reuses the same kernel as the first path of the dual-axis operator `swiglu_group_quant_with_dual_axis`,
  ensuring that the first-path quantization values of training and inference are consistent.
- **Differences from V1**: `quantMode=5` is supported only in this API. The `quantMode=1` of `aclnnSwigluGroupQuant`
  keeps the original scale encoding (amax lower limit $10^{-4}$). The quantization scales of the two may differ for the
  same input (for all-zero blocks and blocks with an extremely small amax).

## Examples

The example code is as follows for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "aclnnop/aclnn_swiglu_group_quant_v2.h"

namespace SwigluExample {
inline int64_t Numel(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        if (dim <= 0 || size > std::numeric_limits<int64_t>::max() / dim) {
            throw std::invalid_argument("tensor shape must be positive and fit int64");
        }
        size *= dim;
    }
    return size;
}

inline bool CheckHardwareSupport(const char* operatorName)
{
    const char* socName = aclrtGetSocName();
    if (socName == nullptr) {
        std::cout << "Warning: cannot get SOC name, skip hardware check" << std::endl;
        return true;
    }
    std::cout << "Current SOC: " << socName << std::endl;
    if (strstr(socName, "Ascend950") != nullptr || strstr(socName, "ascend950") != nullptr) {
        return true;
    }
    std::cout << "Warning: " << operatorName << " only supports Ascend950, current SOC '" << socName
              << "' is not supported. Skip test." << std::endl;
    return false;
}

class Session {
public:
    explicit Session(int& status) : status_(status) {}
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    ~Session()
    {
        if (pending_) {
            Record(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream");
        }
        if (executor_ != nullptr) {
            Record(aclDestroyAclOpExecutor(executor_), "aclDestroyAclOpExecutor");
        }
        if (workspace_ != nullptr) {
            Record(aclrtFree(workspace_), "aclrtFree(workspace)");
        }
        for (auto& tensor : tensors_) {
            if (tensor->descriptor != nullptr) {
                Record(aclDestroyTensor(tensor->descriptor), "aclDestroyTensor");
            }
            if (tensor->device != nullptr) {
                Record(aclrtFree(tensor->device), "aclrtFree(tensor)");
            }
        }
        if (stream_ != nullptr) {
            Record(aclrtDestroyStream(stream_), "aclrtDestroyStream");
        }
        if (deviceSet_) {
            Record(aclrtResetDevice(deviceId_), "aclrtResetDevice");
        }
        if (initialized_) {
            Record(aclFinalize(), "aclFinalize");
        }
    }

    void Check(int result, const char* operation)
    {
        if (result != ACL_SUCCESS) {
            Record(result, operation);
            throw std::runtime_error(operation);
        }
    }

    void Init(int32_t deviceId)
    {
        deviceId_ = deviceId;
        Check(aclInit(nullptr), "aclInit");
        initialized_ = true;
        Check(aclrtSetDevice(deviceId_), "aclrtSetDevice");
        deviceSet_ = true;
        Check(aclrtCreateStream(&stream_), "aclrtCreateStream");
    }

    template <typename T>
    aclTensor* CreateTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype)
    {
        const int64_t elements = Numel(shape);
        if (static_cast<uint64_t>(elements) != host.size() ||
            host.size() > std::numeric_limits<size_t>::max() / sizeof(T) || aclDataTypeSize(dtype) != sizeof(T)) {
            throw std::invalid_argument("tensor shape, storage or dtype size mismatch");
        }
        const size_t bytes = host.size() * sizeof(T);
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1; --i) {
            strides[i - 2] = strides[i - 1] * shape[i - 1];
        }
        tensors_.push_back(std::make_unique<TensorResource>());
        auto& tensor = *tensors_.back();
        Check(aclrtMalloc(&tensor.device, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(tensor)");
        Check(aclrtMemcpy(tensor.device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy");
        tensor.descriptor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                            shape.data(), shape.size(), tensor.device);
        Check(tensor.descriptor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS, "aclCreateTensor");
        return tensor.descriptor;
    }

    aclOpExecutor** ExecutorAddress() { return &executor_; }

    aclOpExecutor* PrepareExecutor()
    {
        Check(aclSetAclOpExecutorRepeatable(executor_), "aclSetAclOpExecutorRepeatable");
        return executor_;
    }

    void* AllocateWorkspace(uint64_t bytes)
    {
        if (bytes > 0) {
            Check(aclrtMalloc(&workspace_, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(workspace)");
        }
        return workspace_;
    }

    aclrtStream StreamForLaunch()
    {
        pending_ = true;
        return stream_;
    }

    void Synchronize()
    {
        Check(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream");
        pending_ = false;
    }

private:
    struct TensorResource {
        void* device = nullptr;
        aclTensor* descriptor = nullptr;
    };
    void Record(int result, const char* operation)
    {
        if (result != ACL_SUCCESS) {
            std::cerr << operation << " failed: " << result << std::endl;
            if (status_ == ACL_SUCCESS) {
                status_ = result;
            }
        }
    }
    int& status_;
    int32_t deviceId_ = 0;
    bool initialized_ = false;
    bool deviceSet_ = false;
    bool pending_ = false;
    aclrtStream stream_ = nullptr;
    aclOpExecutor* executor_ = nullptr;
    void* workspace_ = nullptr;
    std::vector<std::unique_ptr<TensorResource>> tensors_;
};
} // namespace SwigluExample

using SwigluExample::CheckHardwareSupport;
using SwigluExample::Numel;

int main()
{
    int status = ACL_SUCCESS;
    {
        SwigluExample::Session session(status);
        try {
            session.Init(0);
            if (!CheckHardwareSupport("SwigluGroupQuantV2")) {
                std::cout << "\n=== Test SKIPPED (hardware not supported) ===" << std::endl;
                return ACL_SUCCESS;
            }
            const std::vector<int64_t> xShape{64, 128};
            const std::vector<int64_t> yShape{64, 64};
            const std::vector<int64_t> scaleShape{64, 1, 2};
            std::vector<uint16_t> xHost(Numel(xShape), 0x3C00); // FP16 1.0
            std::vector<uint8_t> yHost(Numel(yShape), 0);
            std::vector<uint8_t> scaleHost(Numel(scaleShape), 0);
            std::vector<uint16_t> originHost(Numel(yShape), 0);

            aclTensor* x = session.CreateTensor(xHost, xShape, ACL_FLOAT16);
            aclTensor* y = session.CreateTensor(yHost, yShape, ACL_FLOAT8_E4M3FN);
            aclTensor* scale = session.CreateTensor(scaleHost, scaleShape, ACL_FLOAT8_E8M0);
            aclTensor* origin = session.CreateTensor(originHost, yShape, ACL_FLOAT16);

            uint64_t workspaceSize = 0;
            auto ret = aclnnSwigluGroupQuantV2GetWorkspaceSize(x, nullptr, nullptr, nullptr, ACL_FLOAT8_E4M3FN, 5, 32,
                                                               true, 7.0, 15.0, true, 1.702, 1.0, y, scale, origin,
                                                               &workspaceSize, session.ExecutorAddress());
            session.Check(ret, "aclnnSwigluGroupQuantV2");
            aclOpExecutor* executor = session.PrepareExecutor();
            void* workspace = session.AllocateWorkspace(workspaceSize);
            ret = aclnnSwigluGroupQuantV2(workspace, workspaceSize, executor, session.StreamForLaunch());
            session.Check(ret, "aclnnSwigluGroupQuantV2");
            session.Synchronize();

        } catch (const std::exception& error) {
            std::cerr << error.what() << std::endl;
            if (status == ACL_SUCCESS) {
                status = ACL_ERROR_INVALID_PARAM;
            }
        }
    }
    if (status != ACL_SUCCESS) {
        return 1;
    }
    std::cout << "aclnnSwigluGroupQuantV2 example succeeded" << std::endl;
    return 0;
}
```
