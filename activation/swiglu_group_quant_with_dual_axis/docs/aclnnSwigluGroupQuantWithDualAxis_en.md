# aclnnSwigluGroupQuantWithDualAxis

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T11:46:08.437Z pushedAt=2026-11-25T07:56:35.218Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id4 -->
<!-- npu="310b" id5 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="310p" id6 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id6 -->
<!-- npu="910" id7 -->
- <term>Atlas training products</term>: Not supported
<!-- end id7 -->

## Function

### Description

Fuses Clipped-SwiGLU, optional row-wise weight multiplication, and MX FP8 quantization in **two directions**, and outputs five results in a single call:

- `y1Out`, `y1ScaleOut`: Quantized along the last dimension (-1 axis). Every 32 elements within each token row share one scale.
- `y2Out` and `y2ScaleOut`: quantized along the row direction (-2 axis); when `groupIndexOptional` is provided, scales are shared at group boundaries,
  with one scale per 32 rows within a group and per column; when it is not provided, blocks are formed over all rows.
- `yOriginOut`: optional activation result before weight multiplication.

`groupIndexOptional` uses the **cumsum (cumulative group end index)** semantics; `weightOptional` is only allowed in the group use case.
The quantized values of the first output are byte-for-byte consistent with those of the single-axis operator `aclnnSwigluGroupQuant` (`quantMode=5`).

### Formula

The Clipped-SwiGLU activation can be written in a unified form:

$$
A' =
\begin{cases}
\min(A, L), & L > 0 \\
A, & L = -1
\end{cases}, \qquad
B' =
\begin{cases}
\min(\max(B, -L), L), & L > 0 \\
B, & L = -1
\end{cases}
$$

$$
F = A' \cdot \sigma(\alpha \cdot A') \cdot (B' + \beta)
$$

where $A = x[:, :H]$, $B = x[:, H:]$, $H = D/2$, $L$ is `clampLimit`, $\alpha$ is `alpha`, $\beta$ is `bias`; $L=-1$ means Clamp is disabled.

<details>
<summary><strong>Phase 1: Clipped-SwiGLU activation</strong></summary>

1. **Split** (split into front and back parts only along the last dimension, -1 axis): $A = x[:,\ :H]$, $B = x[:,\ H:]$
2. **Clamp** (takes effect before SiLU when `clampLimit > 0`):
   $A' = \min(A, L)$, i.e., only the gate branch is clamped to the upper bound; $B' = \min(\max(B, -L), L)$, i.e., the linear branch is clamped symmetrically.
   When `clampLimit = -1.0`, $A'=A$ and $B'=B$.
3. **Variant SwiGLU**: $F = A' \cdot \sigma(\alpha \cdot A') \cdot (B' + \beta)$.
   When `alpha=1.0`, `bias=0.0`, and `clampLimit=-1.0`, it degrades to standard SwiGLU.
4. **Per-token weighting** (when `weightOptional` is not empty): $u = R_T(R_T(F) \cdot w[t])$;
   When `weight` is not specified, $u = R_T(F)$. $R_T(\cdot)$ denotes rounding to the input dtype, and $u$ is the quantization input.

</details>

<details>
<summary><strong>Stage 2: dual-path MX FP8 quantization (cuBLAS, block size 32)</strong></summary>

Both paths use the cuBLAS (`scaleAlg=1`) scaling algorithm, and the block size is fixed at 32. The maximum absolute value
$amax$ in a block is mapped to the representable range of the target data type $s^{raw} = amax / Amax(DType)$ (448 for E4M3FN and 57344 for E5M2).

For a finite, non-zero $s^{raw}$, interpret it in the FP32 bit pattern. Let $E_b$ be the **8-bit biased exponent field** of FP32, and
$m \in [0,1)$ be the fractional part of the mantissa field. The cuBLAS exponent rounding rule is:

$
E_b^{*} =
\begin{cases}
E_b + 1, & 0 < E_b < 254 \text{ and } m > 0 \\
E_b + 1, & E_b = 0 \text{ and } m > 0.5 \\
E_b, & \text{ otherwise}
\end{cases}
$

E8M0 directly stores the biased exponent encoding:

$$
mxScale = E_b^{*}, \qquad s = 2^{E_b^{*}-127}
$$

In-block data $d = Q8(u / s)$. FP32→FP8 uses **RINT (round to nearest)**; `mxScale = 0` for all-zero blocks.
Unused scale padding/reserved positions are not part of valid results, and the caller should not depend on its value.

- **First output (-1 axis)**: Each row in `[T, H]` is independent, and every 32 elements within a row form a block.
- **Second output (-2 axis)**: In the group use case, rows are grouped by the cumulative group end index in `groupIndexOptional`, and every 32 rows within a group form a block,
  each column has an independent scale, and blocks do not cross groups; when a group ends with fewer than 32 rows, zeros are padded only in temporary blocks for scale calculation. In the non-group use case, blocks are formed over all rows.

</details>

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call "aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize" to obtain the workspace size required for computation and the executor that contains the operator computation flow. Then call "aclnnSwigluGroupQuantWithDualAxis" to perform the computation.

```Cpp
aclnnStatus aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *weightOptional,
  const aclTensor *groupIndexOptional,
  int64_t          dstType,
  int64_t          quantMode,
  double           clampLimit,
  bool             outputOrigin,
  double           alpha,
  double           bias,
  const aclTensor *y1Out,
  const aclTensor *y1ScaleOut,
  const aclTensor *y2Out,
  const aclTensor *y2ScaleOut,
  const aclTensor *yOriginOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluGroupQuantWithDualAxis(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1480px"><colgroup>
  <col style="width: 240px">
  <col style="width: 110px">
  <col style="width: 180px">
  <col style="width: 460px">
  <col style="width: 170px">
  <col style="width: 90px">
  <col style="width: 130px">
  <col style="width: 100px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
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
      <td><ul><li>The shape is [T, D] (D = 2H).</li><li>D must be even, <b>64-element aligned</b>, and H ≥ 32 (that is, D ≥ 64).</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>weightOptional (aclTensor*)</td>
      <td>Input (optional)</td>
      <td>Per-token weight used for the weighted computation of the Clipped-SwiGLU output.</td>
      <td><ul><li>Optional parameter.</li><li><b>Allowed only when groupIndexOptional is provided</b>. A non-null value in the non-group use case will be rejected.</li><li>The number of elements must equal the combined-axis row count T.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>groupIndexOptional (aclTensor*)</td>
      <td>Input (optional)</td>
      <td><b>Cumulative group end index (cumsum semantics, where each element value is the group end row index)</b>, used only for second-path grouped quantization.</td>
      <td><ul><li>Optional parameter. Does not support an empty tensor.</li><li>NULL default = degenerates to non-group, where the second path is blocked by all rows.</li><li>When non-null, it must be INT64, 1D [G], with elements ≥ 0 and <b>non-decreasing</b>, and the last element equal to T.</li><li>Equal adjacent elements indicate an empty group, which produces no block.</li><li><b>Does not perform output truncation</b>: the activation and the first path always process all T rows.</li><li>Element values are validated on the device. See "Constraints".</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>dstType (int64_t)</td>
      <td>Input</td>
      <td>Target quantization type.</td>
      <td><ul><li>Supports <b>36</b> (FLOAT8_E4M3FN, default) and <b>35</b> (FLOAT8_E5M2).</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode (int64_t)</td>
      <td>Input</td>
      <td>Quantization mode.</td>
      <td><ul><li><b>Only supports 1</b> (dual-axis MX FP8).</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>clampLimit (double)</td>
      <td>Input</td>
      <td>Clamp threshold of Clipped-SwiGLU (L in the formula).</td>
      <td><ul><li>-1.0 means clamp is disabled.</li><li>When enabled, it must be a finite positive number.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputOrigin (bool)</td>
      <td>Input</td>
      <td>Whether to additionally output the pre-weight activation y_origin.</td>
      <td><ul><li>When true, yOriginOut is the pre-quantization activation of shape [T, H] (used to cache intermediate results for training backward propagation).</li><li>When false, yOriginOut is a [0] placeholder with invalid content.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>alpha (double)</td>
      <td>Input</td>
      <td>Silu scaling coefficient of the SwiGLU variant.</td>
      <td><ul><li>Must be a finite positive number.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>bias (double)</td>
      <td>Input</td>
      <td>Linear branch bias of the SwiGLU variant.</td>
      <td><ul><li>Must be a finite number.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>y1Out (aclTensor*)</td>
      <td>Output</td>
      <td>Quantized output of the first path (-1 axis).</td>
      <td><ul><li>The shape is [T, H].</li><li>The data type must match dstType.</li></ul></td>
      <td>FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y1ScaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Quantization scale of the first path.</td>
      <td><ul><li>The shape is [T, ceil(ceil(H/32)/2), 2].</li><li>The last dimension stores at most two adjacent 32-element block scales. Unused padding positions have no valid value guarantee, and the caller must not rely on their content.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2Out (aclTensor*)</td>
      <td>Output</td>
      <td>Quantized output of the second path (-2 axis).</td>
      <td><ul><li>The shape is [T, H].</li><li>The data type must match dstType.</li></ul></td>
      <td>FLOAT8_E4M3FN, FLOAT8_E5M2</td>
      <td>ND</td>
      <td>2</td>
      <td>√</td>
    </tr>
    <tr>
      <td>y2ScaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Quantization scale of the second path.</td>
      <td><ul><li>The shape is [floor(T/64) + G, H, 2] (group) or [ceil(T/64), H, 2] (non-group), where G is the number of elements of groupIndexOptional.</li><li>Slot0/slot1 in the last dimension correspond to at most two adjacent 32-row block scales. In the group use case, physical positions reserved for group boundaries may exist. Unused reserved slots have no valid value guarantee, and the caller must not rely on their content.</li></ul></td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>3</td>
      <td>√</td>
    </tr>
    <tr>
      <td>yOriginOut (aclTensor*)</td>
      <td>Output</td>
      <td>Activation result before weight multiplication (including clamp/alpha/bias effects).</td>
      <td><ul><li>When outputOrigin is true, the shape is [T, H] and the data type matches x. When false, it is a [0] placeholder.</li><li>Does not support a null pointer.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>2 (outputOrigin=true) / 1 (outputOrigin=false)</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the device.</td>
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

- **Return value**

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
      <td>A null pointer exists in x, y1Out, y1ScaleOut, y2Out, y2ScaleOut, yOriginOut, workspaceSize, or executor.</td>
    </tr>
    <tr>
      <td rowspan="5">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="5">161002</td>
      <td>The data type of the input or output is outside the supported range.</td>
    </tr>
    <tr>
      <td>The shape of the input or output does not satisfy the constraints (for example, x is not 2D, or D is not 64-aligned).</td>
    </tr>
    <tr>
      <td>dstType or quantMode does not match a supported value.</td>
    </tr>
    <tr>
      <td>The value of clampLimit, alpha, or bias is invalid (non-finite, non-positive alpha, and so on).</td>
    </tr>
    <tr>
      <td>The combination of weightOptional and groupIndexOptional is invalid (weight passed in the non-group use case).</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_TILING_ERROR</td>
      <td>561002</td>
      <td>Failure in the tiling phase, for example, the number of weight elements does not match T, or the number of dimensions or elements of groupIndexOptional is invalid.</td>
    </tr>
  </tbody></table>

## aclnnSwigluGroupQuantWithDualAxis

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
      <td>Workspace memory address allocated on the device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the device, obtained by the first-phase API aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream that specifies the task to execute.</td>
    </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- `x` only supports the 2D shape `[T, 2H]` and data type FLOAT16 or BFLOAT16. `2H >= 64` is required, and `2H` must be divisible by 64.
- `quantMode` only supports `1`; `dstType` only supports FLOAT8_E4M3FN (default) and FLOAT8_E5M2.
- `weightOptional` is allowed only when `groupIndexOptional` is provided, and the number of elements must be equal to `T`. Passing `weight` in non-group use cases is rejected.
- The element values of `groupIndexOptional` are validated **during device execution**: invalid values (negative values, decreasing values, out-of-range values, or a last element not equal to `T`)
  trigger a device execution exception; for asynchronous calls, the failure may be reported only during subsequent stream synchronization. After the failure, all outputs are unusable.
  The `GetWorkspaceSize` phase validates only metadata (dtype, number of dimensions, and non-zero element count) and does not guarantee valid element values.
- `outputOrigin` supports both true and false: when it is true, `yOriginOut` is `[T, H]`; when it is false, it is a `[0]` placeholder.
- The quantization values of the first output are consistent with those of the single-axis operator `aclnnSwigluGroupQuant` (`quantMode=5`) byte by byte.
- Supports deterministic computation by default; only supports forward.
- `x`, `weightOptional`, and `groupIndexOptional` all support non-contiguous tensors.

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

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
#include "aclnnop/aclnn_swiglu_group_quant_with_dual_axis.h"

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

// The MX V2 path and the dual-axis operator ship an Ascend950/Ascend960 kernel, so
// running their aclnn calls on another SOC fails inside tiling. Report a skip
// instead of a false failure. An unavailable SOC name keeps the legacy
// behaviour of running the example.
inline bool CheckHardwareSupport(const char* operatorName)
{
    const char* socName = aclrtGetSocName();
    if (socName == nullptr) {
        std::cout << "Warning: cannot get SOC name, skip hardware check" << std::endl;
        return true;
    }
    std::cout << "Current SOC: " << socName << std::endl;
    if (strstr(socName, "Ascend950") != nullptr || strstr(socName, "ascend950") != nullptr ||
        strstr(socName, "Ascend960") != nullptr || strstr(socName, "ascend960") != nullptr) {
        return true;
    }
    std::cout << "Warning: " << operatorName << " only supports Ascend950/Ascend960, current SOC '" << socName
              << "' is not supported. Skip test." << std::endl;
    return false;
}

// Owns every acquired resource until stream work has finished. API void pointers
// stay inside this wrapper; callers receive only borrowed tensor descriptors.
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
        // Numel validated every positive dimension and the total product above.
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
        // Keep ownership explicit; a repeatable executor is destroyed by Session.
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
        // Even a failed launch may have submitted work; synchronize before freeing.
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
            if (!CheckHardwareSupport("SwigluGroupQuantWithDualAxis")) {
                std::cout << "\n=== Test SKIPPED (hardware not supported) ===" << std::endl;
                return ACL_SUCCESS;
            }
            const std::vector<int64_t> xShape{64, 128};
            const std::vector<int64_t> yShape{64, 64};
            const std::vector<int64_t> scale1Shape{64, 1, 2};
            const std::vector<int64_t> scale2Shape{1, 64, 2};
            std::vector<uint16_t> xHost(Numel(xShape), 0x3C00);
            std::vector<uint8_t> yHost(Numel(yShape), 0);
            std::vector<uint8_t> scale1Host(Numel(scale1Shape), 0);
            std::vector<uint8_t> scale2Host(Numel(scale2Shape), 0);
            std::vector<uint16_t> originHost(Numel(yShape), 0);

            aclTensor* x = session.CreateTensor(xHost, xShape, ACL_FLOAT16);
            aclTensor* y1 = session.CreateTensor(yHost, yShape, ACL_FLOAT8_E4M3FN);
            aclTensor* s1 = session.CreateTensor(scale1Host, scale1Shape, ACL_FLOAT8_E8M0);
            aclTensor* y2 = session.CreateTensor(yHost, yShape, ACL_FLOAT8_E4M3FN);
            aclTensor* s2 = session.CreateTensor(scale2Host, scale2Shape, ACL_FLOAT8_E8M0);
            aclTensor* origin = session.CreateTensor(originHost, yShape, ACL_FLOAT16);

            uint64_t workspaceSize = 0;
            auto ret = aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize(x, nullptr, nullptr, ACL_FLOAT8_E4M3FN, 1, 7.0,
                                                                         true, 1.702, 1.0, y1, s1, y2, s2, origin,
                                                                         &workspaceSize, session.ExecutorAddress());
            session.Check(ret, "aclnnSwigluGroupQuantWithDualAxis");
            aclOpExecutor* executor = session.PrepareExecutor();
            void* workspace = session.AllocateWorkspace(workspaceSize);
            ret = aclnnSwigluGroupQuantWithDualAxis(workspace, workspaceSize, executor, session.StreamForLaunch());
            session.Check(ret, "aclnnSwigluGroupQuantWithDualAxis");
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
    std::cout << "aclnnSwigluGroupQuantWithDualAxis example succeeded" << std::endl;
    return 0;
}
```
