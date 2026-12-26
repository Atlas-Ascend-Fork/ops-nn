# aclnnQuantMaxV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:38:41.074Z pushedAt=2026-11-25T07:56:35.659Z nl=2 -->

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

## Function

- Description:

The input `x` supports grouping by `groupListOptional` (when `groupListOptional` is not passed, the entire tensor is treated as a single group, that is, Per-Tensor). For each group, the maximum value `amax` of `|x|` is computed, and the quantization result `y` is output. `amax` is a required output. When `xScaleOptional` is passed in, static quantization is used; when it is not passed, dynamic quantization is used. Static quantization does not output `yScaleOutOptional` (pass `nullptr`); dynamic quantization outputs `yScaleOutOptional` (shape is `[numGroups]`, and `[1]` for Per-Tensor).

Compared with `aclnnGroupedQuantMax`, the V2 API supports three capabilities: "optional scale coefficient, optional grouplist grouping, and dynamic quantization output `yScale`". `amax` is upgraded to a required output, and the attribute `dstTypeMax` is added.

This operator supports two modes, static quantization and dynamic quantization, and two implementations, Per-Group and Per-Tensor (when groupListOptional is not passed, Per-Group degenerates to a single group). The combination relationship is as follows:

<table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 180px">
  <col style="width: 180px">
  <col style="width: 240px">
  <col style="width: 500px">
  </colgroup>
  <thead>
    <tr>
      <th>xScaleOptional</th>
      <th>groupListOptional</th>
      <th>Mode</th>
      <th>Output</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>Not passed (<code>nullptr</code>)</td>
      <td>Not passed (<code>nullptr</code>)</td>
      <td>Dynamic Per-Tensor</td>
      <td><code>y</code> + <code>amax[1]</code> (required) + <code>yScaleOutOptional[1]</code> (required)</td>
    </tr>
    <tr>
      <td>Passed</td>
      <td>Not passed (<code>nullptr</code>)</td>
      <td>Static Per-Tensor</td>
      <td><code>y</code> + <code>amax[1]</code> (required) + <code>yScaleOutOptional</code> (not output, pass <code>nullptr</code>)</td>
    </tr>
    <tr>
      <td>Not passed (<code>nullptr</code>)</td>
      <td>Passed</td>
      <td>Dynamic Per-Group</td>
      <td><code>y</code> + <code>amax[G]</code> (required) + <code>yScaleOutOptional[G]</code> (required)</td>
    </tr>
    <tr>
      <td>Passed</td>
      <td>Passed</td>
      <td>Static Per-Group</td>
      <td><code>y</code> + <code>amax[G]</code> (required) + <code>yScaleOutOptional</code> (not output, pass <code>nullptr</code>)</td>
    </tr>
  </tbody></table>

- Formula:

  `groupListOptional` splits `x` into `numGroups` (denoted as `G`) groups along dim-0. `groupList[g]` is the cumulative end position of the first `g+1` groups on dim-0 (cumsum semantics). For each group (`g = 0, 1, …, G-1`):

  $$
  x_g = x\left[\,groupList[g-1] : groupList[g],\ \ldots\,\right] \qquad(\ g = 0\ \text{ when the lower bound is }\ 0\ )
  $$

  $$
  a_g = \max\left(|x_g|\right)
  $$

  **Static quantization** (pass `xScaleOptional`, `xScale[g] = 1/s` is the reciprocal of the regular coefficient `s`):
  $$
  q_g = xScale[g], \qquad y_g = \mathrm{Cast}\left(x_g \times q_g,\ dstType,\ roundMode\right)
  $$

  **Dynamic quantization** (do not pass `xScaleOptional`, `dstTypeMax` is the maximum finite value of the target type; for `dstType=35/36`, 57344 / 448 is always used and the passed value does not participate in the computation):

  $$
  q_g = \begin{cases}
  \dfrac{dstTypeMax}{a_g}, & a_g > 0 \\[4pt]
  0, & a_g = 0
  \end{cases}, \qquad
  y_g = \mathrm{Cast}\left(x_g \times q_g,\ dstType,\ roundMode\right)
  $$

  **Output**:

  $$
  amax[g] = a_g \quad(\text{ required output}), \qquad
  y = \mathrm{Concat}\left(y_0,\ y_1,\ \ldots,\ y_{G-1}\right), \qquad
  yScale[g] = \dfrac{1}{q_g} \quad(\text{ dynamic quantization output only})
  $$

  Here, `yScaleOutOptional` is the quantization coefficient of `y` under dynamic quantization (`yScale[g] = 1/q_g`, that is, `amax[g] / dstTypeMax`; when `a_g = 0`, `q_g = 0`, and correspondingly `yScale[g] = 0`), satisfying `x ≈ y × yScale`. Static quantization does not output `yScaleOutOptional` (pass `nullptr`). Under dynamic quantization, `dstTypeMax = 0` behaves the same way: `q_g = 0`, `y` and `yScale` are all 0, and `amax` is still output normally.

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnQuantMaxV2GetWorkspaceSize" API to obtain the workspace size required for computation and the executor that includes the operator computation process, and then call the "aclnnQuantMaxV2" API to execute the computation.

```cpp
aclnnStatus aclnnQuantMaxV2GetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *xScaleOptional,
  const aclTensor *groupListOptional,
  const char      *roundMode,
  int64_t          dstType,
  float            dstTypeMax,
  const aclTensor *yOut,
  const aclTensor *amaxOut,
  const aclTensor *yScaleOutOptional,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnQuantMaxV2(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnQuantMaxV2GetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1500px"><colgroup>
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 350px">
    <col style="width: 250px">
    <col style="width: 100px">
    <col style="width: 100px">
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
        <th>Dimension (shape)</th>
        <th>Non-contiguous Tensor</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>x (aclTensor*)</td>
        <td>Input</td>
        <td>Indicates the tensor to be quantized, corresponding to <code>x</code> in the formula.</td>
        <td><ul><li>Supports empty tensor.</li></ul></td>
        <td>FLOAT32, FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>2-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>xScaleOptional (aclTensor*)</td>
        <td>Optional input</td>
        <td>Indicates the reciprocal of the quantization scaling factor <code>s</code>.</td>
        <td><ul><li><code>nullptr</code>: indicates dynamic quantization, where the quantization coefficient is computed on the fly based on the group's <code>amax</code>.</li></ul><ul><li>Non-<code>nullptr</code>: indicates static quantization.</li></ul><ul><li>Does not support empty tensor.</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>groupListOptional (aclTensor*)</td>
        <td>Optional input</td>
        <td>Indicates the offset of each group of input x on axis 0 (cumsum mode), corresponding to group_list in the formula.</td>
        <td><ul><li>Indicates the cumulative end positions of the quantization groups. Each value must be within the range <code>[0, x.shape[0]]</code> and non-decreasing (equal values are allowed, that is, empty groups), and the last value must equal the size of axis 0 of x. Consistent with V1, this numeric constraint is guaranteed by the caller. Neither the aclnn C API nor the PyTorch API (<code>cann_ops_nn.quant_max</code>) performs validation (to avoid synchronous D2H overhead). The result is undefined if the constraint is violated.</li></ul><ul><li><code>nullptr</code>: indicates Per-Tensor (the entire tensor is treated as a single group).</li></ul><ul><li>Non-<code>nullptr</code>: indicates Per-Group.</li></ul><ul><li>Shape is [num_groups], and num_groups ranges from 1 to 384.</li></ul><ul><li>Does not support empty tensor.</li></ul></td>
        <td>INT64</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>roundMode (const char*)</td>
        <td>Input</td>
        <td>Indicates the rounding mode used when converting the quantization result to the target type (required attribute).</td>
        <td><ul><li><code>dstType=34</code> supports "round" and "hybrid".</li></ul><ul><li><code>dstType=35/36</code> supports only "rint".</li></ul><ul><li>"round": rounds to the nearest representable value; a value exactly halfway between two representable values is rounded away from zero (AscendC <code>RoundMode::CAST_ROUND</code>).</li></ul><ul><li>"hybrid": hybrid rounding supported only for HIFLOAT8 (<code>CAST_HYBRID</code>, described in the AscendC documentation as a kind of stochastic rounding). The output is reproducible for the same input; it is identical to "round" when the pre-rounding quantized value <code>|x × q_g|</code> falls within <code>[2^-3, 2^4)</code>, and may differ from "round" outside that range (where HIFLOAT8 has fewer mantissa bits). Use "round" for accuracy comparison.</li></ul><ul><li>"rint": round to nearest, ties to even (<code>CAST_RINT</code>).</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>dstType (int64_t)</td>
        <td>Input</td>
        <td>Indicates the target data type of <code>yOut</code> (required attribute).</td>
        <td><ul><li>Supported values: <code>34</code> = HIFLOAT8, <code>35</code> = FLOAT8_E5M2, <code>36</code> = FLOAT8_E4M3FN.</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>dstTypeMax (float)</td>
        <td>Input</td>
        <td>Indicates the maximum finite value of the target type.</td>
        <td><ul><li>Default value <code>15.0</code>, value range <code>0 - 32768</code>; the value must be finite. The range check always applies to the passed value.</li></ul><ul><li>Takes effect only in Dynamic mode (does not participate in coefficient computation in Static mode).</li></ul><ul><li>Only <code>dstType=34</code> (HIFLOAT8) uses the passed value. For <code>dstType=35</code> (FLOAT8_E5M2) and <code>36</code> (FLOAT8_E4M3FN), the passed value does not participate in the computation; the maximum finite value of the target type (57344 and 448) is used instead.</li></ul><ul><li>In Dynamic mode with <code>dstTypeMax=0</code>: the quantization coefficient <code>q=0</code>, <code>y</code> and <code>yScale</code> are all 0, and <code>amax</code> is still output normally.</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>yOut (aclTensor*)</td>
        <td>Output</td>
        <td>Indicates the quantization result, corresponding to <code>y</code> in the formula.</td>
        <td><ul><li>Shape is exactly the same as <code>x</code>.</li></ul><ul><li>dtype is determined by <code>dstType</code>.</li></ul></td>
        <td>HIFLOAT8, FLOAT8_E5M2, FLOAT8_E4M3FN</td>
        <td>ND (same as <code>x</code>)</td>
        <td>2-8</td>
        <td>√</td>
      </tr>
      <tr>
        <td>amaxOut (aclTensor*)</td>
        <td>Output</td>
        <td>Indicates the maximum absolute value of <code>x</code> in each group before quantization.</td>
        <td><ul><li>Required output.</li></ul><ul><li>Shape must be <code>[numGroups]</code> (<code>[1]</code> for Per-Tensor).</li></ul><ul><li>Data type must be consistent with <code>x</code>.</li></ul><ul><li><code>amax</code> is converted from the maximum taken in the FLOAT32 domain to the data type of <code>x</code> using <code>CAST_RINT</code>, and its value is the exact maximum of <code>|x|</code> in each group: the maximum is always one of the input elements, so this conversion introduces no rounding error (for NaN / Inf handling, see Constraints).</li></ul></td>
        <td>FLOAT32, FLOAT16, BFLOAT16</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>yScaleOutOptional (aclTensor*)</td>
        <td>Optional output</td>
        <td>Indicates the quantization coefficient of <code>y</code> (<code>yScale = 1/q</code>, which is <code>amax/dstTypeMax</code> under dynamic quantization).</td>
        <td><ul><li>Output only under dynamic quantization (when <code>xScaleOptional</code> is not passed). Shape must be <code>[numGroups]</code> (<code>[1]</code> for Per-Tensor).</li></ul><ul><li>Pass <code>nullptr</code> for static quantization.</li></ul><ul><li>Supports non-contiguous views (internal Contiguous computation + ViewCopy write-back with original strides).</li></ul></td>
        <td>FLOAT32</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>workspaceSize (uint64_t*)</td>
        <td>Output</td>
        <td>Returns the workspace size to be allocated on the Device side.</td>
        <td><ul><li>-</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>executor (aclOpExecutor**)</td>
        <td>Output</td>
        <td>Returns the op executor, which includes the operator computation process.</td>
        <td><ul><li>-</li></ul></td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
    </tbody></table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
    <col style="width: 300px">
    <col style="width: 150px">
    <col style="width: 550px">
    </colgroup>
    <thead>
      <tr>
        <th>Return Value</th>
        <th>Error Code</th>
        <th>Description</th>
      </tr></thead>
    <tbody>
      <tr>
        <td>ACLNN_ERR_PARAM_NULLPTR</td>
        <td>161001</td>
        <td><code>x</code>, <code>yOut</code>, <code>amaxOut</code>, or <code>roundMode</code> contains a null pointer.</td>
      </tr>
      <tr>
        <td rowspan="12">ACLNN_ERR_PARAM_INVALID</td>
        <td rowspan="12">161002</td>
        <td>The data type of <code>x</code> or <code>amaxOut</code> is not in the supported range.</td>
      </tr>
      <tr>
        <td>The data type of <code>xScaleOptional</code> is not FLOAT32, or the data type of <code>groupListOptional</code> is not INT64.</td>
      </tr>
      <tr>
        <td>The shape of <code>amaxOut</code> is not <code>[numGroups]</code> (<code>[1]</code> for Per-Tensor).</td>
      </tr>
      <tr>
        <td>The data type of <code>amaxOut</code> is inconsistent with <code>x</code>.</td>
      </tr>
      <tr>
        <td>The data type of <code>yScaleOutOptional</code> is not FLOAT32.</td>
      </tr>
      <tr>
        <td><code>xScaleOptional</code> is not passed (Dynamic) but <code>yScaleOutOptional</code> is <code>nullptr</code>, or the shape of <code>yScaleOutOptional</code> is not <code>[numGroups]</code> (<code>[1]</code> for Per-Tensor).</td>
      </tr>
      <tr>
        <td><code>xScaleOptional</code> is passed (Static) but <code>yScaleOutOptional</code> is not <code>nullptr</code> (static quantization does not output <code>yScale</code>).</td>
      </tr>
      <tr>
        <td><code>dstType</code> is not in <code>{34, 35, 36}</code>, the data type of <code>yOut</code> is inconsistent with <code>dstType</code>, or <code>roundMode</code> is an empty string or does not match <code>dstType</code>.</td>
      </tr>
      <tr>
        <td><code>dstTypeMax</code> exceeds <code>0 - 32768</code> or is not finite (NaN / Inf).</td>
      </tr>
      <tr>
        <td>The number of dimensions of <code>x</code> is not in 2-8, or the shape of <code>yOut</code> is inconsistent with <code>x</code>.</td>
      </tr>
      <tr>
        <td>The number of dimensions of <code>xScaleOptional</code> or <code>groupListOptional</code> is not 1, either of them is an empty Tensor, or <code>numGroups</code> is not in <code>1 - 384</code>.</td>
      </tr>
      <tr>
        <td>When both <code>xScaleOptional</code> and <code>groupListOptional</code> are passed, their <code>numGroups</code> values are inconsistent.</td>
      </tr>
    </tbody></table>

## aclnnQuantMaxV2

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
    <col style="width: 180px">
    <col style="width: 120px">
    <col style="width: 700px">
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
        <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnQuantMaxV2GetWorkspaceSize.</td>
      </tr>
      <tr>
        <td>executor</td>
        <td>Input</td>
        <td>Op executor, which includes the operator computation process.</td>
      </tr>
      <tr>
        <td>stream</td>
        <td>Input</td>
        <td>AscendCL Stream that specifies the task to execute.</td>
      </tr>
    </tbody></table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation:
  - aclnnQuantMaxV2 defaults to a deterministic implementation.
  - The rounding result of `roundMode="hybrid"` is likewise determined by the input, and the output is reproducible for the same input.

- Special values (NaN / Inf / overflow; a group containing NaN / Inf does not satisfy `x ≈ y × yScale`):
  - Under dynamic quantization, when a group contains NaN (whether or not it also contains Inf): `amax = NaN` and `yScale = NaN` for that group, and `y` of that group is all 0; other groups are not affected.
  - Under dynamic quantization, when a group contains Inf and no NaN: `amax = Inf` and `yScale = Inf` for that group, and `y` of that group is all 0; other groups are not affected.
  - Under static quantization, NaN / Inf do not participate in the coefficient computation: `y` is still computed element by element as `x × xScale`, where the `y` of a NaN element is 0 and the `y` of an Inf element is saturated to the maximum finite value of the target type (the sign is kept); `amax` still outputs NaN / Inf as is.
  - When a quantized value exceeds the representable range of the target type, it is saturated to the maximum finite value of the target type (for example, ±448 for FLOAT8_E4M3FN). In Per-Tensor mode the whole `x` is treated as one group, and the rules above apply in the same way.
  - Under dynamic quantization, `yScale` is `amax / dstTypeMax`. When `amax < dstTypeMax × 2^-149`, this value is smaller than the minimum FLOAT32 subnormal, so `yScale` is output as 0 and `x ≈ y × yScale` does not hold (`amax` is still reported faithfully and `y` is still quantized by the formula above).

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_quant_max_v2.h"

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
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate device-side memory
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy host-side data to device-side memory
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create aclTensor
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

int aclnnQuantMaxV2Test(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Init acl success.\n");

    // Dynamic quantization + grouping scenario: x shape [T, H] = [8, 4], group_list = {4, 8} indicates two groups of 4 rows each
    std::vector<int64_t> xShape = {8, 4};
    std::vector<int64_t> groupListShape = {2};
    std::vector<int64_t> amaxShape = {2};
    std::vector<int64_t> yScaleShape = {2};

    // Choose x values to cover multiple cases
    std::vector<float> xHostData = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f,
                                    0.5f, -0.5f, 0.0f, 448.0f, -448.0f, 0.125f, -0.125f, 2.5f};
    std::vector<int64_t> groupListHostData = {4, 8};

    // Initialize output y to 0 (dstType = 36 corresponds to FLOAT8_E4M3FN)
    std::vector<uint8_t> yHostData(GetShapeSize(xShape), 0);
    // Initialize amax and yScale to 0
    std::vector<float> amaxHostData(GetShapeSize(amaxShape), 0.0f);
    std::vector<float> yScaleHostData(GetShapeSize(yScaleShape), 0.0f);

    void* xDeviceAddr = nullptr;
    void* groupListDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* amaxDeviceAddr = nullptr;
    void* yScaleDeviceAddr = nullptr;
    aclTensor* xTensor = nullptr;
    aclTensor* groupListTensor = nullptr;
    aclTensor* yTensor = nullptr;
    aclTensor* amaxTensor = nullptr;
    aclTensor* yScaleTensor = nullptr;

    // Create input x tensor
    ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_FLOAT, &xTensor);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> xTensorPtr(xTensor, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> xDeviceAddrPtr(xDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create input group_list tensor (int64, shape [2])
    ret = CreateAclTensor(groupListHostData, groupListShape, &groupListDeviceAddr, aclDataType::ACL_INT64,
                          &groupListTensor);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> groupListTensorPtr(groupListTensor, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> groupListDeviceAddrPtr(groupListDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create output y tensor (FLOAT8_E4M3FN, shape same as x)
    ret = CreateAclTensor(yHostData, xShape, &yDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &yTensor);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> yTensorPtr(yTensor, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> yDeviceAddrPtr(yDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create output amax tensor (float, shape [2])
    ret = CreateAclTensor(amaxHostData, amaxShape, &amaxDeviceAddr, aclDataType::ACL_FLOAT, &amaxTensor);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> amaxTensorPtr(amaxTensor, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> amaxDeviceAddrPtr(amaxDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create output yScale tensor (float, shape [2])
    ret = CreateAclTensor(yScaleHostData, yScaleShape, &yScaleDeviceAddr, aclDataType::ACL_FLOAT, &yScaleTensor);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> yScaleTensorPtr(yScaleTensor, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> yScaleDeviceAddrPtr(yScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 3. Call the aclnnQuantMaxV2 API
    // Not passing xScale (nullptr) indicates dynamic quantization; for static quantization, pass xScale and set yScale to nullptr
    const char* roundMode = "rint";
    int64_t dstType = 36; // FLOAT8_E4M3FN
    float dstTypeMax = 15.0f;
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // First-phase API: obtain the workspace size
    ret = aclnnQuantMaxV2GetWorkspaceSize(xTensor, nullptr, groupListTensor, roundMode, dstType, dstTypeMax, yTensor,
                                          amaxTensor, yScaleTensor, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMaxV2GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("aclnnQuantMaxV2GetWorkspaceSize success, workspaceSize: %lu\n", workspaceSize);

    // Allocate workspace
    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    // Second-phase API: execute the computation
    ret = aclnnQuantMaxV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMaxV2 failed. ERROR: %d\n", ret); return ret);

    // 4. Synchronous wait
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("aclnnQuantMaxV2 execution success.\n");

    // 5. Retrieve the result
    auto ySize = GetShapeSize(xShape);
    ret = aclrtMemcpy(yHostData.data(), ySize * sizeof(uint8_t), yDeviceAddr, ySize * sizeof(uint8_t),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y from device to host failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(amaxHostData.data(), GetShapeSize(amaxShape) * sizeof(float), amaxDeviceAddr,
                      GetShapeSize(amaxShape) * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy amax from device to host failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(yScaleHostData.data(), GetShapeSize(yScaleShape) * sizeof(float), yScaleDeviceAddr,
                      GetShapeSize(yScaleShape) * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy yScale from device to host failed. ERROR: %d\n", ret); return ret);

    for (int64_t i = 0; i < ySize; i++) {
        LOG_PRINT("yOut[%ld] is: %d\n", i, yHostData[i]);
    }
    for (int64_t i = 0; i < GetShapeSize(amaxShape); i++) {
        LOG_PRINT("amaxOut[%ld] is: %f\n", i, amaxHostData[i]);
    }
    for (int64_t i = 0; i < GetShapeSize(yScaleShape); i++) {
        LOG_PRINT("yScaleOut[%ld] is: %f\n", i, yScaleHostData[i]);
    }

    return ACL_SUCCESS;
}

int main()
{
    // 1. (Boilerplate) device/stream initialization, see the acl API manual
    // Fill in deviceId according to your actual device
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclnnQuantMaxV2Test(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMaxV2Test failed. ERROR: %d\n", ret); return ret);

    Finalize(deviceId, stream);
    LOG_PRINT("All test cases passed!\n");
    return 0;
}
```
