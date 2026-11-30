# aclnnRotateQuantV2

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
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Description

- **Differences from V1**:
  - V2 adds the `group_list` and `group_list_type` parameters, which are used to specify the quantization grouping.

- **User selection recommendations**:
  - If you need to specify the quantization grouping, select V2.

- API functions: Performs a rotation transformation on tensor x, then performs the optional clamp operation, and finally performs MX quantization (the target data type is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2).
- Computation formula:
  1. Rotation transformation

    $$
    Y = (x.\text{reshape}(*,k) @ \text{rotation}).\text{reshape}(m, n)
    $$

    Here, $\mathbf{x} \in \mathbb{R}^{m \times n}$, $\mathbf{Y} \in \mathbb{R}^{m \times n}$, and $\mathbf{rotation} \in \mathbb{R}^{k \times k}$.

  2. When alpha is within the valid value range (0.0, 1.0), perform the clamp computation

    $$
    groupMaxVal = GroupMax(|Y|) \\
    limit = alpha * groupMaxVal \\
    Y = Y.clamp(min=-limit, max=limit)
    $$

    Here, GroupMax indicates that every 32 values form a group, and the maximum value in the group is computed.

  3. Perform quantization

    <!-- npu="A3,910b" id7 -->
    - <term>Atlas A3 products</term> and <term>Atlas A2 products</term>: symmetric dynamic quantization (per-token row-wise quantization)
      - Scaling factor computation (computed per row)

        $$
        s_i = \frac{\max_{j \in [0,\ n-1]} |Y_{i,j}|}{C_{\text{MAX}}}
        $$

        Here, $s_i$ is the scaling factor of row $i$. $C_{\text{MAX}}$ is the maximum value of the quantization range, which is 127 for int8 and 7 for quint4x2.
      - Quantization computation

        $$
        y_{i,j} = \frac{Y_{i,j}}{s_i}
        $$

    <!-- end id7 -->
    <!-- npu="950" id8 -->
    - <term>Ascend 950PR&950DT products</term>: MX quantization

      - Scenario 1, when scaleAlg is 0:
        - The input x is grouped every k = 32 values along the axis dimension. A group of k values $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized into $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, with k = 32.

          $$
          shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
          mxscale = 2^{shared\_exp}\\
          P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space 32\\
          $$

        - The quantized $P_{i}$ values form the output yOut at the corresponding positions of $V_{i}$, and mxscale values form the output mxscaleOut by groups along the corresponding axis dimension.

        - emax: the exponent position of the largest normal number of the corresponding data type.

            |   DataType    | emax |
            | :-----------: | :--: |
            |  FLOAT4_E2M1  |  2   |
            | FLOAT8_E4M3FN |  8   |
            |  FLOAT8_E5M2  |  15  |

      - Scenario 2, when scaleAlg is 1, involves only FP8 types:
        - The long vector is divided into blocks of length k. A block scaling factor $S_{fp32}^b$ is computed independently for each block, and then all elements in the block are mapped to the target low-precision type FP8 using the same $S_{fp32}^b$. If the last block has fewer than k elements, the missing values are treated as 0 and the block is processed as a complete block.
        - Find the maximum absolute value in the block:

          $$
          Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
          $$

        - Map FP32 to the range representable by the target data type FP8, where $Amax(DType)$ is the maximum value representable by the target precision:

          $$
          S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
          $$

        - Convert the block scaling factor $S_{fp32}^b$ to the scaling value $S_{ue8m0}^b$ representable in the FP8 format.
        - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the block floating-point scaling factor $S_{fp32}^b$.
        - To avoid overflow during quantization, round the exponent up within the range representable by FP8:

          $$
          E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, and } E_{int}^b < 254 \text{ and } M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a subnormal number, and } M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{otherwise} \end{cases}
          $$

        - Compute the block scaling factor: $S_{ue8m0}^b=2^{E_{int}^b}$.
        - Compute the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$.
        - Apply the final step of quantization. For each element in the block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final output quantization result is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ is the scaling factor of the block, that is, $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ is the quantized data in the block.

      - Scenario 3, when scaleAlg is 2, involves only the FP4_E2M1 type:
        - When dstTypeMax = 6.0/7.0:
          - The input x is grouped every k = 32 values along the axis dimension. A group of k values $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized into $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, with k = 32:

            $$
            shared\_exp = \begin{cases} ceil(log_2(max_i(|V_i|))) - emax, & \text{if the previous one/two high bits of the mantissa are 1 and the mantissa is not all 0} \\ floor(log_2(max_i(|V_i|))) - emax, & \text{otherwise} \end{cases} \\
            $$

            $$
            P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space 32\\
            $$

          - The quantized $P_{i}$ values form the output yOut at the corresponding positions of $V_{i}$, and mxscale values form the output mxscaleOut by groups along the corresponding axis dimension.
        - When dstTypeMax != 6.0/7.0:
          - The long vector is divided into blocks of length k. A block scaling factor $S_{fp32}^b$ is computed independently for each block, and then all elements in the block are mapped to the target low-precision type using the same $S_{fp32}^b$. If the last block has fewer than k elements, the missing values are treated as 0 and the block is processed as a complete block.
          - Find the maximum absolute value in the block:

            $$
            Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
            $$

          - Map FP32 to the range representable by the target data type, where when dst_max_value = 0, $Amax(DType)$ is the maximum value representable by the target precision, and when dst_max_value != 0, $Amax(DType)$ is the passed dst_max_value:

            $$
            S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
            $$

          - Convert the block scaling factor $S_{fp32}^b$ to the scaling value $S_{ue8m0}^b$ representable in the FP4_E2M1 format.
          - Extract the unbiased exponent $E_{int}^b$ and the mantissa $M_{fixp}^b$ from the block floating-point scaling factor $S_{fp32}^b$.
          - To avoid overflow during quantization, round the exponent up within the range representable by FP4_E2M1:

            $$
            E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{if } S_{fp32}^b \text{ is a normal number, and } E_{int}^b < 254 \text{ and } M_{fixp}^b > 0 \\ E_{int}^b, & \text{otherwise} \end{cases}
            $$

          - Compute the block scaling factor: $S_{ue8m0}^b=2^{E_{int}^b}$.
          - Compute the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$.
          - Apply the final step of quantization. For each element in the block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final output quantization result is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ is the scaling factor of the block, that is, $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ is the quantized data in the block.
          - The quantized $P_{i}$ values form the output yOut at the corresponding positions of $V_{i}$, and mxscale values form the output mxscaleOut by groups along the corresponding axis dimension.

    <!-- end id8 -->

## Prototype

Each operator is a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnRotateQuantV2GetWorkspaceSize` API to obtain the input parameters and the workspace size required for the computation, and then call the `aclnnRotateQuantV2` API to execute the computation.

```c++
aclnnStatus aclnnRotateQuantV2GetWorkspaceSize(
  const aclTensor   *x,
  const aclTensor   *rotation,
  const aclTensor   *alpha,
  const aclTensor   *group_list,
  int64_t            group_list_type,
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
      <th>Instructions</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Shape</th>
      <th>Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x(aclTensor*)</td>
      <td>Input</td>
      <td>Input tensor to be rotated and quantized</td>
      <td>Empty tensors are supported.</td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rotation(aclTensor*)</td>
      <td>Input</td>
      <td>Rotation matrix</td>
      <td>Empty tensors are supported.</td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2 or 3 or 4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alpha(aclTensor*)</td>
      <td>Input</td>
      <td>Scaling coefficient of the range that clamp needs to limit</td>
      <td>Optional parameter. The shape is (1,), the data type is BFLOAT16, and the valid value range is (0.0, 1.0). If it is outside the valid value range, clamp is not performed.</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>-</td>
    </tr>
    <tr>
      <td>group_list(aclTensor*)</td>
      <td>Optional input</td>
      <td>Quantization group size distribution of the input `x`.</td>
      <td>Empty tensors are not supported.</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>group_list_type(int64_t)</td>
      <td>Input</td>
      <td>Grouping method of the group_list input.</td>
      <td>When group_list is not nullptr, the values 0 and 1 are supported.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis(int64_t)</td>
      <td>Input</td>
      <td>Axis on which quantization occurs (reduce axis)</td>
      <td>Currently, only -1 or a positive index of the last dimension is supported.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode(char*)</td>
      <td>Input</td>
      <td>Data conversion mode</td>
      <td>"rint", "round", and "floor" are supported. When a null pointer is passed, the "rint" mode is used.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg(int64_t)</td>
      <td>Input</td>
      <td>Scale computation algorithm</td>
      <td>The values 0, 1, and 2 are supported.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax(double)</td>
      <td>Input</td>
      <td>Maximum value of the target quantization type</td>
      <td>The value 0.0 or a value within [6.0, 12.0] is supported (indicating that Amax is the passed value).</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>trans(bool)</td>
      <td>Input</td>
      <td>Whether to transpose the output y</td>
      <td>Currently, only false is supported.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut(aclTensor*)</td>
      <td>Output</td>
      <td>Quantized output tensor</td>
      <td>The output tensor must be pre-allocated. The data type of yOut is the quantization output type (y_dtype). It is passed as a parameter when calling a torch single-operator API. When calling aclnn, there is no need to pass a separate y_dtype parameter; the dtype can be obtained from yOut.</td>
      <td>FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2, INT8, INT32</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleOut(aclTensor*)</td>
      <td>Output</td>
      <td>Scaling factor computed by dynamic quantization</td>
      <td>The output tensor must be pre-allocated.</td>
      <td>FLOAT8_E8M0, FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize(uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be requested on the Device</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor(aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the op executor, which contains the operator computation process</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return value**

  Returns the aclnnStatus status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API completes the input validation and reports an error in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1155px"><colgroup>
  <col style="width: 288px">
  <col style="width: 125px">
  <col style="width: 742px">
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
      <td>A null pointer exists in the input parameters.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type, dimension, shape, or parameter value of the input parameters does not meet the constraints.</td>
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
      <td>Memory address of the workspace requested on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size requested on the Device, obtained from the first-phase API aclnnRotateQuantV2GetWorkspaceSize.</td>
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
  </tbody>
  </table>

- **Return value**

  Returns the aclnnStatus status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT products</term>:
  - group_list can be passed as nullptr.
  - When group_list is not nullptr:
    - group_list_type must be a value from [0, 1].
    - group_list has shape (E,), where E is the number of groups. E must be greater than or equal to 1 and less than or equal to 1024.
    - The values of group_list must meet the following conditions. Otherwise, the output is not guaranteed to be as expected:
      - When group_list_type is 0, group_list must be a non-negative, monotonically non-decreasing sequence. It represents the cumsum result (cumulative sum) of each group size after grouping, and the last value must be less than or equal to the first dimension of the Tensor x.
      - When group_list_type is 1, group_list must be a non-negative sequence. It represents the size of each group after grouping, and the sum of the values must be less than or equal to the first dimension of the Tensor x.
    - Empty rotation tensors are not supported.
  - When group_list is nullptr, x has shape (*, N) with a dimension range of [1, 7], and rotation has shape (K, K) or (N/K, K, K) with a dimension range of [2, 3]. K currently supports only 32, 64, 128, and 256.
  - When group_list is not nullptr, x has shape (M, N) with exactly two dimensions, and rotation has shape (E, K, K) or (E, N/K, K, K) with a dimension range of [3, 4]. K currently supports only 32, 64, 128, and 256.
  - The length of the last dimension of x (N) must be an integer multiple of K.
  - The output type of yOut is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2, and the shape is the same as that of x.
  - x and rotation must have the same data type, either both BFLOAT16 or both FLOAT16.
  - The lengths of the last two dimensions of rotation must be the same.
  - The shape of scaleOut must be (*, CeilDiv(N,64), 2), with a dimension range of 2 to 8, and the data type is FLOAT8_E8M0.
  - The data type of yOut must be in [FLOAT4_E2M1,FLOAT8_E4M3FN,FLOAT8_E5M2], and the shape of yOut must be the same as that of x.
  - alpha is an optional input. When it is not a null pointer, its shape is (1,), its data type is BFLOAT16, and its valid value range is (0.0, 1.0). When a null pointer is passed or the value is outside the valid range, clamp is not performed.
  - axis currently supports only -1 or D-1, where D is the number of dimensions of x.
  - roundMode supports "rint", "round", and "floor". When a null pointer is passed, the "rint" mode is used. When the data type of yOut is FLOAT8_E4M3FN or FLOAT8_E5M2, roundMode supports only "rint".
  - scaleAlg supports the values 0, 1, and 2. When the data type of yOut is FLOAT8_E4M3FN or FLOAT8_E5M2, only 0 and 1 are supported. When the data type of yOut is FLOAT4_E2M1, only 0 and 2 are supported.
  - dstTypeMax: when scaleAlg = 2, dstTypeMax must be within [6.0, 12.0]. In other scenarios, only 0.0 is supported.
  - trans currently supports only false.
<!-- end id9 -->
<!-- npu="A3,910b" id10 -->
- <term>Atlas A3 products</term> and <term>Atlas A2 products</term>:
  - group_list supports only nullptr.
  - x has shape (M, N), and rotation has shape (K, K).
  - rotation must be a square matrix (K, K).
  - The length of the second dimension of x (N) must be an integer multiple of K, and N must be divisible by 8.
  - When the output type of yOut is int8, the shape of y must be the same as that of x (M, N).
  - When the output type of yOut is int32, the shape of y must be (M, N//8).
  - x and rotation must have the same data type.
  - scaleOut has shape (M), and the data type is FLOAT.
  - alpha is an optional input. The current version supports only nullptr.
  - axis currently supports only -1 or 1.
  <!-- npu="A3,910b" id11 -->
  - For <term>Atlas A3 products</term> and <term>Atlas A2 products</term>, roundMode currently supports only rint.
  <!-- end id11 -->
  - scaleAlg currently supports only 0.
  - dstTypeMax currently supports only 0.0.
  - trans currently supports only false.
  - N is within [128, 16000].
  - K is within [16, 1024].
  - scaleOut supports only one dimension.

<!-- end id10 -->
- Deterministic computation:
  - aclnnRotateQuantV2 is a deterministic implementation by default.

## Examples

The example code is as follows for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

This example uses the V2 API to perform ordinary RotateQuant: group_list is passed as nullptr, and group_list_type is set to 0. Select the supported output data type and scale layout based on the running device, and do not enable group quantization.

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
    int32_t deviceId = 0; // Select deviceId based on the actual device.
    bool aclReady = false;
    bool deviceReady = false;
    aclrtStream stream = nullptr;
    void* workspace = nullptr;
    std::vector<aclTensor*> tensors;
    std::vector<void*> buffers;

    ~Resources()
    {
        // On exception exit, also wait for submitted tasks to finish before freeing the referenced memory.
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

    // Strides are computed by logical element. The device storage byte count is explicitly provided by the caller by dtype.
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
                          soc.rfind("ascend960dt", 0) == 0 || soc.rfind("ascend960pr", 0) == 0;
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

        // uint16_t stores the raw FP16 bits: 0x3800=0.5, 0x3c00=1.0. A 2D identity rotation matrix is used.
        std::vector<uint16_t> xHost(M * N, 0x3800);
        std::vector<uint16_t> rotHost(K * K, 0);
        for (int64_t j = 0; j < K; ++j) {
            rotHost[j * K + j] = 0x3c00;
        }

        // Both INT8 and FP8 use one byte per element. The FP8 branch only prints the raw encoding.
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

        // V2 ordinary mode compatibility: an empty group list is passed on all platforms, and group_list_type explicitly uses the default semantic value 0.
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
            // The raw encoding of FP8/E8M0 cannot be directly interpreted as the integer value of the quantization result.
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
