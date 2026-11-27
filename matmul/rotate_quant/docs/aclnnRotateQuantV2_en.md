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
  - The V2 version adds the `group_list` and `group_list_type` parameters, which specify the quantization grouping.

- **User selection recommendation**:
  - If you need to specify the quantization grouping, select the V2 version.

- API function: Performs a rotation transformation on tensor x, then applies an optional clamp operation, and finally performs MX quantization (the destination data type is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2).
- Computation formula:
  1. Rotation transformation

    $$
    Y = (x.\text{reshape}(*,k) @ \text{rotation}).\text{reshape}(m, n)
    $$

    Where: $\mathbf{x} \in \mathbb{R}^{m \times n}$, $\mathbf{Y} \in \mathbb{R}^{m \times n}$, $\mathbf{rotation} \in \mathbb{R}^{k \times k}$.

  2. When alpha is within the valid value range (0.0, 1.0), perform the clamp computation

    $$
    groupMaxVal = GroupMax(|Y|) \\
    limit = alpha * groupMaxVal \\
    Y = Y.clamp(min=-limit, max=limit)
    $$

    Where: GroupMax indicates that every 32 elements form a group, and the maximum value within each group is computed.

  3. Perform quantization

    <!-- npu="A3,910b" id7 -->
    - <term>Atlas A3 products</term>, <term>Atlas A2 products</term>: symmetric dynamic quantization (pertoken row-wise quantization)
      - Scale factor computation (row-wise computation)

        $$
        s_i = \frac{\max_{j \in [0,\ n-1]} |Y_{i,j}|}{C_{\text{MAX}}}
        $$

        Where: $s_i$ is the scale factor of row $i$; $C_{\text{MAX}}$ is the maximum value of the quantization range, which is 127 for int8 and 7 for quint4x2.
      - Quantization computation

        $$
        y_{i,j} = \frac{Y_{i,j}}{s_i}
        $$

    <!-- end id7 -->
    <!-- npu="950" id8 -->
    - <term>Ascend 950PR&950DT products</term>: MX quantization

      - Scenario 1, when scaleAlg is 0:
        - Group the input x along the axis dimension into groups of k = 32 numbers. Each group of k numbers  $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized to $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = 32

          $$
          shared\_exp = floor(log_2(max_i(|V_i|))) - emax \\
          mxscale = 2^{shared\_exp}\\
          P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space 32\\
          $$

        - The quantized $P_{i}$ values form the output yOut according to the positions of the corresponding $V_{i}$, and mxscale values form the output mxscaleOut according to the corresponding groups along the axis dimension.

        - emax: The exponent of the maximum normal number of the corresponding data type.

            | DataType | emax |
            | :-----------: | :--: |
            |  FLOAT4_E2M1  |  2   |
            | FLOAT8_E4M3FN |  8   |
            |  FLOAT8_E5M2  |  15  |

      - Scenario 2, when scaleAlg is 1, only FP8 types are involved:
        - Divide the long vector into blocks, each with a length of k. Compute a block scale factor $S_{fp32}^b$ for each block individually, and then map all elements within the block to the target low-precision type FP8 using the same $S_{fp32}^b$. If the last block has fewer than k elements, treat the missing values as 0 and process it as a complete block.
        - Find the maximum absolute value in the block:

          $$
          Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
          $$

        - Map FP32 to the representable range of the target data type FP8, where $Amax(DType)$ is the maximum value that the target precision can represent

          $$
          S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
          $$

        - Convert the block scale factor $S_{fp32}^b$ to the representable scale value $S_{ue8m0}^b$ in FP8 format
        - Extract the unbiased exponent $E_{int}^b$ and mantissa $M_{fixp}^b$ from the block floating-point scale factor $S_{fp32}^b$
        - To ensure no overflow during quantization, round up the exponent and keep it within the representable range of FP8:

          $$
          E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为正规数，且} E_{int}^b < 254 \text{且} M_{fixp}^b > 0 \\ E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为非正规数，且} M_{fixp}^b > 0.5 \\ E_{int}^b, & \text{否则} \end{cases}
          $$

        - Compute the block scale factor: $S_{ue8m0}^b=2^{E_{int}^b}$
        - Compute the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
        - The final step applied for quantization: for each element in a block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantization output is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ denotes the scale factor of the block, that is, $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ denotes the quantized data in the block.

      - Scenario 3, when scaleAlg is 2, only the FP4_E2M1 type is involved:
        - When dstTypeMax = 6.0/7.0:
          - Group the input x along the axis dimension into groups of k = 32 numbers. Each group of k numbers  $\{\{V_i\}_{i=1}^{k}\}$ is dynamically quantized to $\{mxscale1, \{P_i\}_{i=1}^{k}\}$, k = 32:

            $$
            shared\_exp = \begin{cases} ceil(log_2(max_i(|V_i|))) - emax, & \text{如果} 尾数位的高比特前一/两位 \text{为1，且尾数不全为0} \\ floor(log_2(max_i(|V_i|))) - emax, & \text{其它} \end{cases} \\
            $$

            $$
            P_i = cast\_to\_dst\_type(V_i/mxscale, round\_mode), \space i\space from\space 1\space to\space 32\\
            $$

          - The quantized $P_{i}$ values form the output yOut according to the positions of the corresponding $V_{i}$, and mxscale values form the output mxscaleOut according to the corresponding groups along the axis dimension.
        - When dstTypeMax != 6.0/7.0:
          - Divide the long vector into blocks, each of length k. Compute a block scale factor $S_{fp32}^b$ for each block separately, and then map all elements in the block to the target low-precision type using the same $S_{fp32}^b$. If the last block contains fewer than k elements, treat the missing values as 0 and process the block as a complete one.
          - Find the maximum absolute value in the block:

            $$
            Amax(D_{fp32}^b)=max(\{|d_{i}|\}_{i=1}^{k})
            $$

          - Map FP32 to the representable range of the target data type, where when dst_max_value=0, $Amax(DType)$ is the maximum value that the target precision can represent; when dst_max_value!=0, $Amax(DType)$ is the value passed in for dst_max_value.

            $$
            S_{fp32}^b = \frac{Amax(D_{fp32}^b)}{Amax(DType)}
            $$

          - Convert the block scale factor $S_{fp32}^b$ to the representable scale value $S_{ue8m0}^b$ in FP4_E2M1 format.
          - Extract the unbiased exponent $E_{int}^b$ and mantissa $M_{fixp}^b$ from the block floating-point scale factor $S_{fp32}^b$.
          - To ensure no overflow during quantization, round up the exponent and keep it within the representable range of FP4_E2M1:

            $$
            E_{int}^b = \begin{cases} E_{int}^b + 1, & \text{如果} S_{fp32}^b \text{为正规数，且} E_{int}^b < 254 \text{且} M_{fixp}^b > 0 \\ E_{int}^b, & \text{否则} \end{cases}
            $$

          - Compute the block scale factor: $S_{ue8m0}^b=2^{E_{int}^b}$
          - Compute the block conversion factor: $R_{fp32}^b=\frac{1}{fp32(S_{ue8m0}^b)}$
          - The final step applied for quantization: for each element in a block, $d^i = DType(d_{fp32}^i \cdot R_{fp32}^b)$. The final quantization output is $\left(S^b, [d^i]_{i=1}^k\right)$, where $S^b$ denotes the scale factor of the block, that is, $S_{ue8m0}^b$, and $[d^i]_{i=1}^k$ denotes the quantized data in the block.
          - The quantized $P_{i}$ values form the output yOut according to the positions of the corresponding $V_{i}$, and mxscale values form the output mxscaleOut according to the corresponding groups along the axis dimension.

    <!-- end id8 -->

## Prototype

Each operator is divided into [two-phase APIs](../../../docs/en/context/two_phase_api.md): you must first call the `aclnnRotateQuantV2GetWorkspaceSize` API to obtain the input parameters and compute the required workspace size according to the process, then call the `aclnnRotateQuantV2` API to execute the computation.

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
      <th>Usage</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>x(aclTensor*)</td>
      <td>Input</td>
      <td>The input tensor to be rotation-quantized</td>
      <td>Empty tensors are supported.</td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rotation(aclTensor*)</td>
      <td>Input</td>
      <td>The rotation matrix</td>
      <td>Empty tensors are supported.</td>
      <td>BFLOAT16, FLOAT16</td>
      <td>ND</td>
      <td>2 or 3 or 4</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alpha(aclTensor*)</td>
      <td>Input</td>
      <td>The scale factor for the range to be limited by clamp</td>
      <td>Optional parameter. The shape is (1,), the data type is BFLOAT16, and the valid value range is (0.0, 1.0). No clamp processing is performed when the value is outside the valid range.</td>
      <td>BFLOAT16</td>
      <td>ND</td>
      <td>1</td>
      <td>-</td>
    </tr>
    <tr>
      <td>group_list(aclTensor*)</td>
      <td>Optional input</td>
      <td>Represents the quantization group size distribution of the input `x`.</td>
      <td>Empty tensors are not supported.</td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>group_list_type(int64_t)</td>
      <td>Input</td>
      <td>Represents the grouping method of the group_list input.</td>
      <td>Supports the values 0 and 1 when group_list is not nullptr.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis(int64_t)</td>
      <td>Input</td>
      <td>The axis on which quantization occurs (the reduce axis)</td>
      <td>Currently only -1 or the positive index of the last dimension is supported.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode(char*)</td>
      <td>Input</td>
      <td>The data conversion mode</td>
      <td>Supports "rint", "round", and "floor". When a null pointer is passed, the "rint" mode is used.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg(int64_t)</td>
      <td>Input</td>
      <td>The computation algorithm of scale</td>
      <td>Supports the values 0, 1, and 2.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax(double)</td>
      <td>Input</td>
      <td>The maximum value of the quantization target type</td>
      <td>Supports 0.0 or a value within the range [6.0, 12.0] (indicating that Amax is the passed value).</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>trans(bool)</td>
      <td>Input</td>
      <td>Whether the output y is transposed</td>
      <td>Currently only false is supported.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut(aclTensor*)</td>
      <td>Output</td>
      <td>The quantized output tensor</td>
      <td>The output Tensor must be pre-allocated. The data type of yOut is the quantization output type (y_dtype). For a torch single-operator call, it is passed through a parameter; for an aclnn call, you do not need to pass the y_dtype parameter separately, and you can obtain the dtype through yOut.</td>
      <td>FLOAT4_E2M1, FLOAT8_E4M3FN, FLOAT8_E5M2, INT8, INT32</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleOut(aclTensor*)</td>
      <td>Output</td>
      <td>The scale factor computed by dynamic quantization</td>
      <td>The output Tensor must be pre-allocated.</td>
      <td>FLOAT8_E8M0, FLOAT</td>
      <td>ND</td>
      <td>1-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize(uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side</td>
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

- **Return Value**

  Returns the aclnnStatus status code. For details, see [aclnn return codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input validation. An error is reported in the following scenarios:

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
      <td>The workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained from the first-phase API aclnnRotateQuantV2GetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The Stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  Returns the aclnnStatus status code. For details, see [aclnn return codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

<!-- npu="950" id9 -->
- <term>Ascend 950PR&950DT products</term>:
  - group_list supports passing nullptr.
  - When group_list is not nullptr:
    - group_listType must take a value from [0, 1].
    - The shape of group_list is (E,), where E represents the number of groups, and E must be greater than or equal to 1 and less than or equal to 1024.
    - The values of group_list must satisfy the following conditions; otherwise, the output cannot be guaranteed to be as expected:
      - When group_list_type is 0, group_list must be a non-negative monotonically non-decreasing sequence, which represents the cumsum result (cumulative sum) of each group size after grouping, and the last value must be less than or equal to the first dimension of x.
      - When group_list_type is 1, group_list must be a non-negative sequence, which represents each group size after grouping, and the sum of the values must be less than or equal to the first dimension of x.
    - Empty rotation tensors are not supported.
  - When group_list is passed as nullptr, the shape of x is (*, N) with a dimension range of [1, 7]; the shape of rotation is (K, K) or (N/K, K, K) with a dimension range of [2, 3], K current version only supports the values 32, 64, 128, and 256.
  - When group_list is not nullptr, the shape of x is (M, N) and the dimension is limited to 2D; the shape of rotation is (E, K, K) or (E, N/K, K, K) with a dimension range of [3, 4], K current version only supports the values 32, 64, 128, and 256.
  - The length (N) of the last dimension of x must be an integer multiple of K.
  - The output type of yOut is FLOAT4_E2M1, FLOAT8_E4M3FN, or FLOAT8_E5M2, and its shape is the same as x.
  - The data types of x and rotation must be the same, and both must be BFLOAT16 or FLOAT16.
  - The lengths of the last two dimensions of rotation must be the same.
  - The shape of scaleOut must be (*, CeilDiv(N,64), 2), the number of dimensions of the shape supports 2-8, and the data type is FLOAT8_E8M0.
  - The data type of yOut must be in [FLOAT4_E2M1,FLOAT8_E4M3FN,FLOAT8_E5M2], and the shape of yOut must be consistent with the shape of x.
  - alpha is an optional input. When it is not a null pointer, the shape is (1,), the data type is BFLOAT16, and the valid value range is (0.0, 1.0). No clamp processing is performed when a null pointer is passed or the value is outside the valid range.
  - Currently, axis only supports -1 or D-1, where D is the number of dimensions of the shape of x.
  - roundMode supports "rint", "round", and "floor". When a null pointer is passed, the "rint" mode is used. When the data type of yOut is FLOAT8_E4M3FN or FLOAT8_E5M2, roundMode supports only "rint".
  - scaleAlg supports the values 0, 1, and 2. When the data type of yOut is FLOAT8_E4M3FN or FLOAT8_E5M2, only 0 and 1 are supported; when the data type of yOut is FLOAT4_E2M1, only 0 and 2 are supported.
  - dstTypeMax: when scaleAlg=2, dstTypeMax must be within the range [6.0, 12.0]; in other scenarios, only 0.0 is supported.
  - Currently, trans only supports false.
<!-- end id9 -->
<!-- npu="A3,910b" id10 -->
- <term>Atlas A3 products</term>, <term>Atlas A2 products</term>:
  - group_list supports only passing nullptr.
  - The shape of x is (M, N), and the shape of rotation is (K, K).
  - The shape of rotation must be a square matrix (K, K).
  - The length (N) of the second dimension of x must be an integer multiple of K, and N must be divisible by 8.
  - When the output type of yOut is int8, the shape of y must be the same as x (M, N).
  - When the output type of yOut is int32, the shape of y must be (M, N//8).
  - The data types of x and rotation must be the same.
  - The shape of scaleOut must be (M), and the data type is FLOAT.
  - alpha is an optional input, and the current version supports only passing a null pointer.
  - Currently, axis only supports -1 or 1.
  <!-- npu="A3,910b" id11 -->
  - The roundMode of <term>Atlas A3 products</term> and <term>Atlas A2 products</term> currently supports only rint.
  <!-- end id11 -->
  - Currently, scaleAlg only supports 0.
  - Currently, dstTypeMax only supports 0.0.
  - Currently, trans only supports false.
  - The range of N is [128, 16000].
  - The range of K is [16, 1024].
  - The shape of scaleOut supports only 1D.

<!-- end id10 -->
- Deterministic computation:
  - aclnnRotateQuantV2 is implemented deterministically by default.

## Examples

The sample code is as follows and is for reference only. For details about the compilation and execution process, see [Compile and run the sample](../../../docs/en/context/compile_and_run_sample.md).

This sample uses the V2 API to perform ordinary RotateQuant: group_list is passed as nullptr, and group_list_type is set to 0. Select the supported output data type and scale layout according to the running device, and do not enable grouped quantization.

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

    // stride is computed by logical elements; the number of Device storage bytes is explicitly provided by the caller according to dtype.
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

        // uint16_t stores the FP16 raw bits: 0x3800=0.5, 0x3c00=1.0. Use a 2D identity rotation matrix.
        std::vector<uint16_t> xHost(M * N, 0x3800);
        std::vector<uint16_t> rotHost(K * K, 0);
        for (int64_t j = 0; j < K; ++j) {
            rotHost[j * K + j] = 0x3c00;
        }

        // Both INT8 and FP8 use one byte per element; the FP8 branch only prints the raw code.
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

        // V2 is compatible with the ordinary mode: all platforms pass an empty group list, and group_list_type explicitly uses the default semantic value 0.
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
            // The raw codes of FP8/E8M0 cannot be directly interpreted as the integer values of the quantization result.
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
