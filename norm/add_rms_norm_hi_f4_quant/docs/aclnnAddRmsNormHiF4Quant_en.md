# aclnnAddRmsNormHiF4Quant

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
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

- API function: The RmsNorm operator is a normalization operation commonly used in large models. Compared with the LayerNorm operator, it removes the mean subtraction. HiFloat4 (HiF4) quantization uses a three-level hierarchical scaling architecture (Block=64 + Sub-block=8 + Micro-block=4) to perform 4-bit floating-point dynamic quantization on the input data. The AddRmsNormHiF4Quant operator fuses the Add operator before RmsNorm, the RmsNorm normalization output, and HiF4 quantization to reduce data move-in and move-out. The RmsNorm output is grouped into blocks of 64 elements along the trailing axis, the three-level scaling factors Ea/Eb/Ec are calculated for each block, and the normalized data is quantized into HiFloat4 elements in S1P2 format.
- Calculation formula:

  $$
  x=x_{1}+x_{2}
  $$

  $$
  y = \operatorname{RmsNorm}(x)=\frac{x}{\operatorname{Rms}(\mathbf{x})}\cdot gamma+beta, \quad \text { where } \operatorname{Rms}(\mathbf{x})=\sqrt{\frac{1}{n} \sum_{i=1}^n x_i^2+epsilon}
  $$

  Where $n$ is the number of elements on the normalization axis (trailing axis), and $x_i$ is the $i$th element of $x$ on the normalization axis.

  The RmsNorm output y is grouped into blocks of 64 elements along the trailing axis. The 64 elements in each block are denoted as $V_{64}$, and HiF4 three-level hierarchical scaling quantization is performed. The Eb/Ec comparison thresholds are selected by `scaleAlg`:

  | scaleAlg | Strategy | thd_Eb | thd_Ec |
  | :---: | :--- | :---: | :---: |
  | 0 | mse_first | 4 | 2 |
  | 1 | unbiased | 3.75 | 1.875 |

  1. Obtain the maximum absolute value of every 4 elements:
     $$
     V_{max16}[k] = \max_{j=0}^{3}|V_{64}[4k+j]|, \quad k = 0,1,\ldots,15
     $$

  2. Obtain the maximum absolute value of every 8 elements:
     $$
     V_{max8}[m] = \max(V_{max16}[2m],\;V_{max16}[2m+1]), \quad m = 0,1,\ldots,7
     $$

  3. Calculate the block scale (Ea, E6M2 format, shared by 64 elements):
     $$
     SF = \max_{m=0}^{7}(V_{max8}[m]) \times \frac{1}{7}, \quad Ea = \text{Cast}_{e6m2}(SF)
     $$

  4. Calculate the sub-block scale (Eb, E1M0 format, shared by 8 elements):
     $$
     Eb[m] = \begin{cases}1, & V_{max8}[m] / Ea \geq thd_{Eb} \\ 0, & \text{otherwise}\end{cases}, \quad m = 0,1,\ldots,7
     $$

  5. Calculate the micro-block scale (Ec, E1M0 format, shared by 4 elements):
     $$
     Ec[k] = \begin{cases}1, & V_{max16}[k] \times 2^{-Eb[\lfloor k/2 \rfloor]} / Ea \geq thd_{Ec} \\ 0, & \text{otherwise}\end{cases}, \quad k = 0,1,\ldots,15
     $$

  6. Quantization output ($V_i$ denotes each element in $V_{64}$):
     $$
     yOut_i = \text{SatCast}_{s1p2}(V_i \times 2^{-Ec} \times 2^{-Eb} / Ea), \quad \text{overflow saturation}
     $$

  Output scale assembly: the scale of each block is of the HIFLOAT4_SCALE type and is encoded by combining Ea (E6M2), Eb (8-bit packed), and Ec (16-bit packed), totaling 4 bytes.

  Three-level scaling factor formats:

  | Scaling Factor | Format | Bit Width | Sharing Granularity |
  | :---: | :---: | :---: | :---: |
  | Ea (Block Scale) | E6M2 | 8-bit | Shared by 64 elements |
  | Eb (Sub-block Scale) | E1M0 | 1-bit | Shared by 8 elements |
  | Ec (Micro-block Scale) | E1M0 | 1-bit | Shared by 4 elements |

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the `aclnnAddRmsNormHiF4QuantGetWorkspaceSize` API to obtain the workspace size required for the calculation and then call the `aclnnAddRmsNormHiF4Quant` API to perform the calculation.

```Cpp
aclnnStatus aclnnAddRmsNormHiF4QuantGetWorkspaceSize(
  const aclTensor *x1,
  const aclTensor *x2,
  const aclTensor *gamma,
  const aclTensor *beta,
  double           epsilon,
  bool             outputRstd,
  int64_t          scaleAlg,
  aclTensor       *yOut,
  aclTensor       *xOut,
  aclTensor       *scaleOut,
  aclTensor       *rstdOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnAddRmsNormHiF4Quant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnAddRmsNormHiF4QuantGetWorkspaceSize

- **Parameter Description**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 271px">
    <col style="width: 330px">
    <col style="width: 223px">
    <col style="width: 101px">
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
      <td>x1 (aclTensor*)</td>
      <td>Input</td>
      <td>Source data tensor in the normalization process, corresponding to x1 in the formula.</td>
      <td><ul><li>An empty tensor is supported.</li><li>For details about the constraints, see the constraint description.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>x2 (aclTensor*)</td>
      <td>Input</td>
      <td>Source data tensor in the normalization process, corresponding to x2 in the formula.</td>
      <td><ul><li>An empty tensor is supported.</li><li>The shape and data type must be the same as those of x1.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>gamma (aclTensor*)</td>
      <td>Input</td>
      <td>Weight tensor in the normalization process, corresponding to gamma in the formula.</td>
      <td><ul><li>An empty tensor is supported.</li><li>The shape must be one-dimensional and match the last dimension of x1.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>beta (aclTensor*)</td>
      <td>Input</td>
      <td>Bias term in the normalization process, corresponding to beta in the formula.</td>
      <td><ul><li>An empty tensor is supported.</li><li>This parameter is optional, and a null pointer can be passed in.</li><li>If it is provided, the shape and data type must be the same as those of gamma.</li></ul></td>
      <td>FLOAT16, BFLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>√</td>
    </tr>
    <tr>
      <td>epsilon (double)</td>
      <td>Input</td>
      <td>Value added to the denominator to ensure numerical stability, corresponding to epsilon in the formula.</td>
      <td><ul><li>The value must be a finite positive number in float32 precision. A small positive number such as 1e-6 is recommended.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>outputRstd (bool)</td>
      <td>Input</td>
      <td>Specifies whether to output a valid rstdOut.</td>
      <td><ul><li>True and False are supported.</li><li>When outputRstd is False, rstdOut is an invalid output and a null pointer can be passed in.</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>scaleAlg (int64_t)</td>
      <td>Input</td>
      <td>Selection of the comparison thresholds for the HiF4 Eb/Ec scaling factors.</td>
      <td><ul><li>Only 0 and 1 are supported.</li><li>0=mse_first (biased, recommended for PTQ inference scenarios); 1=unbiased (unbiased, recommended for training scenarios).</li></ul></td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut (aclTensor*)</td>
      <td>Output</td>
      <td>Normalized and HiF4-quantized result, which is output in S1P2 quantization format.</td>
      <td><ul><li>An empty tensor is supported.</li><li>The shape must be the same as that of the input x1.</li></ul></td>
      <td>HIFLOAT4</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>xOut (aclTensor*)</td>
      <td>Output</td>
      <td>Sum of x1 and x2, corresponding to x in the formula.</td>
      <td><ul><li>An empty tensor is supported.</li><li>The shape and data type must be the same as those of the input x1.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>scaleOut (aclTensor*)</td>
      <td>Output</td>
      <td>Packed output of the three-level scaling factors corresponding to each group (4 bytes per block: Ea + Eb + Ec packed).</td>
      <td><ul><li>An empty tensor is supported.</li><li>The shape is the shape of x1 with the trailing axis replaced by ceil(x1 trailing axis/64) and a dimension of 1 appended, that is, the rank is 1 greater than that of x1.</li><li>For the calculation process, see the constraint description.</li></ul></td>
      <td>HIFLOAT4_SCALE</td>
      <td>ND</td>
      <td>2-8</td>
      <td>√</td>
    </tr>
    <tr>
      <td>rstdOut (aclTensor*)</td>
      <td>Output</td>
      <td>Reciprocal of the standard deviation after normalization, corresponding to the reciprocal of Rms(x) in the formula.</td>
      <td><ul><li>An empty tensor is supported.</li><li>When outputRstd is True, the shape is the same as the leading dimensions of the shape of the input x1. The leading dimensions are the dimensions of x1 minus the dimension of gamma, indicating the dimensions that do not need to be normalized, and the last dimension is 1.</li><li>When outputRstd is False, rstdOut is an invalid output and a null pointer can be passed in.</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1-7</td>
      <td>√</td>
    </tr>
    <tr>
      <td>workspaceSize (uint64_t*)</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor (aclOpExecutor**)</td>
      <td>Output</td>
      <td>Returns the operator executor, which includes the operator calculation process.</td>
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

  The first-phase API validates input parameters and reports an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1170px"><colgroup>
  <col style="width: 268px">
  <col style="width: 140px">
  <col style="width: 762px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Code Value</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">ACLNN_ERR_PARAM_NULLPTR</td>
      <td rowspan="2">161001</td>
      <td>x1, x2, gamma, yOut, xOut, and scaleOut that are passed in are null pointers.</td>
    </tr>
    <tr>
      <td>rstdOut that is passed in is a null pointer when outputRstd is True.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>scaleAlg is neither 0 nor 1.</td>
    </tr>
    <tr>
      <td>epsilon is not a finite positive number in float32 precision.</td>
    </tr>
    <tr>
      <td>The data type of the inputs x1, x2, gamma, and beta (if any) or the outputs yOut, xOut, and scaleOut is not within the supported range, or the data type of x2 differs from that of x1, the data type of beta differs from that of gamma, or the data type of xOut differs from that of x1.</td>
    </tr>
    <tr>
      <td>The number of dimensions of the input x1 is not in the range 1-7, or the shape of the input x2 is inconsistent with that of x1.</td>
    </tr>
    <tr>
      <td>The number of dimensions of gamma or beta (if any) is not 1, or the axis length is not equal to the size of the trailing axis of x1.</td>
    </tr>
    <tr>
      <td>The data type of rstdOut is not FLOAT32 when outputRstd is True.</td>
    </tr>
  </tbody></table>

## aclnnAddRmsNormHiF4Quant

- **Parameter Description**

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
      <td>Address of the workspace memory allocated on the Device.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Size of the workspace allocated on the Device, which is obtained by calling the first-phase API aclnnAddRmsNormHiF4QuantGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Operator executor, which includes the operator calculation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- **Data Format Description**

  The ND format is recommended for all input and output tensors. Tensors in other data formats are converted into the ND format by the framework by default.

- **Data Types Supported by Each Product**

  <!-- npu="960" id8 -->
  - <term>Ascend 960DT products</term>:
    - `x1`, `x2`, and `xOut` are FLOAT16; `gamma` and `beta` (if provided) are both FLOAT16 or both FLOAT32; `yOut` is HIFLOAT4; `scaleOut` is HIFLOAT4_SCALE; and `rstdOut` is FLOAT32.
    - `x1`, `x2`, and `xOut` are BFLOAT16; `gamma` and `beta` (if provided) are both BFLOAT16 or both FLOAT32; `yOut` is HIFLOAT4; `scaleOut` is HIFLOAT4_SCALE; and `rstdOut` is FLOAT32.
  <!-- end id8 -->

- The shape constraints on scaleOut are as follows:
  - rank(scaleOut) = rank(x1) + 1.
  - scaleOut.shape[-2] = ceil(x1.shape[-1] / 64).
  - scaleOut.shape[-1] = 1.
  - The other dimensions are the same as those of the input x1.

- The shape constraints on x1 are as follows:
  - The value of the trailing axis of x1 must be a multiple of 64.
  - The number of dimensions of x1 ranges from 1 to 7.

- Empty tensor behavior:
  - If only the trailing axis of x1 has length 0 and outputRstd is True, the output elements of rstdOut are NaN.

- Deterministic computation:
  - aclnnAddRmsNormHiF4Quant defaults to a deterministic implementation.

## Example

The sample code is as follows, for reference only. For the compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <cstdint>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm_hi_f4_quant.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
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
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d, msg: %s\n", ret, aclGetRecentErrMsg());
              return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // x1/x2: shape [2, 128], FP16
    // y_out: shape [2, 128], HIFLOAT4 (4bit packed, actual bytes = elements / 2)
    // x_out: shape [2, 128], FP16
    // scale_out: shape [2, 2, 1], HIFLOAT4_SCALE (4 bytes packed per block)
    // rstd_out: shape [2, 1], FLOAT32
    std::vector<int64_t> x1Shape = {2, 128};
    std::vector<int64_t> x2Shape = {2, 128};
    std::vector<int64_t> gammaShape = {128};
    std::vector<int64_t> yOutShape = {2, 128};
    std::vector<int64_t> xOutShape = {2, 128};
    std::vector<int64_t> scaleOutShape = {2, 2, 1};
    std::vector<int64_t> rstdOutShape = {2, 1};

    int64_t xTotal = GetShapeSize(x1Shape);
    int64_t gammaTotal = GetShapeSize(gammaShape);

    // Host data
    std::vector<aclFloat16> x1HostData(xTotal);
    std::vector<aclFloat16> x2HostData(xTotal);
    std::vector<aclFloat16> gammaHostData(gammaTotal);
    const aclFloat16 oneFp16 = aclFloatToFloat16(1.0f);
    for (int64_t i = 0; i < xTotal; i++) {
        x1HostData[i] = oneFp16;
        x2HostData[i] = oneFp16;
    }
    for (int64_t i = 0; i < gammaTotal; i++) {
        gammaHostData[i] = oneFp16;
    }

    // y: HIFLOAT4, 4bit packed, bytes = elementCount / 2
    int64_t yElementNum = GetShapeSize(yOutShape);
    size_t yBytes = yElementNum / 2;
    std::vector<uint8_t> yOutHostData(yBytes, 0);

    // xOut: FP16
    size_t xOutBytes = GetShapeSize(xOutShape) * sizeof(aclFloat16);
    std::vector<aclFloat16> xOutHostData(GetShapeSize(xOutShape));

    // scale: HIFLOAT4_SCALE, 4 bytes packed per block
    int64_t scaleTotal = GetShapeSize(scaleOutShape);
    size_t scaleBytes = scaleTotal * sizeof(uint32_t);
    std::vector<uint32_t> scaleOutHostData(scaleTotal, 0);

    // rstd: FLOAT32
    int64_t rstdTotal = GetShapeSize(rstdOutShape);
    size_t rstdBytes = rstdTotal * sizeof(float);
    std::vector<float> rstdOutHostData(rstdTotal, 0.0f);

    // Device memory and tensors
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* gammaDeviceAddr = nullptr;
    void* yOutDeviceAddr = nullptr;
    void* xOutDeviceAddr = nullptr;
    void* scaleOutDeviceAddr = nullptr;
    void* rstdOutDeviceAddr = nullptr;

    size_t xBytes = xTotal * sizeof(aclFloat16);
    size_t gammaBytes = gammaTotal * sizeof(aclFloat16);

    ret = aclrtMalloc(&x1DeviceAddr, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc x1 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(x1DeviceAddr, xBytes, x1HostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy x1 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&x2DeviceAddr, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc x2 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(x2DeviceAddr, xBytes, x2HostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy x2 failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&gammaDeviceAddr, gammaBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc gamma failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(gammaDeviceAddr, gammaBytes, gammaHostData.data(), gammaBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy gamma failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&yOutDeviceAddr, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc yOut failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(yOutDeviceAddr, yBytes, yOutHostData.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy yOut failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&xOutDeviceAddr, xOutBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc xOut failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(xOutDeviceAddr, xOutBytes, xOutHostData.data(), xOutBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy xOut failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&scaleOutDeviceAddr, scaleBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc scaleOut failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(scaleOutDeviceAddr, scaleBytes, scaleOutHostData.data(), scaleBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy scaleOut failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMalloc(&rstdOutDeviceAddr, rstdBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc rstdOut failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(rstdOutDeviceAddr, rstdBytes, rstdOutHostData.data(), rstdBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy rstdOut failed. ERROR: %d\n", ret); return ret);

    // Create aclTensor
    std::vector<int64_t> xStrides = {128, 1};
    std::vector<int64_t> gammaStrides = {1};
    std::vector<int64_t> yStrides = {128, 1};
    std::vector<int64_t> scaleStrides = {2, 1, 1};
    std::vector<int64_t> rstdStrides = {1, 1};

    aclTensor* x1 = aclCreateTensor(x1Shape.data(), x1Shape.size(), aclDataType::ACL_FLOAT16, xStrides.data(), 0,
                                    aclFormat::ACL_FORMAT_ND, x1Shape.data(), x1Shape.size(), x1DeviceAddr);
    CHECK_RET(x1 != nullptr, LOG_PRINT("aclCreateTensor x1 failed.\n"); return 1);

    aclTensor* x2 = aclCreateTensor(x2Shape.data(), x2Shape.size(), aclDataType::ACL_FLOAT16, xStrides.data(), 0,
                                    aclFormat::ACL_FORMAT_ND, x2Shape.data(), x2Shape.size(), x2DeviceAddr);
    CHECK_RET(x2 != nullptr, LOG_PRINT("aclCreateTensor x2 failed.\n"); return 1);

    aclTensor* gamma = aclCreateTensor(gammaShape.data(), gammaShape.size(), aclDataType::ACL_FLOAT16,
                                       gammaStrides.data(), 0, aclFormat::ACL_FORMAT_ND, gammaShape.data(),
                                       gammaShape.size(), gammaDeviceAddr);
    CHECK_RET(gamma != nullptr, LOG_PRINT("aclCreateTensor gamma failed.\n"); return 1);

    aclTensor* yOut = aclCreateTensor(yOutShape.data(), yOutShape.size(), aclDataType::ACL_HIFLOAT4, yStrides.data(), 0,
                                      aclFormat::ACL_FORMAT_ND, yOutShape.data(), yOutShape.size(), yOutDeviceAddr);
    CHECK_RET(yOut != nullptr, LOG_PRINT("aclCreateTensor yOut failed.\n"); return 1);

    aclTensor* xOut = aclCreateTensor(xOutShape.data(), xOutShape.size(), aclDataType::ACL_FLOAT16, xStrides.data(), 0,
                                      aclFormat::ACL_FORMAT_ND, xOutShape.data(), xOutShape.size(), xOutDeviceAddr);
    CHECK_RET(xOut != nullptr, LOG_PRINT("aclCreateTensor xOut failed.\n"); return 1);

    aclTensor* scaleOut = aclCreateTensor(scaleOutShape.data(), scaleOutShape.size(), aclDataType::ACL_HIFLOAT4_SCALE,
                                          scaleStrides.data(), 0, aclFormat::ACL_FORMAT_ND, scaleOutShape.data(),
                                          scaleOutShape.size(), scaleOutDeviceAddr);
    CHECK_RET(scaleOut != nullptr, LOG_PRINT("aclCreateTensor scaleOut failed.\n"); return 1);

    aclTensor* rstdOut = aclCreateTensor(rstdOutShape.data(), rstdOutShape.size(), aclDataType::ACL_FLOAT,
                                         rstdStrides.data(), 0, aclFormat::ACL_FORMAT_ND, rstdOutShape.data(),
                                         rstdOutShape.size(), rstdOutDeviceAddr);
    CHECK_RET(rstdOut != nullptr, LOG_PRINT("aclCreateTensor rstdOut failed.\n"); return 1);

    double epsilon = 1e-6;
    bool outputRstd = true;
    int64_t scaleAlg = 0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnAddRmsNormHiF4QuantGetWorkspaceSize(x1, x2, gamma, nullptr, epsilon, outputRstd, scaleAlg, yOut, xOut,
                                                   scaleOut, rstdOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddRmsNormHiF4QuantGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnAddRmsNormHiF4Quant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnAddRmsNormHiF4Quant failed. ERROR: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // Copy results
    std::vector<uint8_t> yResultData(yBytes, 0);
    ret = aclrtMemcpy(yResultData.data(), yBytes, yOutDeviceAddr, yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy yOut failed. ERROR: %d\n", ret); return ret);

    std::vector<aclFloat16> xOutResultData(GetShapeSize(xOutShape));
    ret = aclrtMemcpy(xOutResultData.data(), xOutBytes, xOutDeviceAddr, xOutBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy xOut failed. ERROR: %d\n", ret); return ret);

    std::vector<uint32_t> scaleResultData(scaleTotal, 0);
    ret = aclrtMemcpy(scaleResultData.data(), scaleBytes, scaleOutDeviceAddr, scaleBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy scaleOut failed. ERROR: %d\n", ret); return ret);

    std::vector<float> rstdResultData(rstdTotal, 0.0f);
    ret = aclrtMemcpy(rstdResultData.data(), rstdBytes, rstdOutDeviceAddr, rstdBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy rstdOut failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("---- y result (HIFLOAT4 packed as uint8) ----\n");
    for (int64_t i = 0; i < std::min(static_cast<int64_t>(yBytes), int64_t(16)); i++) {
        LOG_PRINT("y[%ld] = 0x%02x\n", i, yResultData[i]);
    }
    LOG_PRINT("---- xOut result (FP16) ----\n");
    for (int64_t i = 0; i < std::min(static_cast<int64_t>(GetShapeSize(xOutShape)), int64_t(16)); i++) {
        LOG_PRINT("xOut[%ld] = 0x%04x\n", i, static_cast<uint16_t>(xOutResultData[i]));
    }
    LOG_PRINT("---- scale result (HIFLOAT4_SCALE, packed uint32) ----\n");
    for (int64_t i = 0; i < scaleTotal; i++) {
        LOG_PRINT("scale[%ld] = 0x%08x\n", i, scaleResultData[i]);
    }
    LOG_PRINT("---- rstd result (FLOAT32) ----\n");
    for (int64_t i = 0; i < rstdTotal; i++) {
        LOG_PRINT("rstd[%ld] = %f\n", i, rstdResultData[i]);
    }

    // Cleanup
    aclDestroyTensor(x1);
    aclDestroyTensor(x2);
    aclDestroyTensor(gamma);
    aclDestroyTensor(yOut);
    aclDestroyTensor(xOut);
    aclDestroyTensor(scaleOut);
    aclDestroyTensor(rstdOut);

    aclrtFree(x1DeviceAddr);
    aclrtFree(x2DeviceAddr);
    aclrtFree(gammaDeviceAddr);
    aclrtFree(yOutDeviceAddr);
    aclrtFree(xOutDeviceAddr);
    aclrtFree(scaleOutDeviceAddr);
    aclrtFree(rstdOutDeviceAddr);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }

    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();

    return 0;
}
```
