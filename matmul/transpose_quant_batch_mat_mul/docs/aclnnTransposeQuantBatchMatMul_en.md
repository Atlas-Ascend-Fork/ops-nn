# aclnnTransposeQuantBatchMatMul

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:20:57.205Z pushedAt=2026-11-25T07:56:35.509Z nl=2 -->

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

## Function

- API function: completes the quantized matrix multiplication of tensor x1 and tensor x2, and supports K-C, MX, and T-C [quantization modes](../../../docs/en/context/quant_mode_introduction.md). Only three-dimensional tensors are supported. The tensors support transposition, and the transpose sequence changes based on the passed-in array. permX1 represents the transpose sequence of tensor x1, and permX2 represents the transpose sequence of tensor x2. The dimension with a sequence value of 0 is the batch dimension, and the other two dimensions perform matrix multiplication.

- Example:
  Assume that the shape of x1 is (M, B, K), the shape of x2 is (B, K, N), x1Scale and x2Scale are not None, and batchSplitFactor equals 1. The shape of the computed output out is (M, B, N).

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the "aclnnTransposeQuantBatchMatMulGetWorkspaceSize" API to obtain the input parameters and compute the required workspace size based on the process, then call the "aclnnTransposeQuantBatchMatMul" API to execute the computation.

```cpp
aclnnStatus aclnnTransposeQuantBatchMatMulGetWorkspaceSize(
    const aclTensor   *x1,
    const aclTensor   *x2,
    const aclTensor   *bias,
    const aclTensor   *x1Scale,
    const aclTensor   *x2Scale,
    int32_t            dtype,
    int64_t            groupSize,
    const aclIntArray *permX1,
    const aclIntArray *permX2,
    const aclIntArray *permY,
    int32_t            batchSplitFactor,
    aclTensor         *out,
    uint64_t          *workspaceSize,
    aclOpExecutor    **executor)
```

```cpp
aclnnStatus aclnnTransposeQuantBatchMatMul(
    void               *workspace,
    uint64_t            workspaceSize,
    aclOpExecutor      *executor,
    const aclrtStream   stream)
```

## aclnnTransposeQuantBatchMatMulGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed;width: 1545px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 350px">
    <col style="width: 210px">
    <col style="width: 120px">
    <col style="width: 130px">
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
        <td>x1 (aclTensor*)</td>
        <td>Input</td>
        <td>Represents the first matrix of the matrix multiplication.</td>
        <td>
          <ul>
            <li>The data type must satisfy the data type deduction rules with x2 (see <a href="../../../docs/en/context/deduction_relationship.md">Deduction Relationship</a> and <a href="#constraints">Constraints</a>).</li>
            <li>The data type currently supports FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, HIFLOAT8, and INT8.</li>
          </ul>
        </td>
        <td>FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, HIFLOAT8, INT8</td>
        <td>ND</td>
        <td>3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x2 (aclTensor*)</td>
        <td>Input</td>
        <td>Represents the second matrix of the matrix multiplication.</td>
        <td>
        <ul>
            <li>The data type must satisfy the data type deduction rules with x1 (see <a href="../../../docs/en/context/deduction_relationship.md">Deduction Relationship</a> and <a href="#constraints">Constraints</a>).</li>
            <li>The k dimension of x2 must be equal to the k dimension size of x1.</li>
            <li>The data type currently supports FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, HIFLOAT8, and INT8.</li>
        </ul>
        </td>
        <td>FLOAT8_E5M2, FLOAT8_E4M3FN, FLOAT4_E2M1, HIFLOAT8, INT8</td>
        <td>ND</td>
        <td>3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>bias (aclTensor*)</td>
        <td>Input</td>
        <td>Represents the bias matrix of the matrix multiplication.</td>
        <td>Reserved parameter. Not supported currently.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
      <td>x1Scale (aclTensor*)</td>
        <td>Input</td>
        <td>Represents the quantization coefficient of the left matrix.</td>
        <td>
        <ul>
          <li>In the K-C quantization scenario, the shape supports one dimension and must be equal to [m].</li>
          <li>In the INT8 W8A8 K-C scenario, the shape is [M, B].</li>
          <li>In the MX quantization scenario, the shape supports four dimensions.</li>
          <li>In the T-C quantization scenario, the shape can be empty. In the non-empty scenario, it supports one dimension and must be equal to [1].</li>
        </ul>
        </td>
        <td>FLOAT32, FLOAT8_E8M0, UINT64, INT64</td>
        <td>ND</td>
        <td>1, 2, 4, or empty</td>
        <td>√</td>
      </tr>
      <tr>
      <td>x2Scale (aclTensor*)</td>
        <td>Input</td>
        <td>Represents the quantization coefficient of the right matrix.</td>
        <td>
        <ul>
          <li>In the K-C and T-C quantization scenarios, the shape supports one dimension and must be equal to [n].</li>
          <li>In the INT8 W8A8 K-C scenario, the shape is [B, N].</li>
          <li>In the MX quantization scenario, the shape supports four dimensions.</li>
        </ul>
        </td>
        <td>FLOAT32, FLOAT8_E8M0, UINT64, INT64</td>
        <td>ND</td>
        <td>1, 2, or 4</td>
        <td>√</td>
      </tr>
      <tr>
        <td>dtype (int32_t)</td>
        <td>Input</td>
        <td>Specifies the data type of the output matrix. Supported values: 1, 27, 34.</td>
        <td>
        <ul>
          <li>Value 1 indicates that the output matrix type is FLOAT16.</li>
          <li>Value 27 indicates that the output matrix type is BFLOAT16. INT8 W8A8 only supports this value.</li>
          <li>Value 34 indicates that the output matrix type is HIFLOAT8 (only supported in T-C quantization).</li>
        </ul>
        </td>
        <td>INT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>groupSize (int64_t)</td>
        <td>Input</td>
        <td>Specifies the quantization group size in the m, n, and k directions.</td>
        <td>
        Composed of three values: groupSizeM, groupSizeN, and groupSizeK in the three directions. Each value occupies 16 bits, occupying the lower 48 bits of the int64_t groupSize (the upper 16 bits of groupSize are invalid).
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permX1 (aclIntArray*)</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the first matrix of the matrix multiplication. It is an aclIntArray on the host side.</td>
        <td>Supports [1, 0, 2].</td>
        <td>INT64</td>
        <td>-</td>
        <td>Number of elements: 3</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permX2 (aclIntArray*)</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the second matrix of the matrix multiplication. It is an aclIntArray on the host side.</td>
        <td>
        <ul>
          <li>In the K-C quantization scenario, supports [0, 1, 2].</li>
          <li>In the MX and T-C quantization scenarios, supports [0, 1, 2] or [0, 2, 1].</li>
        </ul>
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>Number of elements: 3</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permY (aclIntArray*)</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the output matrix of the matrix multiplication. It is an aclIntArray on the host side.</td>
        <td>Supports [1, 0, 2].</td>
        <td>INT64</td>
        <td>-</td>
        <td>Number of elements: 3</td>
        <td>-</td>
      </tr>
      <tr>
        <td>batchSplitFactor (int32_t)</td>
        <td>Input</td>
        <td>Specifies the split size of the B dimension in the output matrix of the matrix multiplication. It is an integer on the host side. Currently only supports the value 1.</td>
        <td>Currently only supports the value 1.</td>
        <td>INT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out (aclTensor*)</td>
        <td>Output</td>
        <td>Represents the output matrix of the matrix multiplication, which is out in the formula.</td>
        <td>
        Empty tensors are not supported.
        </td>
        <td>BFLOAT16, FLOAT16, HIFLOAT8</td>
        <td>ND</td>
        <td>3</td>
        <td>√</td>
      </tr>
            <tr>
        <td>workspaceSize</td>
        <td>Output</td>
        <td>Returns the workspace size to be allocated on the Device side.</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td style="white-space: nowrap">executor</td>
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

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input parameter validation and returns an error in the following scenarios:

  <table style="undefined;table-layout: fixed;width: 1030px"><colgroup>
  <col style="width: 250px">
  <col style="width: 130px">
  <col style="width: 650px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Value</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in x1, x2, out, x2Scale, permX1, permX2, and permY are null pointers. In the T-C quantization scenario, x1Scale can be a null pointer. In other quantization scenarios, an error is reported when x1Scale is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="6">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="6">161002</td>
      <td>The data type of x1, x2, x1Scale, x2Scale, or out is not within the supported range.</td>
    </tr>
    <tr>
      <td>The shape of x1, x2, x1Scale, x2Scale, or out does not satisfy the verification conditions.</td>
    </tr>
    <tr>
      <td>The dimension size of x1 or x2 is not equal to 3.</td>
    </tr>
    <tr>
      <td>The number of elements of permX1, permX2, or permY is not equal to 3.</td>
    </tr>
    <tr>
      <td>batchSplitFactor is not within the supported range.</td>
    </tr>
    <tr>
      <td>The value of permX1, permX2, or permY is not within the supported range.</td>
    </tr>
  </tbody>
  </table>

## aclnnTransposeQuantBatchMatMul

- **Parameters:**

  <div style="overflow-x: auto;">
  <table style="undefined;table-layout: fixed; width: 1030px"><colgroup>
  <col style="width: 250px">
  <col style="width: 130px">
  <col style="width: 650px">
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
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnTransposeQuantBatchMatMulGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Specifies the stream for executing the task.</td>
    </tr>
  </tbody>
  </table>
  </div>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation description: aclnnTransposeQuantBatchMatMul defaults to a deterministic implementation.
- If a batch axis of x1 or x2 is produced by expand (the axis has stride 0 and a length greater than 1, that is, single-batch data expanded to multiple batches), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or matrix dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.

<!-- npu="A3,910b" id7 -->
- <term>Atlas A2 products</term> and <term>Atlas A3 products</term>: only supports INT8 W8A8 K-C. x1 and x2 are INT8 ND, x1Scale and x2Scale are FLOAT32, and y is BF16. x1 is [M, B, K], x2 is [B, K, N], x1Scale is [M, B], x2Scale is [B, N], and y is [M, B, N]. permX1 and permY are [1, 0, 2], and permX2 is [0, 1, 2]. K is a multiple of 32, N is a multiple of 16, and batchSplitFactor is 1. On A2, B*K is less than 65536. dtype only supports 27 (BF16). When x2 is FRACTAL_NZ, use [aclnnTransposeQuantBatchMatMulWeightNz](aclnnTransposeQuantBatchMatMulWeightNz.md).
<!-- end id7 -->

<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT products</term>:
  - K-C [Quantization Mode](../../../docs/en/context/quant_mode_introduction.md), K supports only 512, and N supports only 128. x1Scale and x2Scale support only 1 dimension. x1Scale requires a shape of (M,), and x2Scale requires a shape of (N,). groupSize supports only the value 0, and other values do not take effect. The x1/x2 inputs support two data types: FLOAT8_E5M2 and FLOAT8_E4M3FN. x1Scale/x2Scale supports only the FLOAT32 data type.
  - MX [Quantization Mode](../../../docs/en/context/quant_mode_introduction.md), which supports two data types: MXFP8 and MXFP4. K supports only multiples of 64. x1Scale and x2Scale support only 4 dimensions. x1Scale requires a shape of (M, B, K/64, 2). When permX2 is [0, 1, 2], x2Scale requires a shape of (B, K/64, N, 2); when permX2 is [0, 2, 1], x2Scale requires a shape of (B, N, K/64, 2). groupSizeM and groupSizeN in groupSize support only 0 or 1, and groupSizeK supports only 32. The x1/x2 inputs support the FLOAT8_E4M3FN and FLOAT4_E2M1 data types. x1Scale/x2Scale supports only the FLOAT8_E8M0 data type.
  - T-C [Quantization Mode](../../../docs/en/context/quant_mode_introduction.md), which supports only static quantization. x1Scale can be set to empty or (1,). x2Scale requires a shape of (N,). The groupSize configuration does not take effect. When x1Scale is not empty, it supports only the UINT64/INT64 data type. x2Scale must be preprocessed by [trans_quant_param](../../../quant/trans_quant_param_v2/docs/aclnnTransQuantParamV2_en.md) and converted to the UINT64/INT64 data type. x1/x2 support only the HIFLOAT8 data type.
  - K-C [quantization mode](../../../docs/en/context/quant_mode_introduction.md): K only supports 512, and N only supports 128. x1Scale and x2Scale only support 1 dimension, where x1Scale requires a shape of (M,) and x2Scale requires a shape of (N,). groupSize can only be configured as 0, and other values do not take effect. x1/x2 inputs support FLOAT8_E5M2 and FLOAT8_E4M3FN data types, and x1Scale/x2Scale only support the FLOAT32 data type.
  - MX [quantization mode](../../../docs/en/context/quant_mode_introduction.md): MXFP8 and MXFP4 data types are supported. K only supports multiples of 64. x1Scale and x2Scale only support 4 dimensions, where x1Scale requires a shape of (M, B, K/64, 2). When permX2 is [0, 1, 2], x2Scale requires a shape of (B, K/64, N, 2); when permX2 is [0, 2, 1], x2Scale requires a shape of (B, N, K/64, 2). groupSizeM and groupSizeN in groupSize only support 0 or 1, and groupSizeK only supports 32. x1/x2 inputs support FLOAT8_E4M3FN and FLOAT4_E2M1 data types, and x1Scale/x2Scale only support the FLOAT8_E8M0 data type. When MXFP4 is used with permX2 = [0, 1, 2], N must be even (FLOAT4_E2M1 is packed along the N axis with two FP4 values per byte); an odd N is rejected with a parameter error.
  - T-C [quantization mode](../../../docs/en/context/quant_mode_introduction.md): only supports static quantization. x1Scale can be configured as empty or (1,), x2Scale requires a shape of (N,), and the groupSize configuration does not take effect. When x1Scale is non-empty, it only supports the UINT64/INT64 data type. x2Scale must be preprocessed by [trans_quant_param](../../../quant/trans_quant_param_v2/docs/aclnnTransQuantParamV2_en.md) and converted to the UINT64/INT64 data type. x1/x2 only support the HIFLOAT8 data type.
  - Constraints on groupSize:
    - Takes effect only in the MX quantization use case.
    - The passed-in groupSize is internally decomposed into groupSizeM, groupSizeN, and groupSizeK according to the following formula. If one or more of them is 0, groupSizeM, groupSizeN, and groupSizeK are reset based on the input shapes of x1/x2/x1Scale/x2Scale for computation. Principle: If groupSizeM=0, the quantization group value along the M dimension is inferred by the API. The inference formula is groupSizeM = M / scaleM (M must be divisible by scaleM), where M is the same as M in the x1 shape, and scaleM is the same as M in the x1Scale shape.

    $$
    groupSize = groupSizeK | groupSizeN << 16 | groupSizeM << 32
    $$

<!-- end id8 -->

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <iostream>
#include <memory>
#include <vector>
#include <limits>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_transpose_quant_batch_mat_mul.h"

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
    // Boilerplate: resource initialization.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// Conversion function from BF16 to float.
float bf16_to_float(uint16_t bf16)
{
    uint16_t sign = (bf16 >> 15) & 0x1;
    uint16_t exp = (bf16 >> 7) & 0xFF; // 8-bit exponent.
    uint16_t mant = bf16 & 0x7F;

    // Handle special values.
    if (exp == 0) {
        if (mant == 0) {
            return sign ? -0.0f : 0.0f;
        } else {
            // Denormalized BF16 -> float.
            return (sign ? -1.0f : 1.0f) * (float)mant * (1.0f / (1 << 7) / std::ldexp(1.0, 126));
        }
    } else if (exp == 255) {
        // Infinity or NaN.
        if (mant == 0) {
            return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        } else {
            return std::numeric_limits<float>::quiet_NaN();
        }
    } else {
        // Normalized number.
        float f_exp = (float)(exp - 127);      // Offset 127.
        float f_mant = (float)mant / (1 << 7); // 7-bit fraction.
        float f = (sign ? -1.0f : 1.0f) * (1.0f + f_mant) * (1 << (int)f_exp);
        return f;
    }
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call aclrtMalloc to allocate Device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // Call aclrtMemcpy to copy Host-side data to the Device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create an aclTensor.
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

int AclnnTransposeQuantBatchMatmulTest(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    // check: process as needed.
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct the input and output. Custom construction is required based on the API.
    int32_t M = 32;
    int32_t K = 512;
    int32_t N = 128;
    int32_t Batch = 16;
    std::vector<int64_t> x1Shape = {M, Batch, K};
    std::vector<int64_t> x2Shape = {Batch, K, N};
    std::vector<int64_t> x1ScaleShape = {M};
    std::vector<int64_t> x2ScaleShape = {N};
    std::vector<int64_t> outShape = {M, Batch, N};
    std::vector<int64_t> permX1Series = {1, 0, 2};
    std::vector<int64_t> permX2Series = {0, 1, 2};
    std::vector<int64_t> permYSeries = {1, 0, 2};
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* x1ScaleDeviceAddr = nullptr;
    void* x2ScaleDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* x1Scale = nullptr;
    aclTensor* x2Scale = nullptr;
    aclTensor* out = nullptr;
    std::vector<int8_t> x1HostData(GetShapeSize(x1Shape), 0x38);
    std::vector<int8_t> x2HostData(GetShapeSize(x2Shape), 0x38);
    std::vector<float> x1ScaleHostData(GetShapeSize(x1ScaleShape), 1);
    std::vector<float> x2ScaleHostData(GetShapeSize(x2ScaleShape), 1);
    std::vector<uint16_t> outHostData(GetShapeSize(outShape), 0); // bf16

    // Create the x1 aclTensor.
    ret = CreateAclTensor(x1HostData, x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x1);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1TensorPtr(x1, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x1deviceAddrPtr(x1DeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create the x2 aclTensor.
    ret = CreateAclTensor(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x2);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2TensorPtr(x2, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x2deviceAddrPtr(x2DeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the x1Scale aclTensor.
    ret = CreateAclTensor(x1ScaleHostData, x1ScaleShape, &x1ScaleDeviceAddr, aclDataType::ACL_FLOAT, &x1Scale);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1ScaleTensorPtr(x1Scale, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x1ScaledeviceAddrPtr(x1ScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the x2Scale aclTensor.
    ret = CreateAclTensor(x2ScaleHostData, x2ScaleShape, &x2ScaleDeviceAddr, aclDataType::ACL_FLOAT, &x2Scale);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2ScaleTensorPtr(x2Scale, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x2ScaledeviceAddrPtr(x2ScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create the out aclTensor.
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_BF16, &out);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outTensorPtr(out, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> outdeviceAddrPtr(outDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclIntArray* permX1 = aclCreateIntArray(permX1Series.data(), permX1Series.size());
    aclIntArray* permX2 = aclCreateIntArray(permX2Series.data(), permX2Series.size());
    aclIntArray* permY = aclCreateIntArray(permYSeries.data(), permYSeries.size());
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> executorAddrPtr(nullptr, aclrtFree);

    int32_t batchSplitFactor = 1;
    int64_t groupSize = 0;
    int32_t dtype = 27; // bf16

    // Example of calling the aclnnTransposeQuantBatchMatMul API.
    // 3. Call the CANN operator library API. Modify it to the specific API name.
    // Call the first-phase API of aclnnTransposeQuantBatchMatMul.
    ret = aclnnTransposeQuantBatchMatMulGetWorkspaceSize(
        x1, x2, (const aclTensor*)nullptr, x1Scale, x2Scale, dtype, groupSize, permX1, permX2, permY, batchSplitFactor,
        out, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeQuantBatchMatMulGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory based on the workspaceSize computed by the first-phase API.
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        executorAddrPtr.reset(workspaceAddr);
    }
    // Call the second-phase API of aclnnTransposeQuantBatchMatMul.
    ret = aclnnTransposeQuantBatchMatMul(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeQuantBatchMatMul failed. ERROR: %d\n", ret); return ret);

    // 4. (Boilerplate) Synchronously wait for the task to complete.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output value and copy the result from the Device-side memory to the Host side. Modify it based on the specific API definition.
    auto size = GetShapeSize(outShape);
    std::vector<uint16_t> resultData(size, 0); // bf16
    ret = aclrtMemcpy(
        resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(resultData[0]),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    float resultDataBF16 = 0;
    for (int64_t i = 0; i < size; i++) {
        resultDataBF16 = bf16_to_float(resultData[i]);
        LOG_PRINT("result[%ld] is: %f\n", i, resultDataBF16);
    }

    return ACL_SUCCESS;
}

int main()
{
    // 1. (Boilerplate) Initialize the device/stream. Refer to the acl API manual.
    // Fill in the deviceId based on the actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = AclnnTransposeQuantBatchMatmulTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeQuantBatchMatMulTest failed. ERROR: %d\n", ret);
                   return ret);
    Finalize(deviceId, stream);
    return 0;
}
```
