# aclnnTransposeQuantBatchMatMulWeightNz

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:21:32.751Z pushedAt=2026-11-25T07:56:35.515Z nl=2 -->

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

- Description: Completes the quantized matrix multiplication of tensor x1 and tensor x2. Compared with the original aclnnTransposeQuantBatchMatMul API, the new API only supports x1 in ND format and x2 in NZ format, and only supports x1 with 3 dimensions and x2 with 5 dimensions. Supports MX [quantization mode](../../../docs/en/context/quant_mode_introduction.md) (MXFP8/MXFP4) and HIFP8 quantization mode. Tensor supports transpose, and the transpose sequence changes according to the passed-in sequence. permX1 represents the transpose sequence of tensor x1, and permX2 represents the transpose sequence of tensor x2. The dimension with sequence value 0 is the batch dimension, and the other two dimensions perform matrix multiplication.

- Example: (viewshape perspective corresponding to the conversion of x2 from NZ to ND)
  - Assume that the shape of x1 is (M, B, K), the shape of x2 is (B, K, N), x1Scale and x2Scale are not None, and batchSplitFactor equals 1. The shape of the computed output out is (M, B, N).

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call "aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize" to obtain the workspace size, and then call "aclnnTransposeQuantBatchMatMulWeightNz" to execute the computation.

```cpp
aclnnStatus aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize(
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
aclnnStatus aclnnTransposeQuantBatchMatMulWeightNz(
    void              *workspace,
    uint64_t           workspaceSize,
    aclOpExecutor     *executor,
    const aclrtStream  stream);
```

## aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize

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
        <td>Represents the first matrix of matrix multiplication.</td>
        <td>
          The data type must be consistent with x2 and satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md">deduction relationship</a> and <a href="#constraints">Constraints</a>).
        </td>
        <td>FLOAT8_E4M3FN, FLOAT4_E2M1, HIFLOAT8, INT8</td>
        <td>ND</td>
        <td>3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x2 (aclTensor*)</td>
        <td>Input</td>
        <td>Represents the second matrix of matrix multiplication.</td>
        <td>
        <ul>
            <li>The data type must be consistent with x1 and satisfy the data type deduction rules (see <a href="../../../docs/en/context/deduction_relationship.md">deduction relationship</a> and <a href="#constraints">Constraints</a>).</li>
            <li>The k dimension of x2 must be equal to the K dimension size of x1.</li>
        </ul>
        </td>
        <td>FLOAT8_E4M3FN, FLOAT4_E2M1, HIFLOAT8, INT8</td>
        <td>NZ</td>
        <td>5</td>
        <td>√</td>
      </tr>
      <tr>
        <td>bias (aclTensor*)</td>
        <td>Input</td>
        <td>Represents the bias matrix of matrix multiplication.</td>
        <td>Reserved parameter. Currently not supported.</td>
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
            <li>MX quantization scenario: shape is required to be (M, B, K/64, 2).</li>
            <li>INT8 W8A8 K-C: shape is [M, B], data type is FLOAT32.</li>
            <li>HIFP8 quantization scenario: optional input that serves as a placeholder only and its value is not used in computation. If passed in, shape is required to be (1,).</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0, UINT64, FLOAT32</td>
        <td>ND</td>
        <td>4, 2, or 1</td>
        <td>√</td>
      </tr>
      <tr>
      <td>x2Scale (aclTensor*)</td>
        <td>Input</td>
        <td>Represents the quantization coefficient of the right matrix.</td>
        <td>
          <ul>
            <li>MX quantization scenario: when permX2 is [0, 1, 2], shape is required to be (B, K/64, N, 2); when permX2 is [0, 2, 1], shape is required to be (B, N, K/64, 2).</li>
            <li>INT8 W8A8 K-C: shape is [B, N], data type is FLOAT32, permX2 only supports [0, 1, 2].</li>
            <li>HIFP8 quantization scenario: shape is required to be (N,), elements are float32 bit patterns (lower 32 bits valid), dtype is carried as UINT64.</li>
          </ul>
        </td>
        <td>FLOAT8_E8M0, UINT64, FLOAT32</td>
        <td>ND</td>
        <td>4, 2, or 1</td>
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
          <li>Value 34 indicates that the output matrix type is HIFLOAT8 (only supported in HIFP8 quantization scenario, user needs to parse it as HIFLOAT8).</li>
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
        <td>Specifies the quantization group size in the M, N, and K directions.</td>
        <td>
        Composed of three values groupSizeM, groupSizeN, and groupSizeK in three directions. Each value occupies 16 bits, occupying the lower 48 bits of the int64_t type groupSize (the upper 16 bits of groupSize are invalid). Only takes effect in MX quantization scenario. Pass 0 in HIFP8 quantization scenario; a non-zero value is accepted without an error but does not take effect.
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permX1 (aclIntArray*)</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the first matrix of matrix multiplication, an aclIntArray on the host side.</td>
        <td>Supports [1, 0, 2].</td>
        <td>INT64</td>
        <td>-</td>
        <td>Number of elements: 3</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permX2 (aclIntArray*)</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the second matrix of matrix multiplication, an aclIntArray on the host side.</td>
        <td>
          Supports [0, 1, 2] or [0, 2, 1].
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>Number of elements: 3</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permY (aclIntArray*)</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the output matrix of matrix multiplication, an aclIntArray on the host side.</td>
        <td>Supports [1, 0, 2].</td>
        <td>INT64</td>
        <td>-</td>
        <td>Number of elements: 3</td>
        <td>-</td>
      </tr>
      <tr>
        <td>batchSplitFactor (int32_t)</td>
        <td>Input</td>
        <td>Specifies the split size of the B dimension in the output matrix of matrix multiplication. An integer on the host side. Currently only supports value 1.</td>
        <td>Currently only supports value 1.</td>
        <td>INT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out (aclTensor*)</td>
        <td>Output</td>
        <td>Represents the output matrix of matrix multiplication, the out in the formula.</td>
        <td>
        Empty tensor is not supported.
        </td>
        <td>BFLOAT16, FLOAT16, HIFLOAT8 (only in HIFP8 quantization scenario)</td>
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

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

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
      <td>The passed-in x1, x2, out, x2Scale, permX1, permX2, and permY are null pointers. In HIFP8 quantization scenario, x1Scale is allowed to be a null pointer. In other quantization scenarios, an error is reported when x1Scale is a null pointer.</td>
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
      <td>The dimension size of the ViewShape of x1 or x2 is not equal to 3.</td>
    </tr>
    <tr>
      <td>batchSplitFactor is not within the supported range.</td>
    </tr>
    <tr>
      <td>The value of permX1, permX2, or permY is not within the supported range.</td>
    </tr>
    <tr>
      <td>The StorageFormat of x2 is not FORMAT_FRACTAL_NZ.</td>
    </tr>
  </tbody>
  </table>

## aclnnTransposeQuantBatchMatMulWeightNz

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
      <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize.</td>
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

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Deterministic computation: aclnnTransposeQuantBatchMatMulWeightNz defaults to a deterministic implementation.
- If a batch axis of x1 or x2 is produced by expand (the axis has stride 0 and a length greater than 1, that is, single-batch data expanded to multiple batches), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or matrix dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.

<!-- npu="A3,910b" id7 -->
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>: only support INT8 W8A8 K-C. x1 is INT8 ND with shape [M, B, K]; x2 is INT8 FRACTAL_NZ with logical shape [B, K, N]. x1Scale and x2Scale are FLOAT32, x1Scale is [M, B], x2Scale is [B, N], y is BF16 [M, B, N]. permX1 and permY are [1, 0, 2], permX2 is [0, 1, 2]. K is a multiple of 32, N is a multiple of 16, batchSplitFactor is 1. On A2, B*K is less than 65536. dtype only supports 27 (BF16).
<!-- end id7 -->

<!-- npu="950" id8 -->
- <term>Ascend 950PR&950DT products</term>:
  - x1 supports only 3 dimensions, and x2 supports only the Ascend proprietary format. Before calling this API, x2 must be converted from ND to the Ascend proprietary format.
  - MX quantization scenario: K only supports multiples of 64. groupSizeM and groupSizeN of groupSize only support 0 or 1, groupSizeK only supports 32. When MXFP4 is used with permX2 = [0, 1, 2], N must be even (FLOAT4_E2M1 is packed along the N axis with two FP4 values per byte); an odd N is rejected with a parameter error.
  - HIFP8 quantization scenario: x1 and x2 are HIFLOAT8, x1Scale is optional (null or (1,)) and serves as a placeholder only, and its value is not used in computation. x2Scale is UINT64 type with shape (N,), groupSize is 0 (a non-zero value is accepted without an error but does not take effect), K and N only need to be positive numbers with no alignment requirement. When dtype is 34, the output is HIFLOAT8 (T-C scenario), and the user needs to parse it as HIFLOAT8.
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
#include "aclnnop/aclnn_npu_format_cast.h"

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
    // Call aclrtMalloc to allocate Device side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // Call aclrtMemcpy to copy data from the Host side to the Device side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call aclCreateTensor to create aclTensor.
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

template <typename T>
int CreateAclTensorWithFormat(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, int64_t** storageShape,
    uint64_t* storageShapeSize, void** deviceAddr, aclDataType dataType, aclTensor** tensor, aclFormat format)
{
    auto size = hostData.size() * sizeof(T);
    // Call aclrtMalloc to allocate device side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy data from the host side to the device side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, format, *storageShape, *storageShapeSize, *deviceAddr);
    return 0;
}

int AclnnTransposeQuantBatchMatMulWeightNzTest(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    // check: handle based on your own needs.
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Construct inputs and outputs. Custom construction is needed based on the API definition.
    int32_t M = 32;
    int32_t K = 512;
    int32_t N = 128;
    int32_t Batch = 16;
    std::vector<int64_t> x1Shape = {M, Batch, K};
    std::vector<int64_t> x2Shape = {Batch, K, N};
    std::vector<int64_t> x1ScaleShape = {M, Batch, static_cast<int64_t>(K / 64), 2};
    std::vector<int64_t> x2ScaleShape = {Batch, static_cast<int64_t>(K / 64), N, 2};
    std::vector<int64_t> outShape = {M, Batch, N};
    std::vector<int64_t> permX1Series = {1, 0, 2};
    std::vector<int64_t> permX2Series = {0, 1, 2};
    std::vector<int64_t> permYSeries = {1, 0, 2};
    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* x1ScaleDeviceAddr = nullptr;
    void* x2ScaleDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    void* x2NzDeviceAddr = nullptr;
    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* x1Scale = nullptr;
    aclTensor* x2Scale = nullptr;
    aclTensor* out = nullptr;
    aclTensor* x2NZ = nullptr;
    std::vector<int8_t> x1HostData(GetShapeSize(x1Shape), 0x38);
    std::vector<int8_t> x2HostData(GetShapeSize(x2Shape), 0x38);
    std::vector<float> x1ScaleHostData(GetShapeSize(x1ScaleShape), 1);
    std::vector<float> x2ScaleHostData(GetShapeSize(x2ScaleShape), 1);
    std::vector<uint16_t> outHostData(GetShapeSize(outShape), 0); // bf16

    // Create x1 aclTensor.
    ret = CreateAclTensor(x1HostData, x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x1);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1TensorPtr(x1, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x1deviceAddrPtr(x1DeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // Create x2 aclTensor.
    ret = CreateAclTensor(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x2);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2TensorPtr(x2, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x2deviceAddrPtr(x2DeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create x1Scale aclTensor.
    ret = CreateAclTensor(x1ScaleHostData, x1ScaleShape, &x1ScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &x1Scale);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1ScaleTensorPtr(x1Scale, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x1ScaledeviceAddrPtr(x1ScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create x2Scale aclTensor.
    ret = CreateAclTensor(x2ScaleHostData, x2ScaleShape, &x2ScaleDeviceAddr, aclDataType::ACL_FLOAT8_E8M0, &x2Scale);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2ScaleTensorPtr(x2Scale, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x2ScaledeviceAddrPtr(x2ScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Create out aclTensor.
    ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_BF16, &out);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outTensorPtr(out, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> outdeviceAddrPtr(outDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclIntArray* permX1 = aclCreateIntArray(permX1Series.data(), permX1Series.size());
    aclIntArray* permX2 = aclCreateIntArray(permX2Series.data(), permX2Series.size());
    aclIntArray* permY = aclCreateIntArray(permYSeries.data(), permYSeries.size());

    // 3. Convert weight tensor from ND to NZ. Call the npu_format_cast API.
    aclDataType additionalDtype = aclDataType::ACL_FLOAT8_E4M3FN;
    aclDataType srcDtype = aclDataType::ACL_FLOAT8_E4M3FN;
    int64_t* dstShape = nullptr;
    uint64_t dstShapeSize = 0;
    int actualFormat;
    aclOpExecutor* executor = nullptr;

    uint64_t formatCastWorkspaceSize = 0;
    void* formatCastWorkspaceAddr = nullptr;
    // Compute the shape and format of the target tensor.
    ret = aclnnNpuFormatCastCalculateSizeAndFormat(x2, 29, additionalDtype, &dstShape, &dstShapeSize, &actualFormat);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNpuFormatCastCalculateSizeAndFormat failed. ERROR: %d\n", ret);
              return ret);

    ret = CreateAclTensorWithFormat(
        x2HostData, x2Shape, &dstShape, &dstShapeSize, &x2NzDeviceAddr, srcDtype, &x2NZ,
        static_cast<aclFormat>(actualFormat));
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("CreateAclTensorWithFormat failed. ERROR: %d\n", ret); return ret);

    // Call the aclnnNpuFormatCastGetWorkspaceSize first-phase API.
    ret = aclnnNpuFormatCastGetWorkspaceSize(x2, x2NZ, &formatCastWorkspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNpuFormatCastGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    // Allocate device memory based on the workspaceSize calculated by the first-phase API.
    if (formatCastWorkspaceSize > 0) {
        ret = aclrtMalloc(&formatCastWorkspaceAddr, formatCastWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate format cast workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Call the aclnnNpuFormatCast second-phase API.
    ret = aclnnNpuFormatCast(formatCastWorkspaceAddr, formatCastWorkspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNpuFormatCast failed. ERROR: %d\n", ret); return ret);

    // 4. Synchronously wait for the format conversion task to complete.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    uint64_t tqbmmWorkspaceSize = 0;
    std::unique_ptr<void, aclError (*)(void*)> executorAddrPtr(nullptr, aclrtFree);

    int32_t batchSplitFactor = 1;
    int64_t groupSize = 32;
    int32_t dtype = 27; // bf16

    // Example of calling the aclnnTransposeQuantBatchMatMulWeightNz API.
    // 3. Call the CANN operator library API. Modify to the specific API name.
    // Call the aclnnTransposeQuantBatchMatMulWeightNz first-phase API.
    ret = aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize(
        x1, x2NZ, (const aclTensor*)nullptr, x1Scale, x2Scale, dtype, groupSize, permX1, permX2, permY,
        batchSplitFactor, out, &tqbmmWorkspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);
    // Allocate device memory based on the workspaceSize calculated by the first-phase API.
    void* workspaceAddr = nullptr;
    if (tqbmmWorkspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, tqbmmWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        executorAddrPtr.reset(workspaceAddr);
    }
    // Call the aclnnTransposeQuantBatchMatMulWeightNz second-phase API.
    ret = aclnnTransposeQuantBatchMatMulWeightNz(workspaceAddr, tqbmmWorkspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeQuantBatchMatMulWeightNz failed. ERROR: %d\n", ret);
              return ret);

    // 4. (Boilerplate) Synchronously wait for the task to complete.
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. Obtain the output value. Copy the result from the Device side memory to the Host side. Modify based on the specific API definition.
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
    // 1. (Boilerplate) device/stream initialization. See the acl API manual.
    // Fill in deviceId based on your actual device.
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = AclnnTransposeQuantBatchMatMulWeightNzTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeQuantBatchMatMulWeightNzTest failed. ERROR: %d\n", ret);
                   return ret);
    Finalize(deviceId, stream);
    return 0;
}
```
