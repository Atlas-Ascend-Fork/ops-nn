# aclnnTransposeBatchMatMulWeightNz

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:20:36.001Z pushedAt=2026-11-25T07:56:35.505Z nl=2 -->

## Applicable Products

<!-- npu="960" id1 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id1 -->
<!-- npu="950" id2 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id3 -->
<!-- npu="910b" id4 -->
- <term>Atlas A2 products</term>: Supported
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

- Description: Performs matrix multiplication of tensor x1 and tensor x2. Only x1 in ND format and x2 in NZ format are supported. Only 3-dimensional x1 and 5-dimensional x2 are supported. Tensor transpose is supported, and the transpose sequence changes according to the passed-in sequence. permX1 and permX2 respectively give the positions of the logical [B,M,K] and [B,K,N] axes in the input view. Their values are axis indices, not dimension sizes.

- Example: (viewshape perspective corresponding to the conversion of x2 from NZ to ND)
  - When the shape of x1 is (B, M, K), the shape of x2 is (B, K, N), scale is None, and batchSplitFactor equals 1, the shape of the computed output out is (M, B, N).
  - When the shape of x1 is (B, M, K), the shape of x2 is (B, K, N), scale is not None, and batchSplitFactor equals 1, the shape of the computed output out is (M, 1, B * N).
  - When the shape of x1 is (B, M, K), the shape of x2 is (B, K, N), scale is None, and batchSplitFactor is greater than 1, the shape of the compute output out is (batchSplitFactor, M, B * N / batchSplitFactor).

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call the "aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize" API to obtain the input parameters and calculate the required workspace size according to the process, and then call the "aclnnTransposeBatchMatMulWeightNz" API to execute the computation.

```cpp
aclnnStatus aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize(
    const aclTensor    *x1,
    const aclTensor    *x2,
    const aclTensor    *bias,
    const aclTensor    *scale,
    const aclIntArray  *permX1,
    const aclIntArray  *permX2,
    const aclIntArray  *permY,
    int8_t             cubeMathType,
    const int32_t      batchSplitFactor,
    aclTensor          *out,
    uint64_t           *workspaceSize,
    aclOpExecutor      **executor)
```

```cpp
aclnnStatus aclnnTransposeBatchMatMulWeightNz(
    void               *workspace,
    uint64_t           workspaceSize,
    aclOpExecutor      *executor,
    const aclrtStream  stream)
```

## aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize

- **Parameters:**

  <table style="undefined;table-layout: fixed;width: 1567px"><colgroup>
    <col style="width: 170px">
    <col style="width: 120px">
    <col style="width: 300px">
    <col style="width: 330px">
    <col style="width: 212px">
    <col style="width: 100px">
    <col style="width: 190px">
    <col style="width: 145px">
    </colgroup>
    <thead>
      <tr>
        <th>Parameter</th>
        <th style="white-space: nowrap">Input/Output</th>
        <th>Description</th>
        <th>Instruction</th>
        <th>Data Type</th>
        <th>Data Format</th>
        <th style="white-space: nowrap">Dimension</th>
        <th>Non-contiguous Tensor</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>x1</td>
        <td>Input</td>
        <td>Represents the first matrix of the matrix multiplication.</td>
        <td>
          <ul>
            <li>The data type must satisfy the data type deduction rules with x2 (see <a href="../../../docs/en/context/deduction_relationship.md">Deduction Relationship</a> and <a href="#constraints">Constraints</a>).</li>
            <li>Input x1 and x2 as BFLOAT16 and FLOAT16 data type deduction is not supported.</li>
            <li>Input x1 and x2 as BFLOAT16 and FLOAT32 data type deduction is not supported.</li>
          </ul>
        </td>
        <td>BFLOAT16, FLOAT16</td>
        <td>ND</td>
        <td>3</td>
        <td>√</td>
      </tr>
      <tr>
        <td>x2</td>
        <td>Input</td>
        <td>Represents the second matrix of the matrix multiplication.</td>
        <td>
        <ul>
            <li>The data type must satisfy the data type deduction rules with x1 (see <a href="../../../docs/en/context/deduction_relationship.md">Deduction Relationship</a> and <a href="#constraints">Constraints</a>).</li>
            <li>The Reduce dimension of x2 must be equal to the Reduce dimension size of x1.</li>
            <li>Input x1 and x2 as BFLOAT16 and FLOAT16 data type deduction is not supported.</li>
            <li>Each dimension of the NZ format is represented as (b, n1, k1, k0, n0), where k0 = 16 and n0 is 16. The k in the x1 shape and k1 in the x2 shape must satisfy the following relationship: ceil(k, k0) = k1. The n1 in the x2 shape and n of out satisfy the following relationship: ceil(n, n0) = n1.</li>
        </ul>
        </td>
        <td>BFLOAT16, FLOAT16</td>
        <td>NZ</td>
        <td>5</td>
        <td>√</td>
      </tr>
      <tr>
        <td>bias</td>
        <td>Optional input</td>
        <td>Represents the bias matrix of the matrix multiplication.</td>
        <td>
        <ul>
            <li>Pass in a null pointer when not used. For specific support, see <a href="#constraints">Constraints</a>.</li>
        </ul>
        </td>
        <td>BFLOAT16, FLOAT16, FLOAT32</td>
        <td>ND</td>
        <td>1 / 2</td>
        <td>-</td>
      </tr>
      <tr>
      <td>scale</td>
        <td>Input (optional)</td>
        <td>Represents the quantization coefficient of the output matrix. It can be enabled when the input is FLOAT16 and the output is INT8.</td>
        <td>
        <ul>
            <li>The shape only supports one dimension and must be equal to [b*n].</li>
        </ul>
        </td>
        <td>INT64, UINT64</td>
        <td>ND</td>
        <td>1</td>
        <td>√</td>
      </tr>
      <tr>
        <td>permX1</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the first matrix of the matrix multiplication.</td>
        <td>
        <ul>
          <li>Supports [0, 1, 2], [1, 0, 2], and [0, 2, 1]. For specific support, see <a href="#constraints">Constraints</a>.</li>
        </ul>
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permX2</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the second matrix of the matrix multiplication.</td>
        <td>
        <ul>
          <li>Supports [0, 1, 2] and [0, 2, 1].</li>
        </ul>
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>permY</td>
        <td>Input</td>
        <td>Represents the transpose sequence of the output matrix of the matrix multiplication.</td>
        <td>
        <ul>
            <li>Supports [1, 0, 2] and [0, 1, 2]. For specific support, see <a href="#constraints">Constraints</a>.</li>
        </ul>
        </td>
        <td>INT64</td>
        <td>-</td>
        <td>1</td>
        <td>-</td>
      </tr>
      <tr>
        <td>cubeMathType</td>
        <td>Input</td>
        <td>Specifies the computation logic of the Cube unit.</td>
        <td>If the input data types have a deduction relationship, this parameter processes the deduced data type by default. The specific enumeration values are as follows: <ul>
            <li>0: KEEP_DTYPE, keeps the input data type for computation.</li>
            <li>1: ALLOW_FP32_DOWN_PRECISION, supports down-precision computation of the input data. When the input data type is FLOAT32, it is converted to HFLOAT32 for computation. When the data is of other data types, the input type is kept for computation.</li>
            <li>2: USE_FP16, supports down-converting the input to FLOAT16 precision for computation. When the input data type is BFLOAT16, this option does not take effect and the input data type is kept for computation.</li>
            <li>3: USE_HF32, supports down-converting the input to the HFLOAT32 data type for computation. When the input data type is FLOAT32, it is converted to HFLOAT32 for computation.</li></ul>
        </td>
        <td>INT8</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>batchSplitFactor</td>
        <td>Input</td>
        <td>Specifies the split size of the B dimension in the output matrix of the matrix multiplication.</td>
        <td>
        <ul>
          <li>The value range is [1, B] and B must be divisible by batchSplitFactor.</li>
          <li>When scale is not empty, batchSplitFactor can only equal 1.</li>
        </ul>
        </td>
        <td>INT32</td>
        <td>-</td>
        <td>-</td>
        <td>-</td>
      </tr>
      <tr>
        <td>out</td>
        <td>Output</td>
        <td>Represents the output matrix of the matrix multiplication, which is out in the formula.</td>
        <td>
        <ul>
          <li>The data type must remain consistent with the data type deduced from x1 and x2 (see <a href="../../../docs/en/context/deduction_relationship.md">Deduction Relationship</a> and <a href="#constraints">Constraints</a>).</li>
          <li>When scale has a value, the output shape is (M, 1, B * N).</li>
        </ul>
        <ul>
          <li>When batchSplitFactor is greater than 1, the output shape of out is (batchSplitFactor, M, B * N / batchSplitFactor).</li>
          <ul>
            <li>Example 1: M, K, N, B = 32, 512, 128, 16; when batchSplitFactor = 2, the output shape size of out is (2, 32, 1024).</li>
            <li>Example 2: M, K, N, B = 32, 512, 128, 16; when batchSplitFactor = 4, the output shape size of out is (4, 32, 512).</li>
          </ul>
        </ul>
        </td>
        <td>BFLOAT16, FLOAT16, INT8</td>
        <td>ND</td>
        <td>3</td>
        <td>-</td>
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
        <td>Returns the op executor, which includes the operator computation process.</td>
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
      <td>The passed-in x1, x2, or out is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="16">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="16">161002</td>
      <td>The data type of x1, x2, or out is not within the supported range, or the data types of x1 and x2 are inconsistent.</td>
    </tr>
    <tr>
      <td>The ViewShape dimension size of x1 or x2 is not equal to 3.</td>
    </tr>
    <tr>
      <td>The length of permX1, permX2, or permY is not equal to 3, or its value is not within the supported range.</td>
    </tr>
    <tr>
      <td>The second dimension of x1 is not equal to the first dimension of x2, or the batch dimensions of x1 and x2 are not equal.</td>
    </tr>
    <tr>
      <td>x1 or x2 is an empty tensor.</td>
    </tr>
    <tr>
      <td>The StorageFormat of x2 is not FORMAT_FRACTAL_NZ.</td>
    </tr>
    <tr>
      <td>The StorageFormat of x1 or out is FORMAT_FRACTAL_NZ.</td>
    </tr>
    <tr>
      <td>The StorageShape dimension size of x2 is not equal to 5, or the k-axis or n-axis size of x2 is 1.</td>
    </tr>
    <tr>
      <td>The data type of scale is not within the supported range, or its shape is not one-dimensional, or its length is not equal to B*N.</td>
    </tr>
    <tr>
      <td>The shape, data type, format of bias, or its combination with scale and batchSplitFactor is not within the supported range of the current product.</td>
    </tr>
    <tr>
      <td>The value of cubeMathType is not within the supported range, or the current product does not support the set data type combination.</td>
    </tr>
    <tr>
      <td>batchSplitFactor is less than or equal to 0, or when greater than 1 it cannot divide batch, or when scale is not empty it is not equal to 1.</td>
    </tr>
    <tr>
      <td>The value of B, N, K, or B*K is not within the supported range.</td>
    </tr>
    <tr>
      <td>When x2 is transposed, the value combination of permX2, scale, or batchSplitFactor is not within the supported range.</td>
    </tr>
    <tr>
      <td>batch*N is greater than INT64_MAX, or when scale is not empty the value of B*N is not within the supported range.</td>
    </tr>
    <tr>
      <td>The shape of out is inconsistent with the computed shape.</td>
    </tr>
  </tbody>
  </table>

## aclnnTransposeBatchMatMulWeightNz

- **Parameters:**

  <table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 200px">
  <col style="width: 130px">
  <col style="width: 770px">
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
    <td>Workspace size allocated on the Device side, obtained by the first-phase API aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize.</td>
  </tr>
  <tr>
    <td>executor</td>
    <td>Input</td>
    <td>Op executor, which includes the operator computation process.</td>
  </tr>
  <tr>
    <td>stream</td>
    <td>Input</td>
    <td>Specifies the Stream for executing the task.</td>
  </tr>
  </tbody></table>

- **Return value**

  aclnnStatus: return status code. For details, see [aclnn Return Code](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Determinism description:
  - aclnnTransposeBatchMatMulWeightNz defaults to a deterministic implementation.
- If a batch axis of x1 or x2 is produced by expand (the axis has stride 0 and a length greater than 1, that is, single-batch data expanded to multiple batches), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or matrix dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.

<!-- npu="A3,910b" id8 -->
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
  - The value range of B is [1, 65536), and the value range of N is [1, 65536).
  - When the input shape of x1 is (B, M, K), K <= 65535; when the input shape of x1 is (M, B, K), if scale is not empty or batchSplitFactor is not equal to 1, both K and B * K must be less than 65536.
  - In the ND format corresponding to the NZ format of x2, the second and third dimensions must be divisible by 16.
  - The StorageFormat of x2 must be NZ format.
  - x1 and x2 must have the same dtype.
  - permX1 only supports input [1, 0, 2].
  - permX2 only supports input [0, 1, 2].
  - When scale is not empty, the product of B and N must be less than 65536, and only the type deduction with input FLOAT16 and output INT8 is supported.

<!-- end id8 -->
<!-- npu="960,950" id9 -->
- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:
  - x1 and x2 must have the same batch size B, in the range [1, 4294967295].
  - permX1 supports input [0, 1, 2], [1, 0, 2], and [0, 2, 1].
  - permX2 supports input [0, 1, 2] and [0, 2, 1].
  - permY supports input [1, 0, 2] and [0, 1, 2]; [0, 1, 2] indicates that the output is in (B, M, N) batch-first layout, which only supports the use case where scale is empty and batchSplitFactor is 1.
  - When scale is not empty, batchSplitFactor must equal 1, and only type inference with FLOAT16 input and INT8 output is supported.
  - Supports passing in bias with shape (N,) or (1,N), whose data type is the same as x1 or is FLOAT32; bias is shared across batches and rows, and only supports the use case where scale is empty and batchSplitFactor is 1.
  - permX1=[0, 2, 1] requires permY=[0, 1, 2], scale empty, and batchSplitFactor=1; WeightNz does not support KBN B.
<!-- end id9 -->
- x1 supports only 3 dimensions, and x2 supports only the Ascend proprietary format. Before calling this API, x2 must be converted from ND to the Ascend proprietary format.
- The case where either of the last two axes of x2 is 1 is not supported, that is, k=1 or n=1.

## Examples

<!-- npu="A3,910b" id10 -->
- <term>Atlas A2 products</term>, <term>Atlas A3 products</term>:
  The following is sample code for the use case where the data types of x1 and x2 are float16 and x2 is in NZ format. It is for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

  ```Cpp
  #include <iostream>
  #include <memory>
  #include <vector>
  #include <cmath>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_transpose_batch_mat_mul.h"
  #include "aclnnop/aclnn_trans_matmul_weight.h"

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

  // Convert the uint16_t representation of FP16 to float representation.
  float Fp16ToFloat(uint16_t h)
  {
      int s = (h >> 15) & 0x1;  // sign
      int e = (h >> 10) & 0x1F; // exponent
      int f = h & 0x3FF;        // fraction
      if (e == 0) {
          // Zero or Denormal
          if (f == 0) {
              return s ? -0.0f : 0.0f;
          }
          // Denormals
          float sig = f / 1024.0f;
          float result = sig * pow(2, -24);
          return s ? -result : result;
      } else if (e == 31) {
          // Infinity or NaN
          return f == 0 ? (s ? -INFINITY : INFINITY) : NAN;
      }
      // Normalized
      float result = (1.0f + f / 1024.0f) * pow(2, e - 15);
      return s ? -result : result;
  }

  int Init(int32_t deviceId, aclrtStream* stream)
  {
      // Boilerplate, resource initialization.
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
      // Call aclrtMalloc to allocate Device-side memory.
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

      // Call aclrtMemcpy to copy Host-side data to the Device-side memory.
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

      // Compute the strides of the continuous tensor.
      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }

      // Call the aclCreateTensor API to create aclTensor.
      *tensor = aclCreateTensor(
          shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
          *deviceAddr);
      return 0;
  }

  template <typename T>
  int CreateAclTensorWeight(
      const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
      aclTensor** tensor)
  {
      auto size = static_cast<uint64_t>(GetShapeSize(shape));

      const aclIntArray* mat2Size = aclCreateIntArray(shape.data(), shape.size());
      auto ret = aclnnCalculateMatmulWeightSizeV2(mat2Size, aclDataType::ACL_FLOAT16, &size);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnCalculateMatmulWeightSizeV2 failed. ERROR: %d\n", ret); return ret);
      size *= sizeof(T);

      // Call aclrtMalloc to allocate device-side memory.
      ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      // Call aclrtMemcpy to copy host-side data to the device-side memory.
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

      // Compute the strides of the continuous tensor.
      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }

      std::vector<int64_t> storageShape;
      storageShape.push_back(GetShapeSize(shape));

      // Call the aclCreateTensor API to create aclTensor.
      *tensor = aclCreateTensor(
          shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, storageShape.data(),
          storageShape.size(), *deviceAddr);
      return 0;
  }

  int main()
  {
      // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
      // Fill in deviceId according to your actual device.
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = Init(deviceId, &stream);
      // check: handle according to your own needs.
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

      // 2. Construct input and output. Custom construction is required according to the API.
      int32_t M = 32;
      int32_t K = 512;
      int32_t N = 128;
      int32_t Batch = 16;
      std::vector<int64_t> x1Shape = {M, Batch, K};
      std::vector<int64_t> x2Shape = {Batch, K, N};
      std::vector<int64_t> outShape = {M, Batch, N};
      std::vector<int64_t> permX1Series = {1, 0, 2};
      std::vector<int64_t> permX2Series = {0, 1, 2};
      std::vector<int64_t> permYSeries = {1, 0, 2};
      void* x1DeviceAddr = nullptr;
      void* x2DeviceAddr = nullptr;
      void* outDeviceAddr = nullptr;
      aclTensor* x1 = nullptr;
      aclTensor* x2 = nullptr;
      aclTensor* out = nullptr;
      // Use uint16_t type to store float16 data.
      std::vector<uint16_t> x1HostData(GetShapeSize(x1Shape), 0x3C00); // 1.0 in float16
      std::vector<uint16_t> x2HostData(GetShapeSize(x2Shape), 0x3C00); // 1.0 in float16
      std::vector<uint16_t> outHostData(GetShapeSize(outShape), 0);
      int8_t cubeMathType = 0; // Keep consistent with BMMV3.
      int32_t batchSplitFactor = 1;

      // Create x1 aclTensor (ND format).
      ret = CreateAclTensor(x1HostData, x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT16, &x1);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // Create x2 aclTensor (for NZ format).
      ret = CreateAclTensorWeight(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
      CHECK_RET(ret == ACL_SUCCESS, return ret);
      // Create out aclTensor (ND format).
      ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT16, &out);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      aclIntArray* permX1 = aclCreateIntArray(permX1Series.data(), permX1Series.size());
      aclIntArray* permX2 = aclCreateIntArray(permX2Series.data(), permX2Series.size());
      aclIntArray* permY = aclCreateIntArray(permYSeries.data(), permYSeries.size());

      // 3. Call TransWeight first to convert x2 to NZ format.
      uint64_t transWorkspaceSize = 0;
      aclOpExecutor* transExecutor = nullptr;
      ret = aclnnTransMatmulWeightGetWorkspaceSize(x2, &transWorkspaceSize, &transExecutor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransMatmulWeightGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

      // Allocate device memory based on the workspaceSize calculated by the first-phase API.
      void* transWorkspaceAddr = nullptr;
      if (transWorkspaceSize > 0) {
          ret = aclrtMalloc(&transWorkspaceAddr, transWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate trans workspace failed. ERROR: %d\n", ret); return ret);
      }

      // Call the aclnnTransMatmulWeight second-phase API.
      ret = aclnnTransMatmulWeight(transWorkspaceAddr, transWorkspaceSize, transExecutor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransMatmulWeight failed. ERROR: %d\n", ret); return ret);

      // 4. Call the TBMM Weight NZ dedicated API.
      uint64_t tbmmWorkspaceSize = 0;
      aclOpExecutor* tbmmExecutor = nullptr;
      ret = aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize(
          x1, x2, (const aclTensor*)nullptr, (const aclTensor*)nullptr, permX1, permX2, permY, cubeMathType,
          batchSplitFactor, out, &tbmmWorkspaceSize, &tbmmExecutor);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

      // Allocate device memory based on the workspaceSize calculated by the first-phase API.
      void* tbmmWorkspaceAddr = nullptr;
      if (tbmmWorkspaceSize > 0) {
          ret = aclrtMalloc(&tbmmWorkspaceAddr, tbmmWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate TBMM workspace failed. ERROR: %d\n", ret); return ret);
      }

      // Call the aclnnTransposeBatchMatMulWeightNz second-phase API.
      ret = aclnnTransposeBatchMatMulWeightNz(tbmmWorkspaceAddr, tbmmWorkspaceSize, tbmmExecutor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeBatchMatMulWeightNz failed. ERROR: %d\n", ret); return ret);

      // 5. (Boilerplate) Synchronously wait for the task to complete.
      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

      // 6. Obtain the output value and copy the result on the Device-side memory to the Host side.
      auto size = GetShapeSize(outShape);
      std::vector<uint16_t> resultData(size, 0);
      ret = aclrtMemcpy(
          resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(resultData[0]),
          ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

      // Print the result (convert uint16_t to float for display).
      int64_t max_print_size = 8;
      for (int64_t i = 0; i < max_print_size; i++) {
          float fp16Float = Fp16ToFloat(resultData[i]);
          LOG_PRINT("result[%ld] is: %f\n", i, fp16Float);
      }

      // 7. Release aclTensor and resources.
      aclDestroyTensor(x1);
      aclDestroyTensor(x2);
      aclDestroyTensor(out);
      aclDestroyIntArray(permX1);
      aclDestroyIntArray(permX2);
      aclDestroyIntArray(permY);

      // 8. Release device resources.
      aclrtFree(x1DeviceAddr);
      aclrtFree(x2DeviceAddr);
      aclrtFree(outDeviceAddr);

      if (transWorkspaceSize > 0) {
          aclrtFree(transWorkspaceAddr);
      }
      if (tbmmWorkspaceSize > 0) {
          aclrtFree(tbmmWorkspaceAddr);
      }

      aclrtDestroyStream(stream);
      aclrtResetDevice(deviceId);
      aclFinalize();
      return 0;
  }
  ```

<!-- end id10 -->
<!-- npu="960,950" id11 -->
- <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>:
  The following is sample code for the use case where the data types of x1 and x2 are float16 and x2 is in NZ format. It is for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

  ```Cpp
  #include <iostream>
  #include <vector>
  #include <cmath>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_transpose_batch_mat_mul.h"
  #include "aclnnop/aclnn_npu_format_cast.h"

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

  // Convert the uint16_t representation of FP16 to float representation.
  float Fp16ToFloat(uint16_t h)
  {
      int s = (h >> 15) & 0x1;  // sign
      int e = (h >> 10) & 0x1F; // exponent
      int f = h & 0x3FF;        // fraction
      if (e == 0) {
          // Zero or Denormal
          if (f == 0) {
              return s ? -0.0f : 0.0f;
          }
          // Denormals
          float sig = f / 1024.0f;
          float result = sig * pow(2, -24);
          return s ? -result : result;
      } else if (e == 31) {
          // Infinity or NaN
          return f == 0 ? (s ? -INFINITY : INFINITY) : NAN;
      }
      // Normalized
      float result = (1.0f + f / 1024.0f) * pow(2, e - 15);
      return s ? -result : result;
  }

  int Init(int32_t deviceId, aclrtStream* stream)
  {
      // Boilerplate, resource initialization.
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
      // Call aclrtMalloc to allocate Device-side memory.
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

      // Call aclrtMemcpy to copy Host-side data to the Device-side memory.
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

      // Compute the strides of the continuous tensor.
      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }

      // Call the aclCreateTensor API to create aclTensor.
      *tensor = aclCreateTensor(
          shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
          *deviceAddr);
      return 0;
  }

  template <typename T>
  int CreateAclTensorWithFormat(
      const std::vector<T>& hostData, const std::vector<int64_t>& shape, int64_t** storageShape,
      uint64_t* storageShapeSize, void** deviceAddr, aclDataType dataType, aclTensor** tensor, aclFormat format)
  {
      auto size = hostData.size() * sizeof(T);
      // Call aclrtMalloc to allocate device-side memory.
      auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
      // Call aclrtMemcpy to copy host-side data to the device-side memory.
      ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

      // Compute the strides of the continuous tensor.
      std::vector<int64_t> strides(shape.size(), 1);
      for (int64_t i = shape.size() - 2; i >= 0; i--) {
          strides[i] = shape[i + 1] * strides[i + 1];
      }

      *tensor = aclCreateTensor(
          shape.data(), shape.size(), dataType, strides.data(), 0, format, *storageShape, *storageShapeSize, *deviceAddr);
      return 0;
  }

  int main()
  {
      // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
      // Fill in deviceId according to your actual device.
      int32_t deviceId = 0;
      aclrtStream stream;
      auto ret = Init(deviceId, &stream);
      // check: handle according to your own needs.
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

      // 2. Construct input and output. Custom construction is required according to the API.
      int32_t M = 32;
      int32_t K = 512;
      int32_t N = 128;
      int32_t Batch = 16;
      std::vector<int64_t> x1Shape = {M, Batch, K};
      std::vector<int64_t> x2Shape = {Batch, K, N};
      std::vector<int64_t> outShape = {M, Batch, N};
      std::vector<int64_t> permX1Series = {1, 0, 2};
      std::vector<int64_t> permX2Series = {0, 1, 2};
      std::vector<int64_t> permYSeries = {1, 0, 2};

      void* x1DeviceAddr = nullptr;
      void* x2DeviceAddr = nullptr;
      void* outDeviceAddr = nullptr;
      void* x2NzDeviceAddr = nullptr;
      aclTensor* x1 = nullptr;
      aclTensor* x2 = nullptr;
      aclTensor* out = nullptr;
      aclTensor* x2NZ = nullptr;

      // Use uint16_t type to store float16 data.
      std::vector<uint16_t> x1HostData(GetShapeSize(x1Shape), 0x3C00); // 1.0 in float16
      std::vector<uint16_t> x2HostData(GetShapeSize(x2Shape), 0x3C00); // 1.0 in float16
      std::vector<uint16_t> outHostData(GetShapeSize(outShape), 0);
      int8_t cubeMathType = 0; // Keep consistent with BMMV3.
      int32_t batchSplitFactor = 1;

      // Create x1 aclTensor (ND format).
      ret = CreateAclTensor(x1HostData, x1Shape, &x1DeviceAddr, aclDataType::ACL_FLOAT16, &x1);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      // Create x2 aclTensor (ND format).
      ret = CreateAclTensor(x2HostData, x2Shape, &x2DeviceAddr, aclDataType::ACL_FLOAT16, &x2);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      // Create out aclTensor (ND format).
      ret = CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT16, &out);
      CHECK_RET(ret == ACL_SUCCESS, return ret);

      aclIntArray* permX1 = aclCreateIntArray(permX1Series.data(), permX1Series.size());
      aclIntArray* permX2 = aclCreateIntArray(permX2Series.data(), permX2Series.size());
      aclIntArray* permY = aclCreateIntArray(permYSeries.data(), permYSeries.size());

      // 3. Convert the weight tensor from ND to NZ. Call the npu_format_cast API.
      aclDataType additionalDtype = aclDataType::ACL_FLOAT16;
      aclDataType srcDtype = aclDataType::ACL_FLOAT16;
      int64_t* dstShape = nullptr;
      uint64_t dstShapeSize = 0;
      int actualFormat;
      aclOpExecutor* executor = nullptr;

      uint64_t formatCastWorkspaceSize = 0;
      uint64_t tbmmWorkspaceSize = 0;
      void* formatCastWorkspaceAddr = nullptr;
      void* tbmmWorkspaceAddr = nullptr;
      // Compute the shape and format of the target tensor.
      ret = aclnnNpuFormatCastCalculateSizeAndFormat(x2, 29, additionalDtype, &dstShape, &dstShapeSize, &actualFormat);
      CHECK_RET(
          ret == ACL_SUCCESS, LOG_PRINT("aclnnNpuFormatCastCalculateSizeAndFormat failed. ERROR: %d\n", ret); return ret);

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

      // 5. Call the TBMM Weight NZ dedicated API.
      ret = aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize(
          x1, x2NZ, (const aclTensor*)nullptr, (const aclTensor*)nullptr, permX1, permX2, permY, cubeMathType,
          batchSplitFactor, out, &tbmmWorkspaceSize, &executor);
      CHECK_RET(
          ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeBatchMatMulWeightNzGetWorkspaceSize failed. ERROR: %d\n", ret);
          return ret);

      // Allocate device memory based on the workspaceSize calculated by the first-phase API.
      if (tbmmWorkspaceSize > 0) {
          ret = aclrtMalloc(&tbmmWorkspaceAddr, tbmmWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
          CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate TBMM workspace failed. ERROR: %d\n", ret); return ret);
      }

      // Call the aclnnTransposeBatchMatMulWeightNz second-phase API.
      ret = aclnnTransposeBatchMatMulWeightNz(tbmmWorkspaceAddr, tbmmWorkspaceSize, executor, stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnTransposeBatchMatMulWeightNz failed. ERROR: %d\n", ret); return ret);

      // 6. (Boilerplate) Synchronously wait for the task to complete.
      ret = aclrtSynchronizeStream(stream);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

      // 7. Obtain the output value and copy the result on the Device-side memory to the Host side.
      auto size = GetShapeSize(outShape);
      std::vector<uint16_t> resultData(size, 0);
      ret = aclrtMemcpy(
          resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr, size * sizeof(resultData[0]),
          ACL_MEMCPY_DEVICE_TO_HOST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

      // Print the result.
      int64_t max_print_size = 8;
      for (int64_t i = 0; i < max_print_size; i++) {
          float fp16Float = Fp16ToFloat(resultData[i]);
          LOG_PRINT("result[%ld] is: %f\n", i, fp16Float);
      }

      // 8. Release aclTensor and resources.
      aclDestroyTensor(x1);
      aclDestroyTensor(x2);
      aclDestroyTensor(x2NZ);
      aclDestroyTensor(out);
      aclDestroyIntArray(permX1);
      aclDestroyIntArray(permX2);
      aclDestroyIntArray(permY);

      // 9. Release device resources.
      aclrtFree(x1DeviceAddr);
      aclrtFree(x2DeviceAddr);
      aclrtFree(x2NzDeviceAddr);
      aclrtFree(outDeviceAddr);
      if (formatCastWorkspaceSize > 0) {
          aclrtFree(formatCastWorkspaceAddr);
      }
      if (tbmmWorkspaceSize > 0) {
          aclrtFree(tbmmWorkspaceAddr);
      }
      aclrtDestroyStream(stream);
      aclrtResetDevice(deviceId);
      aclFinalize();
      return 0;
  }
  ```

<!-- end id11 -->
