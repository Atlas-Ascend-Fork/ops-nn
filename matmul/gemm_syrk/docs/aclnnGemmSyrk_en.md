# aclnnGemmSyrk

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-24T12:14:28.478Z pushedAt=2026-11-25T07:56:35.452Z nl=2 -->

## Applicable Products

<!-- npu="960" id12 -->
- <term>Ascend 960DT products</term>: Supported
<!-- end id12 -->
<!-- npu="950" id10 -->
- <term>Ascend 950PR&950DT products</term>: Supported
<!-- end id10 -->
<!-- npu="A3" id1 -->
- <term>Atlas A3 products</term>: Not supported
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 products</term>: Not supported
<!-- end id2 -->
<!-- npu="310b" id3 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id3 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="910" id5 -->
- <term>Atlas training products</term>: Not supported
<!-- end id5 -->

## Function

- Description: completes the symmetric rank-k update (syrk, see cublas `syrk`), computes α times the product of A and its transpose, then with
  the product of β and C, and writes the result back to C in-place (by default, fillMode="full" writes the complete symmetric matrix; when fillMode="up"/"low", only the target triangle (including the diagonal) is written, and the other side keeps its original values).
  Supports specifying the computation logic of the Cube unit through `cubeMathType`; FLOAT32 input supports the HF32 (cubeMathType=1/3) or FP16 (cubeMathType=2) computation path, but fillMode "up"/"low" supports only HF32.
- Formula (transposeX = false, a is (…, m, k), 2-6 dimensions, with batch axes in front):

  <div>
  C = α × (A @ A<sup>T</sup>) + β × C
  </div>

  When transposeX = true, a is stored in the transposed (…, k, m) layout, computing
  C = α × (A<sup>T</sup> @ A) + β × C (corresponding to the OP_T semantics of cublas syrk).

## Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). First call the aclnnGemmSyrkGetWorkspaceSize API to obtain the workspace size required for computation and the executor that includes the operator computation flow, then call the aclnnGemmSyrk API to execute the computation.

```cpp
aclnnStatus aclnnGemmSyrkGetWorkspaceSize(
  const aclTensor *a,
  aclTensor       *cRef,
  const aclScalar *alphaOptional,
  const aclScalar *betaOptional,
  bool            transposeX,
  const char      *fillMode,
  int8_t          cubeMathType,
  uint64_t        *workspaceSize,
  aclOpExecutor   **executor)
```

```cpp
aclnnStatus aclnnGemmSyrk(
  void           *workspace,
  uint64_t        workspaceSize,
  aclOpExecutor  *executor,
  aclrtStream     stream)
```

## aclnnGemmSyrkGetWorkspaceSize

- **Parameters:**
  <table style="undefined;table-layout: fixed; width: 1508px"><colgroup>
  <col style="width: 151px">
  <col style="width: 121px">
  <col style="width: 301px">
  <col style="width: 331px">
  <col style="width: 237px">
  <col style="width: 111px">
  <col style="width: 111px">
  <col style="width: 145px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Instruction</th>
      <th>data type</th>
      <th>data format</th>
      <th>Dimension (shape)</th>
      <th>non-contiguous tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>a</td>
      <td>Input</td>
      <td>Indicates the input matrix of the matrix multiplication, A in the formula.</td>
      <td><ul><li>The data type needs to be consistent with cRef (FLOAT16, BFLOAT16, or FLOAT32). See <a href="#constraints">Constraints</a>.</li>
      <li>When transposeX is true, a is stored as the transposed (…, k, m) (2-6 dimensions), and m is the last dimension of a.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>2-6</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cRef</td>
      <td>Input & output</td>
      <td>Indicates the symmetric matrix C, C in the formula. In-place update: the result is directly written back to the memory of this tensor, and the input and output share the same address.</td>
      <td><ul><li>The shape is (…, m, m) (2-6 dimensions, consistent with the batch axes of a), the last two dimensions are equal and equal to the m axis of a (when transposeX is true, m is the last dimension of a).</li>
      <li>The batch axes need to be consistent with a (in-place update does not support broadcast).</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>2-6</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alphaOptional(α)</td>
      <td>Input</td>
      <td>Indicates α in the formula.</td>
      <td>Defaults to 1.0 when it is nullptr.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>betaOptional(β)</td>
      <td>Input</td>
      <td>Indicates β in the formula.</td>
      <td>Defaults to 1.0 when it is nullptr.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>transposeX</td>
      <td>Input</td>
      <td>Whether to interpret a in the transposed layout.</td>
      <td>When true, a is stored as (k, m), computing C = α × (A<sup>T</sup> @ A) + β × C.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fillMode</td>
      <td>Input</td>
      <td>Output region mode.</td>
      <td>Optional values are "full" (complete symmetric matrix) / "up" (upper triangle, including the diagonal) / "low" (lower triangle, including the diagonal); when "up"/"low" is used, the unwritten triangle keeps its original values.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>Input</td>
      <td>Specifies the computation logic of the Cube unit.</td>
      <td><ul><li>The supported enumeration values are as follows:
        <ul><li>0: KEEP_DTYPE, computes while maintaining the input data type.</li>
        <li>1: ALLOW_FP32_DOWN_PRECISION, converts FLOAT32 input to HFLOAT32 for computation, and does not process other data types.</li>
        <li>2: USE_FP16, converts FLOAT32 input to FLOAT16 for computation, and transposes the result back to FLOAT32 output (not supported when fillMode is "up"/"low"); does not process other data types.</li>
        <li>3: USE_HF32, converts FLOAT32 input to HFLOAT32 for computation, and does not process other data types.</li></ul></li>
        <li>When a and cRef are FLOAT32, supports value 1/3 (HF32 mode, the accumulator remains consistent with the output as FLOAT32) or value 2 (FP16 computation, the result is transposed back to FLOAT32 output); when fillMode is "up"/"low", only 1/3 are supported.</li>
        <li>When a and cRef are FLOAT16 or BFLOAT16, values 0, 1, 2, and 3 all compute while maintaining the input data type (1, 2, and 3 do not process). The recommended value is 0 to maintain the original precision behavior.</li>
        <li>Passing a value outside [0, 3] returns a parameter error.</li></ul></td>
      <td>INT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output parameter</td>
      <td>Returns the workspace size that needs to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output parameter</td>
      <td>Returns the op executor, which includes the operator computation flow.</td>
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
  <table style="undefined;table-layout: fixed; width: 809px"><colgroup>
  <col style="width: 257px">
  <col style="width: 121px">
  <col style="width: 431px">
  </colgroup>
  <thead>
    <tr>
      <th>return value</th>
      <th>error code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>The passed-in a or cRef is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="8">161002</td>
      <td>The data type and data format of a and cRef are not within the supported range.</td>
    </tr>
    <tr>
      <td>The number of dimensions is not within the range [2, 6], or the number of dimensions of a and cRef is inconsistent.</td>
    </tr>
    <tr>
      <td>cRef is not a square matrix, or the m axis does not match a, or the batch axes are inconsistent with a.</td>
    </tr>
    <tr>
      <td>fillMode is not one of "full"/"up"/"low"; or when k = 0 / alphaOptional is 0, fillMode is not "full".</td>
    </tr>
    <tr>
      <td>cubeMathType is not within the range [0, 3].</td>
    </tr>
    <tr>
      <td>When a and cRef are FLOAT32, cubeMathType is 0 (KEEP_DTYPE).</td>
    </tr>
    <tr>
      <td>When a and cRef are FLOAT32 and fillMode is not "full", cubeMathType is 2 (USE_FP16).</td>
    </tr>
    <tr>
      <td>The current product is not within the supported range.</td>
    </tr>
  </tbody>
  </table>

## aclnnGemmSyrk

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
      <td>The workspace memory address allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>The workspace size allocated on the Device side, obtained by the first-phase API aclnnGemmSyrkGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which includes the operator computation flow.</td>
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

- Determinism description:

  <!-- npu="960,950" id11 -->
  - <term>Ascend 960DT products</term>, <term>Ascend 950PR&950DT products</term>: aclnnGemmSyrk defaults to a deterministic implementation (each output tile is accumulated by a single Mmad chain in a fixed order, with no atomic operations or K-split reduction).
  <!-- end id11 -->

- The value range of each dimension of m and k and the multi-dimensional batch product is [0, 2147483647].
- When k is 0 or alpha is 0, the API automatically routes to element-wise computation C = β × C (`l0op::Muls`) and does not enter the matmul computation path. In this case, if β is 0, the output is all zeros (`l0op::ZerosLike`). This degraded path supports only fillMode="full".
- When fillMode is "up"/"low", only the target triangle (including the diagonal) is written, and the unwritten triangle keeps its original values; within diagonal tiles, masking is element-wise and boundary elements are handled precisely. In this scenario, the degraded path where k = 0 or alphaOptional is 0 is unavailable.
- When β is 0, it aligns with cuBLAS semantics: C is not read, and the output is α × (A @ A<sup>T</sup>).
- When the m axis or the batch axis product is 0, the API directly returns success without launching the kernel.
- The batch axes of a and cRef must be aligned one by one. If the batch axis of a or cRef is produced by expand (stride 0 and a length greater than 1), the underlying implementation does not support this broadcast, while the aclnn API converts the input into a contiguous tensor through Contiguous before computation. When the batch count or matrix dimensions are large, this materialization takes extra memory and may cause OOM. Ensure that the data of each batch axis is stored independently.
- It is recommended that the input C be a symmetric matrix: when β ≠ 0, the symmetry of the output matrix depends on the symmetry of the input C.
- a and cRef support FLOAT16, BFLOAT16, and FLOAT32, and the data types of the two need to be consistent. FLOAT32 input can select the HF32 (cubeMathType=1/3, the accumulator remains consistent with the output as FLOAT32) or FP16 (cubeMathType=2, transposed back to FLOAT32 output after FP16 computation) path; when the input is FLOAT32 and fillMode is "up"/"low", only HF32 (cubeMathType=1/3) is supported.
- cubeMathType only supports values 0, 1, 2, and 3. Passing other values returns a parameter error. FLOAT32 input does not support value 0. For FLOAT16 and BFLOAT16 input, the recommended value is 0 to maintain the original precision behavior; when the input is FLOAT32 and fillMode is not "full", value 2 is not supported (FP16 down-precision writeback of the whole tensor would corrupt the unwritten triangle).

## Examples

The sample code is as follows, for reference only. For the specific compilation and execution process, see [Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```Cpp
#include <cmath>
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_gemm_syrk.h"

#define CHECK_RET(cond, return_expr) \
  do {                               \
    if (!(cond)) {                   \
      return_expr;                   \
    }                                \
  } while (0)

#define LOG_PRINT(message, ...)     \
  do {                              \
    printf(message, ##__VA_ARGS__); \
  } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
  int64_t shapeSize = 1;
  for (auto i : shape) {
    shapeSize *= i;
  }
  return shapeSize;
}

int Init(int32_t deviceId, aclrtStream* stream) {
  // Boilerplate, resource initialization.
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

// Convert the uint16_t representation of FP16 to float representation.
float Fp16ToFloat(uint16_t h) {
  int s = (h >> 15) & 0x1;  // sign
  int e = (h >> 10) & 0x1F; // exponent
  int f = h & 0x3FF;        // fraction
  if (e == 0) {
    if (f == 0) {
      return s ? -0.0f : 0.0f;
    }
    float sig = f / 1024.0f;
    float result = sig * powf(2.0f, -24.0f);
    return s ? -result : result;
  } else if (e == 31) {
    return f == 0 ? (s ? -INFINITY : INFINITY) : NAN;
  }
  float result = (1.0f + f / 1024.0f) * powf(2.0f, static_cast<float>(e - 15));
  return s ? -result : result;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
  auto size = GetShapeSize(shape) * sizeof(T);
  // Call aclrtMalloc to allocate device-side memory.
  auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
  // Call aclrtMemcpy to copy host-side data to device-side memory.
  ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

  // Compute the strides of the contiguous tensor.
  std::vector<int64_t> strides(shape.size(), 1);
  for (int64_t i = shape.size() - 2; i >= 0; i--) {
    strides[i] = shape[i + 1] * strides[i + 1];
  }

  // Call the aclCreateTensor API to create aclTensor.
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Boilerplate) Initialize device/stream. See the acl API manual.
  // Fill in deviceId based on your actual device.
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct input and output. Custom construction is needed based on the API.
  // GemmSyrk: C = alpha * (A @ A^T) + beta * C. C input and output share the same address for in-place update.
  // A is (128, 64) all 1.0, C is (128, 128) all 2.0 (symmetric). When alpha=beta=1.0, the result is 64 * 1.0 + 2.0 = 66.0.
  std::vector<int64_t> aShape = {128, 64};
  std::vector<int64_t> cShape = {128, 128};
  void* aDeviceAddr = nullptr;
  void* cDeviceAddr = nullptr;
  aclTensor* a = nullptr;
  aclTensor* cRef = nullptr;
  std::vector<uint16_t> aHostData(GetShapeSize(aShape), 0b0011110000000000); // 1.0 in fp16
  std::vector<uint16_t> cHostData(GetShapeSize(cShape), 0b0100000000000000); // 2.0 in fp16
  // Create a aclTensor.
  ret = CreateAclTensor(aHostData, aShape, &aDeviceAddr, aclDataType::ACL_FLOAT16, &a);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create cRef aclTensor (cRef is both input and output, in-place update).
  ret = CreateAclTensor(cHostData, cShape, &cDeviceAddr, aclDataType::ACL_FLOAT16, &cRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  float alphaValue = 1.0f;
  float betaValue = 1.0f;
  // Create alpha/beta aclScalar. Defaults to 1.0 when nullptr.
  aclScalar* alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  aclScalar* beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr && beta != nullptr, LOG_PRINT("aclCreateScalar failed\n"); return ACL_ERROR_INTERNAL_ERROR);
  bool transposeX = false;
  const char* fillMode = "full";
  // Compute while maintaining the input data type. For FLOAT32 input, pass 1/3 to enable HF32, or pass 2 for FP16 computation.
  int8_t cubeMathType = 0;

  // 3. Call the CANN operator library API. Modify to the specific API name.
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  // Call the aclnnGemmSyrk first-phase API.
  ret = aclnnGemmSyrkGetWorkspaceSize(a, cRef, alpha, beta, transposeX, fillMode, cubeMathType, &workspaceSize,
                                      &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSyrkGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory based on the workspaceSize computed by the first-phase API.
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the aclnnGemmSyrk second-phase API.
  ret = aclnnGemmSyrk(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSyrk failed. ERROR: %d\n", ret); return ret);

  // 4. (Boilerplate) Synchronously wait for task execution to complete.
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output value. Copy the result on device-side memory to the host side. Modify based on the specific API definition.
  auto size = GetShapeSize(cShape);
  std::vector<uint16_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), cDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  // The expected result is all 66.0 (the sum of 64 products of 1.0 + 2.0).
  for (int64_t i = 0; i < size; i++) {
    float diff = std::fabs(Fp16ToFloat(resultData[i]) - 66.0f);
    CHECK_RET(diff < 1e-3f, LOG_PRINT("result[%ld] is: %f, expected 66.0\n", i, Fp16ToFloat(resultData[i]));
              return ACL_ERROR_FAILURE);
  }
  LOG_PRINT("aclnnGemmSyrk in-place result check: PASS\n");

  // 6. Release aclTensor and aclScalar. Modify based on the specific API definition.
  aclDestroyTensor(a);
  aclDestroyTensor(cRef);
  aclDestroyScalar(alpha);
  aclDestroyScalar(beta);

  // 7. Release device resources. Modify based on the specific API definition.
  aclrtFree(aDeviceAddr);
  aclrtFree(cDeviceAddr);
  if (workspaceSize > 0) {
    aclrtFree(workspaceAddr);
  }
  aclrtDestroyStream(stream);
  aclrtResetDevice(deviceId);
  aclFinalize();
  return 0;
}
```
