# aclnnGemmSyrk

## Applicable Products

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

## Description

- API function: Performs the symmetric rank-k update (syrk, refer to cublas `syrk`). It computes α times the product of A and its transpose, then sums the result with the product of β and C, and writes the result back to C in place (outputs the full symmetric matrix, writing both the upper and lower triangles instead of only a single triangle).
  Supports specifying the compute logic of the Cube unit through `cubeMathType`; FLOAT32 input supports the HF32 (cubeMathType=1/3) or FP16 (cubeMathType=2) compute path.
- Computation formula (transposeX = false, a is (..., m, k), 2-6 dimensions, with batch axes in front):

  <div>
  C = α × (A @ A<sup>T</sup>) + β × C
  </div>

  When transposeX = true, a is stored in the transposed (..., k, m) layout, and computes
  C = α × (A<sup>T</sup> @ A) + β × C (corresponding to the OP_T semantics of cublas syrk).

## Prototype

Each operator is divided into [two-phase APIs](../../../docs/en/context/two_phase_api.md). You must first call the aclnnGemmSyrkGetWorkspaceSize API to obtain the workspace size required for computation and the executor that contains the operator computation process, then call the aclnnGemmSyrk API to execute the computation.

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
      <th>Usage</th>
      <th>Data Type</th>
      <th>Data Format</th>
      <th>Dimension (shape)</th>
      <th>Non-contiguous tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>a</td>
      <td>Input</td>
      <td>Represents the input matrix of the matrix multiplication, A in the formula.</td>
      <td><ul><li>The data type must be consistent with cRef (FLOAT16, BFLOAT16, or FLOAT32). See <a href="#constraints">Constraints</a>.</li>
      <li>When transposeX is true, a is stored in the transposed (..., k, m) layout (2-6 dimensions), where m is the last dimension of a.</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>2~6</td>
      <td>√</td>
    </tr>
    <tr>
      <td>cRef</td>
      <td>Input&Output</td>
      <td>Represents the symmetric matrix C, C in the formula. In-place update: the result is written directly back to the memory of this tensor, and the input and output share the same address.</td>
      <td><ul><li>The shape is (..., m, m) (2-6 dimensions, consistent with the batch axes of a), the last two dimensions are equal and equal the m axis of a (when transposeX is true, m is the last dimension of a).</li>
      <li>The batch axes must be consistent with a (in-place update does not support broadcasting).</li></ul></td>
      <td>BFLOAT16, FLOAT16, FLOAT32</td>
      <td>ND</td>
      <td>2~6</td>
      <td>√</td>
    </tr>
    <tr>
      <td>alphaOptional(α)</td>
      <td>Input</td>
      <td>Represents α in the formula.</td>
      <td>Defaults to 1.0 when it is nullptr.</td>
      <td>FLOAT</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>betaOptional(β)</td>
      <td>Input</td>
      <td>Represents β in the formula.</td>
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
      <td>When true, a is stored as (k, m), and computes C = α × (A<sup>T</sup> @ A) + β × C.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>fillMode</td>
      <td>Input</td>
      <td>Output region mode.</td>
      <td>The optional values are "full" (full symmetric matrix), "up" (upper triangle), and "low" (lower triangle). Currently only "full" is supported; passing "up"/"low" returns a parameter error.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cubeMathType</td>
      <td>Input</td>
      <td>Specifies the compute logic of the Cube unit.</td>
      <td><ul><li>The supported enumeration values are as follows:
        <ul><li>0: KEEP_DTYPE, keeps the input data type for computation.</li>
        <li>1: ALLOW_FP32_DOWN_PRECISION, converts FLOAT32 input to HFLOAT32 for computation, and other data types are not processed.</li>
        <li>2: USE_FP16, converts FLOAT32 input to FLOAT16 for computation, then converts the result back to FLOAT32 for output; other data types are not processed.</li>
        <li>3: USE_HF32, converts FLOAT32 input to HFLOAT32 for computation, and other data types are not processed.</li></ul></li>
        <li>When a and cRef are FLOAT32, supports 1/3 (HF32 mode, the accumulator and output remain FLOAT32) or 2 (FP16 computation, and the result is converted back to FLOAT32 for output).</li>
        <li>When a and cRef are FLOAT16 or BFLOAT16, values 0, 1, 2, and 3 all keep the input data type for computation (1, 2, and 3 are not processed). It is recommended to use 0 to keep the original precision behavior.</li>
        <li>Passing a value outside [0, 3] returns a parameter error.</li></ul></td>
      <td>INT8</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output parameter</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output parameter</td>
      <td>Returns the op executor, which contains the operator computation process.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return Value:**

  aclnnStatus: Returns the status code. For details, see [aclnn return codes](../../../docs/en/context/aclnn_return_code.md).

  The first-phase API performs input validation. An error is reported in the following scenarios:
  <table style="undefined;table-layout: fixed; width: 809px"><colgroup>
  <col style="width: 257px">
  <col style="width: 121px">
  <col style="width: 431px">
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
      <td>The passed a or cRef is a null pointer.</td>
    </tr>
    <tr>
      <td rowspan="7">ACLNN_ERR_PARAM_INVALID</td>
      <td rowspan="7">161002</td>
      <td>The data type and data format of a and cRef are not within the supported range.</td>
    </tr>
    <tr>
      <td>The number of dimensions is not within [2, 6], or the numbers of dimensions of a and cRef are inconsistent.</td>
    </tr>
    <tr>
      <td>cRef is not a square matrix, or the m axis does not match a, or the batch axes are inconsistent with a.</td>
    </tr>
    <tr>
      <td>fillMode is not "full".</td>
    </tr>
    <tr>
      <td>cubeMathType is not within [0, 3].</td>
    </tr>
    <tr>
      <td>When a and cRef are FLOAT32, cubeMathType is 0 (KEEP_DTYPE).</td>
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
      <td>The workspace size allocated on the Device side, obtained from the first-phase API aclnnGemmSyrkGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>The op executor, which contains the operator computation process.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>The stream for executing the task.</td>
    </tr>
  </tbody>
  </table>
  </div>

- **Return Value:**

  aclnnStatus: Returns the status code. For details, see [aclnn return codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- Determinism description:

  <!-- npu="950" id11 -->
  - <term>Ascend 950PR&950DT products</term>: aclnnGemmSyrk is implemented deterministically by default (each output tile is accumulated by a single Mmad chain in a fixed order, without atomic operations or split-K reduction).
  <!-- end id11 -->

- The value range of each dimension of m and k and of the multi-dimensional batch product is [0, 2147483647].
- When k is 0 or alpha is 0, the API automatically routes to element-wise computation C = β × C (`l0op::Muls`) and does not enter the matmul computation path. In this case, if β is 0, the output is all zeros (`l0op::ZerosLike`).
- When β is 0, it aligns with the cuBLAS semantics: C is not read, and the output is α × (A @ A<sup>T</sup>).
- When the product of the m axis or batch axes is 0, the API returns success directly without launching the kernel.
- It is recommended that the input C be a symmetric matrix: when β ≠ 0, the symmetry of the output matrix depends on the symmetry of the input C.
- a and cRef support FLOAT16, BFLOAT16, and FLOAT32, and their data types must be consistent. FLOAT32 input can select the HF32 (cubeMathType=1/3, the accumulator and output remain FLOAT32) or FP16 (cubeMathType=2, FP16 computation followed by conversion back to FLOAT32 for output) path.
- cubeMathType supports only the values 0, 1, 2, and 3, and passing other values returns a parameter error. FLOAT32 input does not support 0, and FLOAT16 or BFLOAT16 input is recommended to use 0 to keep the original precision behavior.

## Examples

The sample code is as follows and is for reference only. For details about the compilation and execution process, see [Compile and run the sample](../../../docs/en/context/compile_and_run_sample.md).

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
  // Fixed boilerplate, resource initialization
  auto ret = aclInit(nullptr);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
  ret = aclrtSetDevice(deviceId);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
  ret = aclrtCreateStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
  return 0;
}

// Convert the uint16_t representation of FP16 to float representation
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

  // Call the aclCreateTensor API to create an aclTensor
  *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                            shape.data(), shape.size(), *deviceAddr);
  return 0;
}

int main() {
  // 1. (Fixed boilerplate) device/stream initialization, refer to the acl API manual
  // Fill in deviceId according to your actual device
  int32_t deviceId = 0;
  aclrtStream stream;
  auto ret = Init(deviceId, &stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

  // 2. Construct the input and output, and customize the construction according to the API
  // GemmSyrk: C = alpha * (A @ A^T) + beta * C. C is updated in place at the same address for input and output.
  // A is (128, 64) all 1.0, C is (128, 128) all 2.0 (symmetric). When alpha=beta=1.0, the result is 64 * 1.0 + 2.0 = 66.0.
  std::vector<int64_t> aShape = {128, 64};
  std::vector<int64_t> cShape = {128, 128};
  void* aDeviceAddr = nullptr;
  void* cDeviceAddr = nullptr;
  aclTensor* a = nullptr;
  aclTensor* cRef = nullptr;
  std::vector<uint16_t> aHostData(GetShapeSize(aShape), 0b0011110000000000); // 1.0 in fp16
  std::vector<uint16_t> cHostData(GetShapeSize(cShape), 0b0100000000000000); // 2.0 in fp16
  // Create the a aclTensor
  ret = CreateAclTensor(aHostData, aShape, &aDeviceAddr, aclDataType::ACL_FLOAT16, &a);
  CHECK_RET(ret == ACL_SUCCESS, return ret);
  // Create the cRef aclTensor (cRef is both input and output, updated in place)
  ret = CreateAclTensor(cHostData, cShape, &cDeviceAddr, aclDataType::ACL_FLOAT16, &cRef);
  CHECK_RET(ret == ACL_SUCCESS, return ret);

  float alphaValue = 1.0f;
  float betaValue = 1.0f;
  // Create alpha/beta aclScalar. Defaults to 1.0 when nullptr
  aclScalar* alpha = aclCreateScalar(&alphaValue, aclDataType::ACL_FLOAT);
  aclScalar* beta = aclCreateScalar(&betaValue, aclDataType::ACL_FLOAT);
  CHECK_RET(alpha != nullptr && beta != nullptr, LOG_PRINT("aclCreateScalar failed\n"); return ACL_ERROR_INTERNAL_ERROR);
  bool transposeX = false;
  const char* fillMode = "full";
  // Keep the input data type for computation; FLOAT32 input can pass 1/3 to enable HF32, or pass 2 to use FP16 computation
  int8_t cubeMathType = 0;

  // 3. Call the CANN operator library API. Change it to the specific API name
  uint64_t workspaceSize = 0;
  aclOpExecutor* executor = nullptr;
  // Call the first-phase API of aclnnGemmSyrk
  ret = aclnnGemmSyrkGetWorkspaceSize(a, cRef, alpha, beta, transposeX, fillMode, cubeMathType, &workspaceSize,
                                      &executor);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSyrkGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  // Allocate device memory according to the workspaceSize computed by the first-phase API
  void* workspaceAddr = nullptr;
  if (workspaceSize > 0) {
    ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
  }
  // Call the second-phase API of aclnnGemmSyrk
  ret = aclnnGemmSyrk(workspaceAddr, workspaceSize, executor, stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnGemmSyrk failed. ERROR: %d\n", ret); return ret);

  // 4. (Fixed boilerplate) Synchronously wait for the task execution to finish
  ret = aclrtSynchronizeStream(stream);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

  // 5. Obtain the output values and copy the results from device-side memory to the host side. Change it according to the specific API definition
  auto size = GetShapeSize(cShape);
  std::vector<uint16_t> resultData(size, 0);
  ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), cDeviceAddr,
                    size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
  CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
  // The expected results are all 66.0 (the sum of the products of 64 ones + 2.0)
  for (int64_t i = 0; i < size; i++) {
    float diff = std::fabs(Fp16ToFloat(resultData[i]) - 66.0f);
    CHECK_RET(diff < 1e-3f, LOG_PRINT("result[%ld] is: %f, expected 66.0\n", i, Fp16ToFloat(resultData[i]));
              return ACL_ERROR_FAILURE);
  }
  LOG_PRINT("aclnnGemmSyrk in-place result check: PASS\n");

  // 6. Release aclTensor and aclScalar. Change it according to the specific API definition
  aclDestroyTensor(a);
  aclDestroyTensor(cRef);
  aclDestroyScalar(alpha);
  aclDestroyScalar(beta);

  // 7. Release device resources. Change it according to the specific API definition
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
